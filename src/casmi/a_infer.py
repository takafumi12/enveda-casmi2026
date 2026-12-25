"""A (PROP-002 基準線) の推論: test 形式の spectrum 表 → 提出 DataFrame。提出 Notebook と local smoke が同じ関数を呼ぶ。

提出用構成 (§2.1 #6、review R5): ranker / FPNet は **panel 用モデルそのまま** (学習 fold で学習、seed 3 本の平均・FPNet 2 half の平均)、
pool と参照は test 時の構成 = **全 train ∪ COCONUT**、library・analog の参照 = 全 train 行 (excluded_rows を除く)。
チャネル・特徴は panel 評価と同じ関数 (casmi.channels.*)。

parity 用 (`ref_exclude_groups` / `pool_keep`): panel と同じ参照・pool 規則で回し、panel の ranker 結果と照合する。
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.channels.features import unit_features
from casmi.channels.metfrag import explained, fragment_masses, ion_masses
from casmi.channels.spectral import OFFSETS, build_matrix, cosine_2grid
from casmi.fp import fingerprints, loglik
from casmi.metric import MAX_RANK, dedupe_candidates, official_key, strip_stereo_smiles
from casmi.pool import (WINDOW_PPM, MassIndex, merge_pools, neutral_equiv_mass, neutral_mass)
from casmi.spectra import preprocess

N_ANALOG, ANALOG_DA = 100, 200.0
WINDOWS = (WINDOW_PPM, 50.0, 500.0)  # 最初の窓で候補 0 の分子だけ広げる (fallback — 件数を stats に必ず記録)


def log(msg, t0=[time.time()]):  # noqa: B006
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 参照 (train)
class RefLib:
    """全 train 行の pp_v1 peak・meta・2 格子の参照行列。"""

    def __init__(self, train_path, structures: pd.DataFrame, excluded_rows: np.ndarray):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(train_path)
        cols = ["normalized_smiles", "adduct", "precursor_mz", "ionization_mode", "ingest_lib",
                "ms2_mzs", "ms2_normalized_intensities"]
        mzs, its, lens, metas = [], [], [], []
        for b in pf.iter_batches(batch_size=200_000, columns=cols):
            d = b.to_pandas(types_mapper=None)
            for m, i, p in zip(d["ms2_mzs"], d["ms2_normalized_intensities"], d["precursor_mz"]):
                a, w = preprocess(m, i, p)
                mzs.append(a)
                its.append(w)
                lens.append(len(a))
            metas.append(d.drop(columns=["ms2_mzs", "ms2_normalized_intensities"]))
        self.meta = pd.concat(metas, ignore_index=True)
        n = len(self.meta)
        assert n > 1_000_000, f"train 行数が少なすぎる: {n}"
        self.off = np.zeros(n + 1, np.int64)
        self.off[1:] = np.cumsum(lens)
        self.mz, self.it = np.concatenate(mzs), np.concatenate(its)
        self.prec = self.meta["precursor_mz"].to_numpy(float)
        si = structures.set_index("normalized_smiles")
        self.key = si["metric_key"].reindex(self.meta["normalized_smiles"]).to_numpy()
        assert pd.notna(self.key).all(), "train の normalized_smiles に key が無い (structures 表の不足)"
        self.smass = neutral_equiv_mass(si["mono_mass"].reindex(self.meta["normalized_smiles"]).to_numpy(float),
                                        si["net_charge"].reindex(self.meta["normalized_smiles"]).to_numpy())
        self.pos = (self.meta["ionization_mode"] == "positive").to_numpy()
        self.adduct = self.meta["adduct"].to_numpy()
        self.nmass = neutral_mass(self.prec, self.adduct)
        self.allowed = np.ones(n, bool)
        self.allowed[excluded_rows] = False
        self.R = {o: build_matrix(self.mz, self.it, self.off, self.prec, nl=False, offset=o) for o in OFFSETS}
        self.RN = {o: build_matrix(self.mz, self.it, self.off, self.prec, nl=True, offset=o) for o in OFFSETS}
        self.set_allowed(self.allowed)

    def set_allowed(self, mask: np.ndarray):
        self.allowed = mask
        lr = np.nonzero(mask)[0]
        o = np.argsort(self.smass[lr], kind="stable")
        self.lib_rows, self.lib_mass = lr[o], self.smass[lr][o]

    def search(self, mzs, its, precs, pols, nmasses, adducts, qids):
        """query spectrum の list → (lib 行の DataFrame, analog 行の DataFrame)。p002_spectral.work と同じ規則
        (自 group の除外は無い — test の正解は未知)。"""
        S = cosine_2grid(self.R, mzs, its, precs, nl=False)
        SN = cosine_2grid(self.RN, mzs, its, precs, nl=True)
        lib_out, ana_out = [], []
        for j in range(len(mzs)):
            m, pol = nmasses[j], pols[j]
            lo = np.searchsorted(self.lib_mass, m * (1 - WINDOW_PPM * 1e-6), "left")
            hi = np.searchsorted(self.lib_mass, m * (1 + WINDOW_PPM * 1e-6), "right")
            lr = self.lib_rows[lo:hi]
            lr = lr[self.pos[lr] == pol]
            if len(lr):
                d = pd.DataFrame({"key": self.key[lr], "c": S[lr, j], "same": self.adduct[lr] == adducts[j]})
                d["cs"] = np.where(d["same"], d["c"], 0.0)
                agg = d.groupby("key").agg(lib_cos=("c", "max"), lib_cos_same_adduct=("cs", "max"),
                                           n_ref=("c", "size")).reset_index()
                agg.insert(0, "row", j)
                agg.insert(0, "qid", qids[j])
                lib_out.append(agg)
            sim = np.maximum(S[:, j], SN[:, j])
            mask = self.allowed & (self.pos == pol) & (np.abs(self.nmass - m) <= ANALOG_DA)
            sim = np.where(mask, sim, -1.0)
            top = np.argpartition(-sim, N_ANALOG)[:N_ANALOG]
            top = top[sim[top] > 0]
            ana_out.append(pd.DataFrame({"qid": qids[j], "row": j, "ref_row": top.astype(np.int64),
                                         "cos": S[top, j], "cos_nl": SN[top, j]}))
        return (pd.concat(lib_out, ignore_index=True) if lib_out else pd.DataFrame(),
                pd.concat(ana_out, ignore_index=True))


# ---------------------------------------------------------------- pool
def build_pool(structures: pd.DataFrame, coconut: pd.DataFrame, keep_train: np.ndarray | None = None) -> pd.DataFrame:
    """全 train 構造 ∪ COCONUT (train 優先で key 一意)。keep_train で train 側を絞れる (parity 用)。"""
    from casmi.metric import strip_stereo_smiles

    s = structures if keep_train is None else structures[keep_train]
    tr = pd.DataFrame({"key": s["metric_key"].to_numpy(), "smiles": [strip_stereo_smiles(x) for x in s["normalized_smiles"]],
                       "formula": s["formula_rdkit"].to_numpy(),
                       "mass": neutral_equiv_mass(s["mono_mass"].to_numpy(float), s["net_charge"].to_numpy()),
                       "group_id": -1}).drop_duplicates("key")
    co = coconut[["key", "smiles", "formula", "mass"]].assign(group_id=-1)
    pool = merge_pools(tr, co).reset_index(drop=True)
    pool["pidx"] = np.arange(len(pool))
    return pool


# ---------------------------------------------------------------- 本体
def fuse_e2(e2_smiles: list, own_ranked: list, mode: str = "c2", alpha: float = 0.6, krr: float = 3.0,
            depth: int = 40) -> list:
    """PROP-035: E2 の list と自前の list (stereo 除去済み・重複除去済み) を metric key 単位で融合し、上位 depth 本を返す。

    c1 = E2 の list だけ (重複除去して depth 本)。c2 = s(k) = 1/(krr + r_E2) + alpha/(krr + r_own) (b421 cell 19 の fuse2 と同じ式で、
    主を E2 にしたもの)。同点は E2 → 自前の初出順。
    """
    e2 = dedupe_candidates(e2_smiles, depth)
    if mode == "c1":
        return e2
    assert mode == "c2", mode
    sc, smi_of, first = {}, {}, {}
    for w, lst in ((1.0, e2), (alpha, own_ranked[:depth])):
        for r, x in enumerate(lst, 1):
            k = official_key(x)
            if k is None:
                continue
            sc[k] = sc.get(k, 0.0) + w / (krr + r)
            smi_of.setdefault(k, x)
            first.setdefault(k, len(first))
    order = sorted(sc, key=lambda k: (-sc[k], first[k]))[:depth]
    return [smi_of[k] for k in order]


def predict(test: pd.DataFrame, ref: RefLib, pool: pd.DataFrame, pool_fp: np.ndarray, fpnet_paths, ranker_paths,
            device: str = "cpu", batch: int = 64, stats: dict | None = None, extra_keys: dict | None = None,
            return_scores: bool = False, fpnet_kind: str = "a", pool_fp_model: np.ndarray | None = None,
            lib_priority_tau: float | None = None, lib_demote_theta: float | None = None, pubchem: dict | None = None,
            engine2: dict | None = None, e2_mode: str = "c2", e2_alpha: float = 0.6, e2_krr: float = 3.0, e2_depth: int = 40,
            dreams_head: str | None = None, e2_post=None, pc_pop: tuple | None = None, promote: dict | None = None):
    """test (molecule_id / ms2_mzs / ms2_normalized_intensities / precursor_mz / adduct / ionization_mode) → 提出 df。

    extra_keys: {molecule_id: [pool に足す構造 (key, smiles, formula, mass)]} — parity 用 (panel の J 構造挿入)。
    fpnet_kind: "a" (A の FPNet、ECFP4 2048) / "public_pair" (PROP-008: 公開仕様の FPNet 対、fpnet_paths = [single, merged] × 対の数
    — P1 は公開の重み 1 対、③ は自前学習の OOF 2 half の 2 対で平均。pool_fp_model = pool の 6,930 bit FP)。
    lib_priority_tau: PROP-012 §2.4 の w probe。分子の lib_max 最大が τ 以上なら lib_max 降順 (同点は ranker の score 順) で並べる。
    None (既定) なら従来どおり ranker の score 順。
    pubchem: PROP-016 の上限つき PubChem。{"index_dir", "a_fpnet": [A の FPNet (ECFP4 2048) の重み], "bits_pub": 6,930 bit の選別,
    "k1", "n", "K", "s"}。A' の順位の上位 K 件の下の固定枠に PubChem の候補 (casmi.pubchem_cands) を差し込む。public_pair 専用。
    PROP-017 R1: さらに "ranker" (PubChem 専用 ranker のパス)・"features"・"m"・"m_feat" (既定 100) があれば、後段の上位 m_feat 本で特徴を
    作り、上位 m 本を ranker の score 平均で並べた先頭 n 本を差し込む (casmi.pubchem_rank)。
    lib_demote_theta: PROP-014 の w probe。lib_max (train の参照との最大 cos) が θ 以上の候補を最後尾へ送る
    (降格しない候補 → 降格した候補、それぞれ score 順、同点は pidx 昇順)。stats に件数を出す。None (既定) なら従来どおり。
    engine2: PROP-035 の公開 engine 2 の list {molecule_id (str): {"smiles": [...]}} (上位 40、b421 cell 6 の eng_runner の出力)。
    e2_mode "c1" = E2 の list をそのまま主に、"c2" = E2 主 (1/(K+r)) + 自前の上位 e2_depth 本 (α/(K+r)) の RRF (fuse_e2)。
    PubChem (R1) は融合後の list の key と重ならない候補を、並べた順に先頭 n 本だけ固定枠へ (R1 の並べ方は変えない)。
    e2_post: PROP-035 段 2 の後段 (casmi.e2_post.E2Post、E2 の list に popularity → GLACIER)。
    pc_pop: PROP-035 段 2 の R1 側の popularity = (PopLookup, λ, union 本数)。R1 の候補に窓内 pop 上位を足し、z(R1 の点) + λ·pop で並べ直す。
    promote: PROP-035 段 3 の昇格 {"pop": PopLookup, "lam", "tau_s", "tau_rel", "pop_min", "lib_tau"} (閾値は scripts/p035_s3_tau.py で T-alt から)。
    None (既定) なら従来どおり。
    dreams_head: PROP-039 の D (fine-tune 済み DreaMS + FP head、scripts/p038_head.py の .pt)。指定すると spectrum ごとの D の logits
    (casmi.dreams.fp_logits、正イオン・precursor ≤ 1000 だけ) から dfp_* 4 列 (features.dreams_fp_features) を作って ranker に渡す
    (ranker は dfp_* を含む X の model であること)。None (既定) なら従来どおり。
    """
    assert dreams_head is None or fpnet_kind == "public_pair", "D の特徴は 6,930 bit (public_pair) の構成だけ"
    assert lib_priority_tau is None or lib_demote_theta is None, "probe は 1 つずつ"
    assert pubchem is None or (fpnet_kind == "public_pair" and lib_priority_tau is None and lib_demote_theta is None), \
        "PubChem の差し込みは A' (public_pair) の素の並びにだけ"
    assert fpnet_kind in ("a", "public_pair"), fpnet_kind
    assert engine2 is None or (pubchem is not None and pubchem.get("ranker") and e2_mode in ("c1", "c2")), \
        "engine 2 の融合は R1 (PubChem 専用 ranker) つきの構成だけ"
    if fpnet_kind == "public_pair":
        assert pool_fp_model is not None and len(pool_fp_model) == len(pool), "公開 FPNet には pool の 6,930 bit FP が要る"
        assert not extra_keys, "extra_keys (parity 用) は public_pair では未対応"
    import lightgbm as lgb
    import torch

    from casmi.channels.fpnet import ADDUCT_ID, FPNet, batchify

    stats = {} if stats is None else stats
    t = test.reset_index(drop=True).copy()
    t["nm"] = neutral_mass(t["precursor_mz"].to_numpy(float), t["adduct"])
    unk = t["nm"].isna().to_numpy()
    is_pos = (t["ionization_mode"] == "positive").to_numpy()
    stats["unknown_adducts"] = {f"{a}|{m}": int(n) for (a, m), n in
                                Counter(zip(t.loc[unk, "adduct"], t.loc[unk, "ionization_mode"])).items()}
    stats["unknown_adduct_spectra"] = int(unk.sum())
    stats["unknown_adduct_spectra_pos"] = int((unk & is_pos).sum())
    stats["unknown_adduct_spectra_neg"] = int((unk & ~is_pos).sum())
    stats["unknown_adduct_frac"] = float(unk.mean()) if len(t) else 0.0
    # fallback (計数済み): 正イオンは [M+H]+、負イオンは [M-H]- 扱い (極性を見ないと負イオンで 2H ずれる — review I4)
    pm = t["precursor_mz"].to_numpy(float)
    t.loc[unk, "nm"] = np.where(is_pos[unk], pm[unk] - 1.007276467, pm[unk] + 1.007276467)
    pp = [preprocess(m, i, p) for m, i, p in zip(t["ms2_mzs"], t["ms2_normalized_intensities"], t["precursor_mz"])]
    t["np"] = [len(a) for a, _ in pp]
    stats["zero_peak_spectra"] = int((t["np"] == 0).sum())  # pp_v1 (1% 未満・precursor+2 Da 超の除去) で空になった spectrum
    pols = (t["ionization_mode"] == "positive").to_numpy()
    log(f"test spectra {len(t):,} / 分子 {t['molecule_id'].nunique():,} / peak 0 の spectrum {(t['np'] == 0).sum()}")

    # 候補 (分子内 spectrum の窓の和集合、0 件なら窓を広げる)
    idx = MassIndex(pool)
    cand, by_window = {}, Counter()
    for mid, g in t.groupby("molecule_id", sort=False):
        for p in WINDOWS:
            w = idx.window(g["nm"].to_numpy(), ppm=p)
            if len(w):
                break
        if len(w) == 0:  # 最近傍 50 件
            i = int(np.clip(np.searchsorted(idx.mass, g["nm"].median()), 0, len(idx.mass) - 1))
            w, p = np.arange(max(i - 25, 0), min(i + 25, len(idx.mass))), "nearest50"
        by_window[str(p)] += 1
        cand[mid] = w
    stats["molecules_by_window"] = dict(by_window)
    stats["frac_molecules_first_window_ok"] = by_window[str(WINDOW_PPM)] / max(len(cand), 1)
    if extra_keys:
        pool = pool.copy()
        add = []
        for mid, rows in extra_keys.items():
            for k, smi, f, m in rows:
                if k not in set(pool["key"].iloc[cand.get(mid, [])]):
                    add.append((mid, k, smi, f, m))
        if add:
            base = len(pool)
            ext = pd.DataFrame([a[1:] for a in add], columns=["key", "smiles", "formula", "mass"])
            ext["pidx"] = np.arange(base, base + len(ext))
            pool = pd.concat([pool, ext.assign(group_id=-1)], ignore_index=True)
            pool_fp = np.concatenate([pool_fp, fingerprints(ext["smiles"].tolist(), workers=4, ctx="fork")])
            for (mid, *_), pid in zip(add, ext["pidx"]):
                cand[mid] = np.append(cand[mid], pid)
    nc = np.array([len(v) for v in cand.values()])
    stats["candidates_per_molecule"] = {"min": int(nc.min()), "median": float(np.median(nc)), "max": int(nc.max())}
    assert nc.min() > 0
    log(f"候補 中央 {np.median(nc):.0f} / max {nc.max()}")

    # library・analog
    libs, anas = [], []
    for i in range(0, len(t), batch):
        sl = slice(i, i + batch)
        l, a = ref.search([pp[j][0] for j in range(*sl.indices(len(t)))], [pp[j][1] for j in range(*sl.indices(len(t)))],
                          t["precursor_mz"].to_numpy()[sl], pols[sl], t["nm"].to_numpy()[sl],
                          t["adduct"].to_numpy()[sl], t["molecule_id"].to_numpy()[sl])
        if len(l):
            l["row"] += i
            libs.append(l)
        a["row"] += i
        anas.append(a)
    lib = pd.concat(libs, ignore_index=True) if libs else pd.DataFrame(columns=["qid", "row", "key", "lib_cos",
                                                                                "lib_cos_same_adduct", "n_ref"])
    ana = pd.concat(anas, ignore_index=True)
    pidx_of_key = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    lib["pidx"] = pidx_of_key.reindex(lib["key"]).to_numpy()
    lib = lib.dropna(subset=["pidx"])
    ana["a_pidx"] = pidx_of_key.reindex(ref.key[ana["ref_row"].to_numpy()]).to_numpy()
    assert ana["a_pidx"].notna().all(), "analog の参照構造が pool に無い"
    ana["sim"] = np.maximum(ana["cos"], ana["cos_nl"])
    log(f"library {len(lib):,} 行 / analog {len(ana):,} 行")

    # FPNet logits (a: 2 half の平均 / public_pair: 公開 FPNet 対の 2 視点平均)
    dev = torch.device(device)
    if fpnet_kind == "public_pair":
        from casmi.channels.pubfp import load_pair, pair_logits

        # fpnet_paths = [single, merged] × 対の数 (P1 = 公開 1 対、③ = 自前 OOF 2 half の 2 対)。対ごとの logits を平均
        assert len(fpnet_paths) % 2 == 0 and fpnet_paths, fpnet_paths
        gidx = list(t.groupby("molecule_id", sort=False).indices.values())
        groups = [t.iloc[i] for i in gidx]
        L = np.zeros((len(t), 0), np.float32)
        n_pair = len(fpnet_paths) // 2
        for k in range(n_pair):
            nets = load_pair(fpnet_paths[2 * k], fpnet_paths[2 * k + 1], dev)
            out, pst = pair_logits(groups, nets, dev)
            if L.shape[1] == 0:
                L = np.zeros((len(t), out.shape[1]), np.float32)
            L[np.concatenate(gidx)] += out / n_pair
            del nets
        stats["public_fpnet"] = dict(pst, n_pair=n_pair)
        assert np.abs(L).sum(1).astype(bool).sum() == len(t) - pst.get("no_input_rows", 0), pst
    else:
        L = _a_fpnet_logits(t, pp, pols, fpnet_paths, dev)
    assert np.abs(L).sum() > 0
    LA = None
    if pubchem is not None:   # PROP-016: 前段の A の FPNet (ECFP4 2048、2 half の平均)
        LA = _a_fpnet_logits(t, pp, pols, pubchem["a_fpnet"], dev)
        assert np.abs(LA).sum() > 0
        from casmi.pubchem import PubChemIndex
        from casmi.pubchem_cands import capped_merge, pubchem_list

        pcx = PubChemIndex(pubchem["index_dir"])
        stats.update(pubchem_molecules=0, pubchem_inserted=0, pubchem_window_empty=0)
        # PROP-017 R1: PubChem の上位 m 本を PubChem 専用 ranker (seed 平均) で並べ、上位 n 本を固定枠へ
        pc_boosters = [lgb.Booster(model_file=str(p)) for p in pubchem.get("ranker", [])]
        if pc_boosters:
            from casmi.fp import _fp_one
            from casmi.pubchem_rank import a_fpnet_top, rank_pubchem, sim_features

            assert pool_fp_model is not None and pubchem.get("features") and pubchem.get("m"), "PubChem ranker の設定が欠けている"
            stats.update(pubchem_ranked_molecules=0, pubchem_ranked_candidates=0)
    LD = None
    if dreams_head is not None:   # PROP-039: D の logits (D を付けない行は NaN)
        from casmi.dreams import fp_logits

        LD, dst = fp_logits(t, str(dreams_head), device)
        stats.update(dst, dfp_molecules=0, dfp_scored_molecules=0)
        log(f"DreaMS 済 ({dst['dreams_rows']:,} / {len(t):,} spectrum)")
    log("FPNet 済")

    # MetFrag + 特徴 + ranker
    boosters = [lgb.Booster(model_file=str(p)) for p in ranker_paths]
    smi = pool["smiles"].to_numpy()
    frag_cache = {}
    rows_out, score_out = [], []
    lib_g = {k: v for k, v in lib.groupby("qid")}
    ana_g = {k: v for k, v in ana.groupby("qid")}
    for mid, g in t.groupby("molecule_id", sort=False):
        rows = g.index.to_numpy()
        pids = cand[mid]
        mf = np.zeros((len(pids), 3))
        for k, p in enumerate(pids):
            if p not in frag_cache:
                frag_cache[p] = fragment_masses(smi[p])
            vals, nps = [], []
            for r in rows:
                v, n = explained(pp[r][0].astype(np.float64), pp[r][1].astype(np.float64), t.at[r, "precursor_mz"],
                                 ion_masses(frag_cache[p], pols[r]))
                if np.isfinite(v):
                    vals.append(v)
                    nps.append(n)
            mf[k] = (np.mean(vals), np.max(vals), np.max(nps)) if vals else (np.nan, np.nan, 0)
        dppm = (np.abs(pool["mass"].to_numpy()[pids][:, None] - g["nm"].to_numpy()[None, :])
                / g["nm"].to_numpy()[None, :] * 1e6).min(1)
        cu = pd.DataFrame({"pidx": pids, "dppm": dppm, "mf_mean": mf[:, 0], "mf_max": mf[:, 1], "mf_npeak_max": mf[:, 2]})
        f = unit_features(cu, rows, lib_g.get(mid), ana_g.get(mid), L[rows], pool_fp, pool_fp_model)
        if LD is not None:   # PROP-039: dfp_* (D を付けた spectrum だけ、付かない分子は NaN = ranker の欠損)
            from casmi.channels.features import dreams_fp_features

            for k, v in dreams_fp_features(LD[rows], np.unpackbits(pool_fp_model[pids], axis=1)[:, :LD.shape[1]]).items():
                f[k] = v
            stats["dfp_molecules"] += int(f["dfp_ll_mean"].notna().any())
            stats["dfp_scored_molecules"] += 1
        cols = boosters[0].feature_name()
        sc = np.mean([b.predict(f[cols], num_iteration=b.best_iteration) for b in boosters], 0)
        if lib_demote_theta is not None:
            dem = f["lib_max"].to_numpy() >= lib_demote_theta
            order = np.lexsort((pids, -sc, dem))
            stats["lib_demote_candidates"] = stats.get("lib_demote_candidates", 0) + int(dem.sum())
            stats["lib_demote_molecules"] = stats.get("lib_demote_molecules", 0) + int(dem.any())
            stats["lib_demote_scored_molecules"] = stats.get("lib_demote_scored_molecules", 0) + 1
        elif lib_priority_tau is not None and f["lib_max"].max() >= lib_priority_tau:
            order = np.lexsort((pids, -sc, -f["lib_max"].to_numpy()))
            stats["lib_priority_molecules"] = stats.get("lib_priority_molecules", 0) + 1
        else:
            order = np.lexsort((pids, -sc))
        if return_scores:
            score_out.append(f.assign(molecule_id=mid, pidx=pids, key=pool["key"].to_numpy()[pids], score=sc))
        ranked = dedupe_candidates([smi[pids[o]] for o in order], MAX_RANK if engine2 is None else e2_depth)
        if engine2 is not None:   # PROP-035: 融合 (または E2 だけ) の list に置き換えてから PubChem を差し込む
            e2s = (engine2.get(str(mid)) or {}).get("smiles") or []
            stats["e2_missing"] = stats.get("e2_missing", 0) + int(not e2s)
            if e2s:
                fused = fuse_e2(e2s, ranked, e2_mode, e2_alpha, e2_krr, e2_depth)
                if e2_post is not None:   # PROP-035 段 2: popularity → GLACIER (casmi.e2_post)
                    fused = e2_post(mid, fused)
                stats["e2_top1_changed"] = stats.get("e2_top1_changed", 0) + int(fused[:1] != ranked[:1])
                ranked = fused
            stats["e2_list_len_sum"] = stats.get("e2_list_len_sum", 0) + len(ranked)
        if pubchem is not None:
            keys = pool["key"].to_numpy()[pids]
            pcl, rec = pubchem_list(pcx, g["nm"].to_numpy(), LA[rows], L[rows], dict(zip(keys, smi[pids])),
                                    pubchem["bits_pub"], k1=pubchem["k1"], n=pubchem.get("m_feat", 100) if pc_boosters else pubchem["n"],
                                    details=bool(pc_boosters),
                                    **({"pop": pc_pop[0].pop, "pop_union": pc_pop[2]} if pc_pop is not None else {}))
            if pc_pop is not None:
                stats["pc_pop_union_added"] = stats.get("pc_pop_union_added", 0) + rec.get("pop_union_added", 0)
            if pc_boosters and pcl:
                cd = pd.DataFrame(rec["cand"]).assign(qid=mid, logwin=np.log1p(rec["window_n"]))
                mfv = []
                for sm, r2 in zip(cd["smiles"], cd["r2"]):
                    if r2 > pubchem["m"]:      # 並べるのは上位 m 本だけ (MetFrag・類縁は特徴の百分位・最大差に使わない)
                        mfv.append(0.0)
                        continue
                    fr = fragment_masses(sm)
                    vals = [v for v, _ in (explained(pp[r][0].astype(np.float64), pp[r][1].astype(np.float64),
                                                     t.at[r, "precursor_mz"], ion_masses(fr, pols[r])) for r in rows) if np.isfinite(v)]
                    mfv.append(float(np.mean(vals)) if vals else 0.0)
                cd["mf"] = mfv
                top = a_fpnet_top(L[rows], pool_fp_model[pids], 5)
                sel = (cd["r2"] <= pubchem["m"]).to_numpy()
                pce = [_fp_one(sm) for sm in cd.loc[sel, "smiles"]]
                assert all(x is not None for x in pce), f"{mid}: PubChem の候補の ECFP4 が作れない"
                cd["sim5"], cd["sim1"] = 0.0, 0.0
                s5, s1_ = sim_features(np.stack(pce), pool_fp[pids][top])
                cd.loc[sel, "sim5"], cd.loc[sel, "sim1"] = s5, s1_
                if LD is not None and "d2_pct" in pubchem["features"]:   # PROP-039 受け手 C1: R1 に D の特徴 (全 100 本で作る)
                    from casmi.channels.pubfp import _fp_one as _fp_pub
                    from casmi.pubchem_rank import d2_features

                    okd = ~np.isnan(LD[rows][:, 0])
                    if okd.any():
                        Bd = np.stack([_fp_pub(sm)[pubchem["bits_pub"]] for sm in cd["smiles"]]).astype(bool)
                        cd["d2"] = np.stack([loglik(LD[r], Bd) for r in rows[okd]], 1).mean(1)
                        stats["r1_d2_molecules"] = stats.get("r1_d2_molecules", 0) + 1
                    else:
                        cd["d2"] = np.nan
                    cd = d2_features(cd)
                cd = rank_pubchem(cd, pc_boosters, pubchem["features"], m=pubchem["m"])
                if pc_pop is not None and len(cd) > 1:   # PROP-035 段 2: z(R1 の点) + λ·pop で並べ直す (b421 の v17 patch の形)
                    pv = np.nan_to_num(pc_pop[0].many(cd["smiles"].tolist()), nan=0.0)
                    zs = (cd["sc"] - cd["sc"].mean()) / (cd["sc"].std(ddof=0) + 1e-9)
                    cd = cd.assign(sc_pop=zs + pc_pop[1] * pv).sort_values(["sc_pop", "r2"], ascending=[False, True]).reset_index(drop=True)
                pcl = list(zip(cd["smiles"], cd["key"]))
                if engine2 is not None:   # 融合 list と同じ構造 (E2 の ChEBI/LM は大半が PubChem にもある) を除いてから先頭 n 本
                    have = {official_key(x) for x in ranked}
                    n0 = len(pcl)
                    pcl = [(x, k) for x, k in pcl if official_key(strip_stereo_smiles(x) or x) not in have]
                    stats["e2_pc_dup_removed"] = stats.get("e2_pc_dup_removed", 0) + n0 - len(pcl)
                pcl = pcl[:pubchem["n"]]
                stats["pubchem_ranked_molecules"] += 1
                stats["pubchem_ranked_candidates"] += len(cd)
            stats["pubchem_window_empty"] += int(rec["window_n"] == 0)
            stats["pubchem_molecules"] += int(len(pcl) > 0)
            merged = capped_merge(ranked, [x for x, _ in pcl], K=pubchem["K"], s=pubchem["s"], n=pubchem["n"])
            ranked = dedupe_candidates(merged, MAX_RANK)
            stats["pubchem_inserted"] += sum(1 for x, _ in pcl if x in set(merged))
            if promote is not None and pc_boosters and pcl:   # PROP-035 段 3: PubChem の先頭を 1 位へ (scripts/p035_s3_tau.py と同じ規則)
                lm = float(np.nanmax(f["lib_max"].to_numpy())) if len(f) else 0.0
                r = cd.loc[cd["key"] == pcl[0][1]]
                if lm < promote["lib_tau"] and len(r):
                    zs = (cd["sc"] - cd["sc"].mean()) / (cd["sc"].std(ddof=0) + 1e-9)
                    pt = promote["pop"].get(pcl[0][0])
                    pt = 0.0 if not np.isfinite(pt) else pt
                    S = float(zs.loc[r.index[0]]) + promote["lam"] * pt
                    rel = float(r["s2"].iloc[0]) - float(np.nanmax(f["fp_ll_mean"].to_numpy()))
                    if (S > promote["tau_s"] and pt >= promote["pop_min"]) or rel > promote["tau_rel"]:
                        tk = official_key(strip_stereo_smiles(pcl[0][0]) or pcl[0][0])
                        ranked = [x for x in ranked if official_key(x) == tk][:1] + [x for x in ranked if official_key(x) != tk]
                        stats["promoted"] = stats.get("promoted", 0) + 1
                        stats["promoted_by_rel"] = stats.get("promoted_by_rel", 0) + int(rel > promote["tau_rel"])
                    stats["promote_eligible"] = stats.get("promote_eligible", 0) + 1
        elif engine2 is not None:
            ranked = ranked[:MAX_RANK]
        assert ranked, f"{mid}: 候補 0"
        rows_out.append((mid, ";".join(ranked)))
    log(f"採点 済 (MetFrag 断片 {len(frag_cache):,} 構造)")
    sub = pd.DataFrame(rows_out, columns=["molecule_id", "smiles"])
    if return_scores:
        return sub, stats, pd.concat(score_out, ignore_index=True)
    return sub, stats


def _a_fpnet_logits(t: pd.DataFrame, pp: list, pols: np.ndarray, paths, dev) -> np.ndarray:
    """A の FPNet (ECFP4 2048) の logits (重みの平均)。"""
    import torch

    from casmi.channels.fpnet import ADDUCT_ID, FPNet, batchify

    mz, it, mask = batchify([a for a, _ in pp], [w for _, w in pp])
    add = np.array([ADDUCT_ID.get(x, 0) for x in t["adduct"]], np.int64)
    L = np.zeros((len(t), 2048), np.float32)
    for path in paths:
        net = FPNet().to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        net.eval()
        with torch.no_grad():
            for i in range(0, len(t), 512):
                s = slice(i, i + 512)
                x = [torch.as_tensor(v[s]).to(dev) for v in (mz, it)]
                out = net(x[0], x[1], torch.as_tensor(mask[s]).to(dev), torch.as_tensor(
                    t["precursor_mz"].to_numpy(np.float32)[s]).to(dev), torch.as_tensor(pols[s].astype(np.int64)).to(dev),
                    torch.as_tensor(add[s]).to(dev))
                L[s] += out.float().cpu().numpy() / len(paths)
    return L


def verify_assets(asset_dir: Path, manifest: dict) -> int:
    """manifest の sha256 と全ファイルを照合。不一致・欠落があれば例外 (Dataset の版ずれ・部分 upload を黙って走らせない)。"""
    import hashlib

    bad = []
    for rel, want in manifest["sha256"].items():
        p = Path(asset_dir) / rel
        if not p.exists():
            bad.append(f"欠落 {rel}")
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        if h.hexdigest() != want:
            bad.append(f"sha256 不一致 {rel}")
    assert not bad, f"資産の照合に失敗: {bad[:10]}"
    return len(manifest["sha256"])


def load_assets(asset_dir: Path):
    a = Path(asset_dir)
    man = json.load(open(a / "manifest.json"))
    n = verify_assets(a, man)
    print(f"LOADED assets sha256 照合 {n} ファイル一致", flush=True)
    return {
        "structures": pd.read_parquet(a / "train_structures.parquet"),
        "coconut": pd.read_parquet(a / "coconut_2026-10.parquet"),
        "excluded_rows": pd.read_parquet(a / "excluded_rows.parquet")["row"].to_numpy(),
        "fpnet": [a / f for f in man["fpnet"]],
        # PROP-008 P1: 公開 FPNet 対 (single, merged) と pool の 6,930 bit FP。fpnet_kind が無い旧 manifest は A
        "fpnet_kind": man.get("fpnet_kind", "a"),
        "pool_fp_model": (np.load(a / man["pool_fp_model"]) if man.get("pool_fp_model") else None),
        "ranker": [a / f for f in man["ranker"]],
        # PROP-016: 上限つき PubChem (前段の A の FPNet と設定)。索引は別の Dataset (NB 側で場所を探して index_dir に入れる)
        "a_fpnet": [a / f for f in man.get("a_fpnet", [])],
        "pubchem": man.get("pubchem"),
        # PROP-039: D (DreaMS + FP head) の重み。manifest に無ければ None (従来どおり)
        "dreams_head": (a / man["dreams_head"]) if man.get("dreams_head") else None,
        "manifest": man,
    }
