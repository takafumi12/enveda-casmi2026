#!/usr/bin/env python3
"""PROP-006 §2.2 G0-c / G0-d / G0-e: PubChem 窓での正解の FPNet 順位 (recall@K) と 1 分子あたりの処理秒。

対象 = `p006_truth_pc.py` の分類が pubchem_only の分子 (正解がベースラインの候補源に無く、PubChem 窓にある)。
パイプラインの順序は固定 (R6): 質量窓 → ECFP + FPNet 対数尤度 (spectrum 平均) → 上位から metric key を遅延計算し、
A の候補 (同じ query の pool 窓、強制挿入・自 group の行を除く) と重複する key・リスト内の重複 key を飛ばして
上位 KMAX 本の別リストを作る → その KMAX 本に MetFrag-lite。
FPNet: J は 2 本の平均 (A と同じ)、学習 fold の query は自 group と逆の half (A と同じ)。R4: J は h0 単独でも採点。
並べ方: fp = FPNet のみ / mf@K = 上位 K を MetFrag 平均で並べ替え / rs@K = 上位 K を (FPNet 順位 + MetFrag 順位) で並べ替え。
出力: data/processed/p006/rank_gate.parquet (分子ごと) + --out に要約
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.metfrag import explained, fragment_masses, ion_masses  # noqa: E402
from casmi.fp import N_BITS, ecfp4_bits, loglik  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.pool import neutral_mass, truth_keyset  # noqa: E402
from casmi.pubchem import IDX_DIR, PubChemIndex  # noqa: E402
from casmi.spectra import Store  # noqa: E402

P002 = ROOT / "data/processed/p002"
SETS = {"t0": P002, "t101": ROOT / "data/processed/p005_rs101", "t102": ROOT / "data/processed/p005_rs102"}
OUT = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006"))  # 試験用に差し替え可
KS = (25, 50, 100, 200)
KMAX = max(KS)
G = {}


def a_keys(qid) -> set:
    return G["akeys"].get(qid, set())


def build_list(qid, rows, masses, Ls: dict):
    """1 分子の PubChem 別リスト。Ls = {名前: logits [n_spec, N_BITS]}。戻り値は記録用 dict。"""
    ix = G["ix"]
    t = {}
    t0 = time.perf_counter()
    w = ix.window(masses)
    t["t_window"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    smi = ix.smiles(w)
    bits, ok = [], []
    for s in smi:
        b = ecfp4_bits(s)
        ok.append(b is not None)
        bits.append(b if b is not None else np.zeros(N_BITS, bool))
    bits = np.array(bits, bool).reshape(len(w), N_BITS)
    ok = np.array(ok, bool)
    t["t_ecfp"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = {}
    for name, L in Ls.items():
        ll = np.stack([loglik(L[j], bits) for j in range(len(L))], 1).mean(1) if len(w) else np.zeros(0)
        scores[name] = np.where(ok, ll, -np.inf)
    t["t_loglik"] = time.perf_counter() - t0
    return w, smi, scores, t


def walk(w, smi, score, ak: set, truth: frozenset, charge):
    """FPNet 降順に key を遅延計算 → A と重複・リスト内重複を飛ばして上位 KMAX 本。電荷 0 の表記を優先する
    (同じ key の荷電種が先に来たら、後から来た電荷 0 の SMILES に差し替える。順位は先着の位置)。"""
    o = np.lexsort((w, -score))
    lst, seen, nkey, n_dup_a = [], {}, 0, 0
    for i in o:
        if not np.isfinite(score[i]):
            break
        k = metric_key(smi[i])
        nkey += 1
        if k is None:
            continue
        if k in ak:
            n_dup_a += 1
            continue
        if k in seen:
            j = seen[k]
            if lst[j][3] != 0 and charge[i] == 0:
                lst[j] = (lst[j][0], smi[i], k, 0, lst[j][4])
            continue
        if len(lst) >= KMAX:
            break
        seen[k] = len(lst)
        lst.append((int(w[i]), smi[i], k, int(charge[i]), float(score[i])))
    pos = next((j + 1 for j, x in enumerate(lst) if x[2] in truth), 0)
    return lst, pos, nkey, n_dup_a


def metfrag(lst, rows):
    st, pos_mode = G["store"], G["pos"]
    specs = [(st.get(r), st.precursor_mz[r], pos_mode[r]) for r in rows]
    mf = np.zeros(len(lst))
    for i, x in enumerate(lst):
        f = fragment_masses(x[1]).astype(np.float64)
        vals = []
        for (mz, it), pm, ps in specs:
            v, _ = explained(mz.astype(np.float64), it.astype(np.float64), pm, ion_masses(f, ps))
            if np.isfinite(v):
                vals.append(v)
        mf[i] = np.mean(vals) if vals else 0.0
    return mf


def reorder_pos(lst, mf, truth, K):
    """上位 K を MetFrag 平均 (mf) / 順位和 (rs) で並べ替えたときの正解の位置 (K 外・無しは 0)。"""
    n = min(K, len(lst))
    if n == 0:
        return 0, 0
    keys = [x[2] for x in lst[:n]]
    tp = next((j for j, k in enumerate(keys) if k in truth), -1)
    if tp < 0:
        return 0, 0
    m = mf[:n]
    o_mf = np.lexsort((np.arange(n), -m))
    fr = np.arange(n)
    mr = np.empty(n)
    mr[o_mf] = np.arange(n)
    o_rs = np.lexsort((fr, fr + mr))
    return int(np.where(o_mf == tp)[0][0]) + 1, int(np.where(o_rs == tp)[0][0]) + 1


def work(task):
    qid, rows, masses, truth_smiles, Ls = task
    truth = truth_keyset(truth_smiles)
    ix = G["ix"]
    t_all = time.perf_counter()
    w, smi, scores, t = build_list(qid, rows, masses, Ls)
    rec = {"qid": qid, "pc_window_n": len(w), **t}
    charge = np.asarray(ix.charge[w]) if len(w) else np.zeros(0)
    ak = a_keys(qid)
    for name, sc in scores.items():
        t0 = time.perf_counter()
        lst, pos, nkey, nda = walk(w, smi, sc, ak, truth, charge)
        rec[f"t_walk_{name}"] = time.perf_counter() - t0
        rec[f"pos_fp_{name}"] = pos
        rec[f"list_len_{name}"] = len(lst)
        rec[f"n_key_{name}"] = nkey
        rec[f"n_dup_a_{name}"] = nda
        if name == "main":
            t0 = time.perf_counter()
            mf = metfrag(lst, rows)
            rec["t_metfrag"] = time.perf_counter() - t0
            for K in KS:
                rec[f"pos_mf{K}"], rec[f"pos_rs{K}"] = reorder_pos(lst, mf, truth, K)
            # 別リスト全体 (M2 の枠の候補、後段で並べ替えて再利用)
            rec["lst_smiles"] = [x[1] for x in lst]
            rec["lst_keys"] = [x[2] for x in lst]
            rec["lst_fp"] = [x[4] for x in lst]
            rec["lst_mf"] = [float(v) for v in mf]
    rec["t_total"] = time.perf_counter() - t_all
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default="J-alt,J-np,J-c1,train_f4")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", default="pubchem_only", choices=["pubchem_only", "all", "timing"],
                    help="all = 被覆内 (希釈の計算用) と pubchem_only の両方 (nowhere は両 arm 0 点なので除く)。"
                         "timing = nowhere も含む全分子 (提出時の実行時間の実測用)")
    ap.add_argument("--extraction", default="t0", choices=list(SETS))
    ap.add_argument("--kmax", type=int, default=200, help="別リストの長さ (MetFrag を掛ける本数)")
    a = ap.parse_args()
    global KMAX, KS
    KMAX = a.kmax
    KS = tuple(k for k in KS if k <= KMAX)
    assert KMAX in KS
    P = SETS[a.extraction]
    t0 = time.time()
    tp = pd.read_parquet(OUT / "truth_pc.parquet")
    tp["grp"] = np.where(tp["set"] == "train", "train_f" + tp["fold"].astype(str), tp["set"])
    cls = {"pubchem_only": ["pubchem_only"], "all": ["pubchem_only", "base"],
           "timing": ["pubchem_only", "base", "nowhere"]}[a.mode]
    tgt = tp[tp["cls"].isin(cls) & tp["grp"].isin(a.groups.split(","))]
    if a.extraction != "t0":   # 再抽出は J-alt のみ (p005_resample)
        tgt = tgt[tgt["set"] == "J-alt"]
    if a.limit:
        tgt = tgt.groupby("grp").head(a.limit)
    print(f"対象 {len(tgt):,} 分子 {tgt['grp'].value_counts().to_dict()}", flush=True)
    # A の候補 key = p006_a_lists の自然被覆 pool (強制挿入行・学習 fold の query では COCONUT に無い自 group の構造を除いたもの)
    al = pd.read_parquet(OUT / "a_lists" / a.extraction / "s0.parquet", columns=["qid", "key"])
    al = al[al["qid"].isin(tgt["qid"]) & al["key"].notna()]
    akeys = al.groupby("qid")["key"].apply(set).to_dict()
    gid = tgt.set_index("qid")["group_id"]
    is_tr = tgt.set_index("qid")["set"].eq("train")
    clsq = tgt.set_index("qid")["cls"]
    n_l2 = 0
    for qid, tr in zip(tgt["qid"], tgt["truth_smiles"]):   # 配線の検査: pubchem_only の正解は A の候補に無い
        hit = bool(truth_keyset(tr) & akeys.get(qid, set()))
        assert not (hit and clsq[qid] == "pubchem_only"), f"{qid}: pubchem_only の正解が A の候補にある"
        n_l2 += int(clsq[qid] == "base" and not hit)
    print(f"被覆内だが A の窓に正解が無い (L2) 分子 {n_l2}", flush=True)
    G["akeys"] = akeys
    # spectrum と FPNet logits
    qs = pd.read_parquet(P / "query_spectra.parquet")
    qs = qs[qs["qid"].isin(tgt["qid"])]
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct",
                                                                               "ionization_mode"])
    qs = qs.merge(meta[["row", "precursor_mz", "adduct"]], on="row", how="left")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    lrows = np.load(P / "fpnet_logit_rows.npy")
    lpos = pd.Series(np.arange(len(lrows)), index=lrows)
    L0 = np.load(P / "fpnet_h0_logits.npy", mmap_mode="r")
    L1 = np.load(P / "fpnet_h1_logits.npy", mmap_mode="r")
    G["ix"] = PubChemIndex(os.environ.get("P006_IDX", IDX_DIR))
    G["store"] = Store()
    G["pos"] = (meta["ionization_mode"] == "positive").to_numpy()
    tasks = []
    for qid, d in qs.groupby("qid"):
        rows = d["row"].to_numpy()
        pos = lpos.reindex(rows).to_numpy()
        assert not np.isnan(pos).any(), f"{qid}: FPNet logits が無い"
        pos = pos.astype(np.int64)
        l0, l1 = L0[pos].astype(np.float32), L1[pos].astype(np.float32)
        if is_tr[qid]:   # 自 group と逆の half (p002_features._logits と同じ)
            Ls = {"main": l1 if gid[qid] % 2 == 0 else l0}
        else:
            Ls = {"main": (l0 + l1) / 2, "h0": l0}
        tasks.append((qid, rows, d["m"].to_numpy(), tgt.set_index("qid").at[qid, "truth_smiles"], Ls))
    assert len(tasks) == len(tgt)
    res = []
    with get_context("fork").Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(work, tasks, chunksize=1)):
            res.append(r)
            if i % 200 == 0:
                print(f"  {i:,}/{len(tasks):,} {time.time() - t0:.0f}s", flush=True)
    df = tgt[["qid", "grp", "set", "fold", "group_id"]].merge(pd.DataFrame(res).drop(columns=["pc_window_n"]),
                                                               on="qid").merge(tp[["qid", "pc_window_n"]], on="qid")
    assert (df["list_len_main"] > 0).mean() > 0.9, "別リストがほぼ空 (配線を疑う)"
    df.to_parquet(OUT / f"rank_gate_{a.mode}_{a.extraction}{'' if KMAX == 200 else f'_k{KMAX}'}.parquet", index=False)
    df_all = df
    df = df[df["qid"].isin(tp.loc[tp["cls"] == "pubchem_only", "qid"])]   # 要約は pubchem_only のみ (時間は全分子も)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for k, d in df.groupby("grp"):
        s = {"n_pubchem_only": len(d)}
        for v in ["main", "h0"]:
            c = f"pos_fp_{v}"
            if c in d and d[c].notna().all():
                s[f"recall_fp_{v}"] = {K: float(((d[c] >= 1) & (d[c] <= K)).mean()) for K in (1, 5, 10, *KS)}
        for K in KS:
            s[f"recall_top5_after_mf@{K}"] = float(((d[f"pos_mf{K}"] >= 1) & (d[f"pos_mf{K}"] <= 5)).mean())
            s[f"recall_top5_after_rs@{K}"] = float(((d[f"pos_rs{K}"] >= 1) & (d[f"pos_rs{K}"] <= 5)).mean())
        tt = d["t_total"]
        s["sec_per_mol"] = {"p50": float(tt.median()), "p90": float(tt.quantile(.9)), "p99": float(tt.quantile(.99)),
                            "max": float(tt.max())}
        s["sec_parts_median"] = {c: float(d[c].median()) for c in d.columns if c.startswith("t_")}
        summ[k] = s
    tt = df_all["t_total"]
    summ["_all_molecules"] = {"n": len(df_all), "p50": float(tt.median()), "p90": float(tt.quantile(.9)),
                              "p99": float(tt.quantile(.99)), "max": float(tt.max()),
                              "h_400xp99x2": 400 * float(tt.quantile(.99)) * 2 / 3600}
    json.dump({"summary": summ, "KS": KS, "KMAX": KMAX, "mode": a.mode, "extraction": a.extraction, "seconds": round(time.time() - t0)},
              open(out / f"rank_gate_{a.mode}_{a.extraction}{'' if KMAX == 200 else f'_k{KMAX}'}.json", "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
