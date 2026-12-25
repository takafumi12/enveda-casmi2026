"""PROP-069 起案の下調べ (p069-scope): J-np を「攻めの両 engine が見ていない panel」にするとき、外すもの・外せないものの件数と、
検出力の見込みを数える。読むだけ + 小さい集計 (CPU のみ、学習・GPU なし)。.venv (rdkit 2026.3.3) で動かす。

数えるもの:
  1. J-np 250 構造の露出: train の spectrum (np-examples / 他ライブラリ)、engine 1 の v2-pool (src)、engine 2 の pool
     (COCONUT・BIO・train)、MSG (GLACIER/ICEBERG の学習)、fold-safe FPNet の split (np fold)、engine 1 の fragnet の学習 sid
  2. 兄弟: J-np の正解と、J-np を除いた train 構造の ECFP4 2048 の最大 Tanimoto (≥ 0.7 / 0.85)。兄弟を外す場合に
     学習から抜ける構造の数 (train 構造のうち J-np のどれかと ≥ 0.7)
  3. ranker の学習行: engine 2 (a) prvsiyan 819 群・(b) megayak の Q 別の行数
  4. engine どうしの食い違いの見込み (proxy): p066 の同じ Ahmed 窓での FPNet 単独の正解順位 (A+B / engine 2 / F100)
  5. 検出力: 過去の部品の手元の再生 (p060・p064・p068) の分子ごとの ΔRR の SD → n=250 の MDE

出力: experiments/evidence/p069-scope/{scope.json,jnp_exposure.parquet}
実行: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p069_scope.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p067_data import _fp, _init, _maxsim_w  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
AS = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets"
EV = ROOT / "experiments/evidence/p069-scope"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
NP_LIB = "enveda-np-examples"


def rr(rank):
    r = np.asarray(rank, dtype=float)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def mde(sd, n):
    return 2.8 * sd / np.sqrt(n)


def main():
    EV.mkdir(parents=True, exist_ok=True)
    out = {}

    # ---- 1. J-np の構造と露出 ----
    pan = pd.read_parquet(SPLIT / "panels.parquet")
    jnp = pan[pan.panel == "J-np"][["molecule_id", "group_id", "truth_smiles", "mono_mass"]].copy()
    assert len(jnp) == 250, len(jnp)
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "metric_key", "ik14_rdkit", "normalized_smiles"])
    gj = groups[groups.group_id.isin(set(jnp.group_id))]
    keys = set(gj.metric_key.dropna())
    ik14 = set(gj.ik14_rdkit.dropna())
    g2key = gj.dropna(subset=["metric_key"]).drop_duplicates("group_id").set_index("group_id").metric_key
    jnp["key"] = jnp.group_id.map(g2key)
    assert jnp.key.notna().all()
    out["jnp"] = {"n_mol": 250, "n_metric_keys_in_groups": len(keys), "n_ik14_in_groups": len(ik14)}

    rows = pd.read_parquet(SPLIT / "rows.parquet", columns=["row", "group_id", "ingest_lib"])
    rj = rows[rows.group_id.isin(set(jnp.group_id))]
    by_lib = rj.groupby("ingest_lib").agg(n_spec=("row", "size"), n_struct=("group_id", "nunique")).sort_values("n_spec", ascending=False)
    out["train_spectra_of_jnp"] = {
        "n_spec_total": int(len(rj)),
        "n_spec_np_examples": int((rj.ingest_lib == NP_LIB).sum()),
        "n_spec_other_libs": int((rj.ingest_lib != NP_LIB).sum()),
        "n_struct_with_other_lib": int(rj[rj.ingest_lib != NP_LIB].group_id.nunique()),
        "by_lib": {k: [int(v.n_spec), int(v.n_struct)] for k, v in by_lib.iterrows()},
        "frac_of_train_rows": float(len(rj) / len(rows)),
    }
    per = jnp.set_index("group_id")
    per["n_other_lib_spec"] = rj[rj.ingest_lib != NP_LIB].groupby("group_id").size()
    per["n_other_lib_spec"] = per["n_other_lib_spec"].fillna(0).astype(int)

    # engine 1 の v2-pool (src 1 = train のみ、2 = COCONUT のみ、3 = 両方、engines doc §1 の読み)
    pm = pd.read_parquet(AS / "casmi26-v2-pool/pool_meta.parquet", columns=["key", "src", "train_sid"])
    pmj = pm[pm.key.isin(keys)]
    per["e1_pool_src"] = per.key.map(pmj.drop_duplicates("key").set_index("key").src)
    out["engine1_pool"] = {
        "jnp_in_pool": int(per.e1_pool_src.notna().sum()),
        "src_counts": {str(int(k)): int(v) for k, v in per.e1_pool_src.value_counts().items()},
        "train_only_src1": int((per.e1_pool_src == 1).sum()),
    }
    # engine 1 の train_structs (sid) と fragnet の学習 sid
    st = pd.read_parquet(AS / "casmi26-v2-pool/train_structs.parquet", columns=["sid", "key", "inchikey14"])
    sid_j = set(st[st.key.isin(keys) | st.inchikey14.isin(ik14)].sid.astype(int))
    fn = pickle.load(open(AS / "casmi26-v4b-models/code/fe_v4/res/fragnet/sets.pkl", "rb"))
    fn_sid = [int(x["sid"]) for x in fn]
    fn_in = [s for s in fn_sid if s in sid_j]
    out["engine1_fragnet"] = {"n_items": len(fn_sid), "n_unique_sid": len(set(fn_sid)), "items_with_jnp_sid": len(fn_in),
                              "jnp_sids_in_fragnet": len(set(fn_in)), "n_jnp_sids": len(sid_j)}
    # fold-safe FPNet (dmitrii) の split: np fold と J-np
    fs = pd.read_parquet(ROOT / "data/external/fold-safe-fpnet/split.parquet")
    np_fold_keys = set(fs[fs.fold == "np"].key.dropna())
    hold_keys = set(fs[fs.fold == "hold"].key.dropna())
    out["fold_safe_split"] = {"np_fold_rows": int((fs.fold == "np").sum()), "jnp_in_np_fold": int(jnp.key.isin(np_fold_keys).sum()),
                              "jnp_in_hold": int(jnp.key.isin(hold_keys).sum()),
                              "np_fold_not_jnp": int(len(np_fold_keys - set(jnp.key)))}
    # engine 2 の pool: COCONUT (prvsiyan) ・BIO (ChEBI/LM)・train 構造
    coco = pickle.load(open(AS / "coconut-casmi26-candidates/coco_meta.pkl", "rb"))
    bio = pickle.load(open(ROOT / "data/external/chebi_lipidmaps/bio_meta.pkl", "rb"))
    ck, bk = set(coco["keys"]), set(bio["keys"])
    # 照合は metric key と IK14 (prvsiyan の keys は IK14 と読める) の両方
    per["e2_coco"] = jnp.set_index("group_id").key.isin(ck).values
    per["e2_bio"] = jnp.set_index("group_id").key.isin(bk).values
    out["engine2_pool"] = {"jnp_in_coconut_by_metric_key": int(per.e2_coco.sum()), "jnp_in_bio_by_metric_key": int(per.e2_bio.sum()),
                           "jnp_in_coco_or_bio": int((per.e2_coco | per.e2_bio).sum()),
                           "jnp_ik14_in_coconut": int(len(ik14 & ck))}
    # MSG (GLACIER/ICEBERG の学習)
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["key", "fold"])
    msg_tr = set(msg[msg.fold.isin(["train", "val"])].key.dropna())
    msg_all = set(msg.key.dropna())
    per["in_msg_trainval"] = per.key.isin(msg_tr)
    out["msg"] = {"jnp_in_msg_trainval": int(per.in_msg_trainval.sum()), "jnp_in_msg_any": int(per.key.isin(msg_all).sum())}

    # ---- 2. 兄弟 (ECFP4 2048、J-np の group を除いた train 構造) ----
    tr_groups = groups[~groups.group_id.isin(set(jnp.group_id))].drop_duplicates("group_id")
    tr_smi = tr_groups.normalized_smiles.tolist()
    with Pool(WORKERS) as P:
        lib = P.map(_fp, tr_smi, chunksize=2000)
        qf = P.map(_fp, jnp.truth_smiles.tolist(), chunksize=10)
    lib_ok = [b for b in lib if b is not None]
    with Pool(WORKERS, initializer=_init, initargs=(lib_ok,)) as P:
        per["maxsim_train"] = P.map(_maxsim_w, qf, chunksize=5)
    # train 側から見た「J-np のどれかと ≥ τ」の構造数 (兄弟も外す案の学習の減り)
    q_ok = [b for b in qf if b is not None]
    with Pool(WORKERS, initializer=_init, initargs=(q_ok,)) as P:
        tr_max = np.array(P.map(_maxsim_w, lib, chunksize=2000), dtype=float)
    out["siblings"] = {
        "jnp_maxsim_ge070": int((per.maxsim_train >= 0.7).sum()),
        "jnp_maxsim_ge085": int((per.maxsim_train >= 0.85).sum()),
        "jnp_maxsim_median": float(per.maxsim_train.median()),
        "train_structs_ge070_to_any_jnp": int(np.nansum(tr_max >= 0.7)),
        "train_structs_ge085_to_any_jnp": int(np.nansum(tr_max >= 0.85)),
        "n_train_structs": int(len(tr_smi)),
    }

    # ---- 3. ranker の学習行 ----
    za = np.load(AS / "casmi26-ranker-features/rank_train.npz")
    zb = np.load(AS / "casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz", allow_pickle=True)
    qb = pd.Series(zb["Q"]).value_counts().sort_index()
    out["rankers"] = {"e2_a_rows": int(len(za["G"])), "e2_a_groups": int(len(np.unique(za["G"]))),
                      "e2_a_group_key": "無し (G は 0..818 の連番、M は 0/1 で群内で変わる = 群 ↔ 構造は照合不可)",
                      "e2_b_rows_by_Q": {str(int(k)): int(v) for k, v in qb.items()},
                      "e2_b_rows_Q0_np": int(qb.get(0, 0)), "e2_b_rows": int(len(zb["Q"]))}

    # ---- 4. 食い違いの見込み (FPNet 単独、同じ Ahmed 窓、p066) ----
    fx = pd.read_parquet(ROOT / "experiments/evidence/p066/fp_exposure.parquet")
    a1 = fx.ab_rank == 1
    e1 = fx.eng2_all_dot_rank == 1
    f1 = fx.f100_all_dot_rank == 1
    out["disagree_proxy_fpnet_alone"] = {
        "n": int(len(fx)),
        "AB_top1": int(a1.sum()), "eng2_top1": int(e1.sum()), "f100_top1": int(f1.sum()),
        "exactly_one_of_AB_eng2_top1": int((a1 ^ e1).sum()),
        "AB_top1_only": int((a1 & ~e1).sum()), "eng2_top1_only": int((~a1 & e1).sum()),
        "note": "FPNet 単独 (pop・library・ranker なし) の正解 1 位の食い違い。engine 全体の食い違いの上限側の proxy。A+B は J-np を学習の外 (構造は要確認)",
    }

    # ---- 5. 検出力: 過去の部品の分子ごとの ΔRR の SD ----
    sds = {}
    p64 = pd.read_csv(ROOT / "experiments/evidence/p064-local/per_molecule.csv")
    for pn, g in p64.groupby("panel"):
        for arm in ("rank_fg", "rank_xf", "rank_fg+xf"):
            d = rr(g[arm]) - rr(g.rank_base)
            sds[f"p064:{pn}:{arm}"] = {"n": int(len(d)), "sd": float(np.std(d, ddof=1)), "touched_rr": int((d != 0).sum()),
                                       "mean": float(d.mean())}
    p68 = pd.read_parquet(ROOT / "experiments/evidence/p068-gate0/per_molecule.parquet")
    for pn, g in p68.groupby("panel"):
        d = g.d_rank2.to_numpy(float)
        sds[f"p068:{pn}:rank2"] = {"n": int(len(d)), "sd": float(np.std(d, ddof=1)), "touched_rr": int((d != 0).sum()),
                                   "mean": float(d.mean()), "disagree_frac": float(g.disagree.mean())}
    p33 = pd.read_parquet(ROOT / "experiments/evidence/p033-parts/ranks_mb116.parquet")
    for arm in ("A+p4",):
        d = rr(p33[arm]) - rr(p33["A"])
        sds[f"p033:mb116:{arm}"] = {"n": int(len(d)), "sd": float(np.std(d, ddof=1)), "touched_rr": int((d != 0).sum()),
                                    "mean": float(d.mean())}
    for k, v in sds.items():
        v["sd_per_touched"] = float(np.sqrt(v["sd"] ** 2 * (v["n"] - 1) / max(v["touched_rr"], 1))) if v["touched_rr"] else 0.0
        v["mde80_if_n250_same_sd"] = float(mde(v["sd"], 250))
    out["mde_from_past_parts"] = sds
    # n=250 で 1 分子が 1 位 → 2 位 (ΔRR 0.5) だけ動いたときの ΔMRR、触る分子 k と 1 分子あたりの |ΔRR| の SD s での MDE
    grid = {}
    for k in (5, 10, 20, 40):
        for s in (0.3, 0.5):
            sd = np.sqrt(k * s * s / 250)
            grid[f"k{k}_s{s}"] = float(mde(sd, 250))
    out["mde_grid_n250"] = grid
    out["one_mol_rr_step"] = {"1to2_dMRR": 0.5 / 250, "1to_out_dMRR": 1 / 250}

    per.reset_index().to_parquet(EV / "jnp_exposure.parquet", index=False)
    (EV / "scope.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "mde_from_past_parts"}, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}
                      for k, v in out["mde_from_past_parts"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
