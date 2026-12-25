#!/usr/bin/env python3
"""PROP-010 G0-5 (続き): M1 で PubChem 候補 (上位 K) に足す MetFrag と 27 特徴の 1 分子あたりの秒。

M1 の作業 dir (p010_m1_dir.py prepare 済み) で、分子ごとに
  t_mf_frag  : PubChem 候補の断片質量 (casmi.channels.metfrag.fragment_masses)
  t_mf_score : PubChem 候補の説明強度 (p002_metfrag._score と同じ)
  t_feat_m1  : 自然被覆 + PubChem の全候補の 27 特徴 (casmi.channels.features.unit_features)
  t_feat_nat : 自然被覆の候補だけの 27 特徴 (A' と同じ分。差が M1 の増分)
を 1 worker ずつ測る (並行 worker 数は --workers)。出力: <out> (分子ごとの parquet) と要約の print
  CASMI_P002_DIR=data/processed/p010/m1tmp/talt CASMI_POOL_DIR=data/processed/p010/pool_talttmp \\
    .venv/bin/python scripts/p010_feat_time.py --out experiments/evidence/p010-g0/feat_time_talt.parquet
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import p002_features as pf  # noqa: E402

from casmi.channels.features import unit_features  # noqa: E402
from casmi.channels.metfrag import explained, fragment_masses, ion_masses  # noqa: E402
from casmi.spectra import Store  # noqa: E402


def work(qid):
    G = pf.G
    c = G["cand"][qid]
    pc = G["pcset"].get(qid, set())
    is_pc = c["pidx"].isin(pc).to_numpy()
    rows = G["rows_of"][qid]
    st, pos = G["store"], G["pos"]
    t0 = time.perf_counter()
    frags = [fragment_masses(s).astype(np.float64) for s in G["psmi"][c.loc[is_pc, "pidx"].to_numpy()]]
    t1 = time.perf_counter()
    specs = [(st.get(r), st.precursor_mz[r], pos[r]) for r in rows]
    for f in frags:
        for (mz, it), pm, ps in specs:
            explained(mz.astype(np.float64), it.astype(np.float64), pm, ion_masses(f, ps))
    t2 = time.perf_counter()
    L = pf._logits(qid, rows)
    lib_q, ana_q = G["lib"].get(qid), G["ana"].get(qid)
    unit_features(c, rows, lib_q, ana_q, L, G["fp"], G.get("fp_model"))
    t3 = time.perf_counter()
    cn = c[~is_pc]
    if len(cn):
        unit_features(cn, rows, lib_q, ana_q, L, G["fp"], G.get("fp_model"))
    t4 = time.perf_counter()
    return {"qid": qid, "n_pc": int(is_pc.sum()), "n_nat": int((~is_pc).sum()), "n_spec": len(rows),
            "t_mf_frag": t1 - t0, "t_mf_score": t2 - t1, "t_feat_m1": t3 - t2, "t_feat_nat": t4 - t3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pf.setup("molecule")
    pool = pd.read_parquet(pf.POOL_DIR / "pool.parquet", columns=["pidx", "smiles"])
    pf.G["psmi"] = pool["smiles"].to_numpy()
    pc = pd.read_parquet(pf.P002 / "pc_rows.parquet")
    pf.G["pcset"] = pc.groupby("qid")["pidx"].apply(set).to_dict()
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["ionization_mode"])
    pf.G["store"], pf.G["pos"] = Store(), (meta["ionization_mode"] == "positive").to_numpy()
    for k in ("mf_mean", "mf_max", "mf_npeak_max"):   # MetFrag の値は時間の計測に要らない (列だけ用意)
        for qid in pf.G["cand"]:
            if k not in pf.G["cand"][qid]:
                pf.G["cand"][qid][k] = 0.0
    qids = sorted(pf.G["cand"])
    t = time.time()
    with get_context("fork").Pool(a.workers) as p:
        res = list(p.imap_unordered(work, qids, chunksize=4))
    df = pd.DataFrame(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    inc = df["t_mf_frag"] + df["t_mf_score"] + (df["t_feat_m1"] - df["t_feat_nat"])
    print(f"分子 {len(df):,} ({time.time() - t:.0f}s、{a.workers} worker 並行)")
    print(df[["t_mf_frag", "t_mf_score", "t_feat_m1", "t_feat_nat"]].describe(percentiles=[.5, .9, .99]).T
          [["50%", "90%", "99%", "max"]].round(3).to_string())
    print(f"M1 の増分 (MetFrag + 特徴の差) p50 {inc.median():.2f} p90 {inc.quantile(.9):.2f} p99 {inc.quantile(.99):.2f}")


if __name__ == "__main__":
    main()
