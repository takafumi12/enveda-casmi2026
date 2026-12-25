#!/usr/bin/env python3
"""PROP-010: 別の query 表 (T-alt など) の pool_v1 窓の候補表。scripts/p002_candidates.py の窓の部分と同じ規則で、
pool_v1 は読むだけ (p002_candidates は pool を作り直して上書きするので使わない)。

  CASMI_P002_DIR=data/processed/p010/talt .venv/bin/python scripts/p010_cands.py
出力: $CASMI_P002_DIR/cand.parquet  qid / pidx / is_truth / dppm
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.pool import MassIndex, neutral_mass, truth_keyset  # noqa: E402

POOL_DIR = ROOT / "data/processed/candidate_db/pool_v1"
P002 = Path(os.environ["CASMI_P002_DIR"])


def main():
    assert P002.resolve() != (ROOT / "data/processed/p002").resolve(), "p002 の cand.parquet は上書きしない"
    pool = pd.read_parquet(POOL_DIR / "pool.parquet", columns=["pidx", "key", "mass", "j_group"])
    q = pd.read_parquet(P002 / "queries.parquet")
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    qs = qs.merge(meta, on="row", how="left")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    assert qs["m"].notna().all()
    idx = MassIndex(pool)
    key_arr, jg = pool["key"].to_numpy(), pool["j_group"].to_numpy()
    qg = q.set_index("qid")
    out = []
    for qid, s in qs.groupby("qid", sort=True):
        m = s["m"].to_numpy()
        w = idx.window(m)
        own = qg.at[qid, "group_id"]
        allow = (jg[w] < 0) | ((jg[w] == own) & qg.at[qid, "set"].startswith("J-"))
        w = w[allow]
        tk = truth_keyset(qg.at[qid, "truth_smiles"])
        dppm = (np.abs(idx.mass[w][:, None] - m[None, :]) / m[None, :] * 1e6).min(1)
        out.append(pd.DataFrame({"qid": qid, "pidx": w, "is_truth": np.isin(key_arr[w], list(tk)),
                                 "dppm": dppm.astype(np.float32)}))
    cand = pd.concat(out, ignore_index=True)
    empty = sorted(set(q["qid"]) - set(cand["qid"]))
    n_empty = len(empty)
    assert n_empty < 0.05 * len(q), f"窓内候補 0 の分子が {n_empty} (窓の検索を疑う)"
    # 除かずに記録する (採点では候補 0 = 0 点。分母には残す)
    qs[qs["qid"].isin(empty)][["qid", "row", "precursor_mz", "adduct", "m"]].to_csv(P002 / "cand_empty.csv", index=False)
    cand.to_parquet(P002 / "cand.parquet", index=False)
    st = cand.groupby("qid").agg(n=("pidx", "size"), t=("is_truth", "any"))
    print(f"窓内候補 0 の分子 {n_empty} (採点では 0 点、R9 と同じ扱い)")
    print(f"分子 {len(st):,} / 候補 中央 {st['n'].median():.0f} / 窓内に正解 {st['t'].mean():.3f}")


if __name__ == "__main__":
    main()
