#!/usr/bin/env python3
"""PROP-002 R-2 S1: v1 (c1 名目 50/50、実効 ~10%) と v2 (c1 実効 50/50 + 学習分子の追加抽出) の paired 差。

同じ panel 分子について、seed 0-2 の reciprocal rank の平均を v1 / v2 でとり、分子単位 paired bootstrap (B = 2000) の差の 95% CI を出す。
v1 は data/processed/p002_v1/ (CASMI_P002_DIR で同じスクリプトを回して再現)、v2 は data/processed/p002/。
出力: experiments/evidence/p002-ranker-v1repro/v1v2_paired.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PANELS = ["J-np", "J-alt", "J-c1", "J-e180"]
RNG = np.random.default_rng(20261007)


def rr_mean(d: Path, all_q) -> np.ndarray:
    out = []
    for s in (0, 1, 2):
        r = pd.read_parquet(d / "ranker" / f"ranks_s{s}.parquet")["rank_full"].reindex(all_q).fillna(0).to_numpy()
        out.append(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0.0))
    return np.mean(out, 0)


def main():
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    res = {}
    for p in PANELS:
        all_q = q.index[q["set"] == p]
        a = rr_mean(ROOT / "data/processed/p002_v1", all_q)
        b = rr_mean(ROOT / "data/processed/p002", all_q)
        d = b - a
        m = d[RNG.integers(0, len(d), (2000, len(d)))].mean(1)
        res[p] = {"n_mol": len(d), "v1_seedavg": float(a.mean()), "v2_seedavg": float(b.mean()), "diff": float(d.mean()),
                  "diff_ci": [float(np.quantile(m, .025)), float(np.quantile(m, .975))]}
    out = ROOT / "experiments/evidence/p002-ranker-v1repro"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "v1v2_paired.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
