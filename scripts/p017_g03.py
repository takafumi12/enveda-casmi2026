#!/usr/bin/env python3
"""PROP-017 G0-3 (B1): 混合の形 (K0, n_max) ごとの J-np・J-c1 の損の最悪ケースの上界 (arm を使わない)。

基準線 (A' 決定的 run1 の 5 本平均、自然被覆) の正解の順位 r だけから: r ≤ K0 は不変、r > K0 は n_max だけ下がる (PubChem の
n_max 本が K0+1 位から続けて入る最悪ケース)。R0 (固定枠 4, 6, …, 12) の算術の損も同じ順位から出し、R0 比の上界 = 最悪ケース − R0。
R_simple (PubChem の 1 位を 1 位に置く規則) の最悪ケースは「全分子で発火」= K0 = 0・1 本ぶん下がる + R0 の残りの枠。
除外: R0 比の上界 < −0.0128 の形 (§2.4 規則 1)。J の arm の結果 (PubChem の位置) は使わない。
出力: experiments/evidence/p017-g0/g03_bound.json
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p017_g03.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p016_gate0 import rr, shift, slots  # noqa: E402

D = ROOT / "data/processed/p017/data"
OUT = ROOT / "experiments/evidence/p017-g0"
NONINF = -0.0128


def main():
    q = pd.read_parquet(D / "jt0_q.parquet")
    a = pd.read_parquet(D / "jt0_a.parquet")
    r = a[a["is_truth"]].groupby("qid")["pos"].min()
    res = {}
    for pnl in ("J-np", "J-c1"):
        ids = q.index[q["set"] == pnl]
        rb = r.reindex(ids).fillna(0).astype(int).to_numpy()
        base = rr(rb)
        r0 = rr(shift(rb, slots(3, 2, 5)))
        row = {"n_mol": int(len(ids)), "r0_vs_aprime": round(float((r0 - base).mean()), 4), "shapes": {}}
        for K0 in (1, 3):
            for nm in (5, 10):
                wc = rr(np.where((rb > K0), rb + nm, rb) * (rb > 0))
                d_a = float((wc - base).mean())
                d_r0 = float((wc - r0).mean())
                row["shapes"][f"K0={K0},n_max={nm}"] = {"worst_vs_aprime": round(d_a, 4), "worst_vs_r0": round(d_r0, 4),
                                                       "excluded": bool(d_r0 < NONINF)}
        rs = rr(np.where(rb > 0, shift(rb, [1] + [x + 1 for x in slots(3, 2, 4)]), 0))
        row["shapes"]["R_simple (全分子で発火)"] = {"worst_vs_aprime": round(float((rs - base).mean()), 4),
                                                   "worst_vs_r0": round(float((rs - r0).mean()), 4),
                                                   "excluded": bool((rs - r0).mean() < NONINF)}
        res[pnl] = row
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "g03_bound.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
