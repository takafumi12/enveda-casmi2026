#!/usr/bin/env python3
"""PROP-020 §2.1 #5 / §7: 尺度のずれの診断。FPNet 特徴 4 列について、J の候補が「ranker の学習行の 1-99% 分位」の外に出る割合を
A' (J = 50% model の 2 対平均) と F100×2 (J = 100% model の 2 対平均) で比べる。正解の行だけの割合も出す。
出力: experiments/evidence/p020-judge/scale_diag.json
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_scale_diag.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data/processed"
FP = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]
q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
fa = pd.read_parquet(P / "p008/own/features_molecule.parquet", columns=["qid", "is_truth"] + FP)
fb = pd.read_parquet(P / "p020/f100/features_molecule.parquet", columns=["qid", "is_truth"] + FP)
s = fa["qid"].map(q["set"])
tr = fa[s == "train"]
lo, hi = tr[FP].quantile(0.01), tr[FP].quantile(0.99)
out = {"train_q01": lo.round(2).to_dict(), "train_q99": hi.round(2).to_dict(), "panels": {}}
for panel in ["J-alt", "J-np", "J-c1"]:
    m = (s == panel).to_numpy()
    r = {}
    for tag, f in (("A'", fa), ("F100", fb)):
        g = f[m]
        outside = {c: round(float(((g[c] < lo[c]) | (g[c] > hi[c])).mean()), 4) for c in FP}
        gt = g[g["is_truth"]]
        outside_t = {c: round(float(((gt[c] < lo[c]) | (gt[c] > hi[c])).mean()), 4) for c in FP}
        r[tag] = {"all_candidates": outside, "truth_rows": outside_t,
                  "gap_median_all": round(float(g["fp_ll_mean_gap"].median()), 1),
                  "gap_median_truth": round(float(gt["fp_ll_mean_gap"].median()), 1)}
    out["panels"][panel] = r
out["train_gap_median_all"] = round(float(tr["fp_ll_mean_gap"].median()), 1)
out["train_gap_median_truth"] = round(float(tr.loc[tr["is_truth"], "fp_ll_mean_gap"].median()), 1)
E = ROOT / "experiments/evidence/p020-judge"
json.dump(out, open(E / "scale_diag.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
