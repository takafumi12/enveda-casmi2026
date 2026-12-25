#!/usr/bin/env python3
"""PROP-008 ③ gate: FPNet 単独 (fp_ll_mean の順位) の MRR@25 を set ごとに (強制挿入、分母 = set の全分子)。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p008_fpnet_alone.py <tag>=<features_molecule.parquet> ... [--out=json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
args = [x for x in sys.argv[1:] if not x.startswith("--out")]
out_path = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--out=")), None)
res = {}
for spec in args:
    tag, p = spec.split("=", 1)
    f = pd.read_parquet(p, columns=["qid", "is_truth", "fp_ll_mean_rk"])
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    rr = pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)
    sets = q["set"].reindex(t.index)
    present = sorted(set(sets.dropna()))
    res[tag] = {k: round(float(rr[sets == k].sum() / (q["set"] == k).sum()), 4) for k in present}
print(json.dumps(res, ensure_ascii=False))
if out_path:
    json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)
