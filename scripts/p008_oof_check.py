#!/usr/bin/env python3
"""PROP-008 ③ OOF の検査: 学習分子 (set=train) と panel で、half 0 / half 1 の model それぞれの FPNet 単独 MRR@25 を
group の偶奇別に出す。OOF が効いていれば「自分の half の model (in-sample)」>「逆の half (OOF)」になるはず。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p008_oof_check.py data/processed/p008/own [--n 3000]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = Path(sys.argv[1])
N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 3000
q = pd.read_parquet(D / "queries.parquet").set_index("qid")
qs = pd.read_parquet(D / "query_spectra.parquet").reset_index(drop=True)
cand = pd.read_parquet(D / "cand.parquet", columns=["qid", "pidx", "is_truth"])
fp = np.load(ROOT / "data/processed/p008/p1/pool_v1_fp6930.npy", mmap_mode="r")
L = [np.load(D / f"logits_h{h}.npy", mmap_mode="r") for h in (0, 1)]
pos = qs.groupby("qid").indices
rng = np.random.default_rng(0)
out = {}
for st in ["train", "T-iso", "J-np", "J-alt", "J-e180"]:
    ids = q.index[q["set"] == st]
    ids = rng.choice(ids, size=min(N, len(ids)), replace=False)
    cg = cand[cand["qid"].isin(ids)].groupby("qid")
    rr = {(par, h): [] for par in (0, 1) for h in (0, 1)}
    for qid, c in cg:
        if not c["is_truth"].any():
            continue
        bits = np.unpackbits(np.asarray(fp[c["pidx"].to_numpy()]), axis=1)[:, :6930].astype(np.float32)
        par = int(q.at[qid, "group_id"] % 2)
        for h in (0, 1):
            z = L[h][pos[qid]].astype(np.float32).mean(0)
            s = bits @ z
            t = s[c["is_truth"].to_numpy()].max()
            r = 1 + int((s > t).sum())
            rr[(par, h)].append(1.0 / r if r <= 25 else 0.0)
    out[st] = {f"group{par}_model_h{h}": (round(float(np.mean(v)), 4) if v else None, len(v)) for (par, h), v in rr.items()}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(ROOT / "experiments/evidence/p008-own/oof_check.json", "w"), ensure_ascii=False, indent=1)
