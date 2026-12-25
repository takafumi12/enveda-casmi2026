#!/usr/bin/env python3
"""PROP-039 G1b (ledger p039-g1b-prereg): X_diff・X_conf を fold 4 で B・X と並べ、事前固定の規則で LB の 1 本を選ぶ。

arm の表は --arm 名=特徴 dir (t0、p011_rank.py --feat-root の形)。学習・採点は p039_g1.py と同じ (train_arm・mrr_by_q)。
規則: fold 4 の MRR で arm − B が最大の非 perm arm (X・X_diff・X_conf)。最大 ≤ 0 なら X。
出力: experiments/evidence/p039-g1/g1b.json・per_molecule_fold4_g1b.parquet
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p039_g1b.py --arm B=data/processed/p039/feat/B ...
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = os.environ.get("CASMI_MAX_WORKERS", "16")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p039_g1 as g1  # noqa: E402
from p011_common import NON_FEAT  # noqa: E402

g1.DCOLS = ["dfp_ll_mean", "dfp_ll_max", "dfp_ll_mean_rk", "dfp_ll_mean_gap", "rank_diff", "score_diff", "top5_rescue",
            "d_margin", "d_spread", "fd_spearman", "d_bitdis", "q_npeaks", "q_prec"]  # gain の割合に数える列


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    seeds = [int(s) for s in a.seeds.split(",")]
    res, mol = {}, {}
    for spec in a.arm:
        name, d = spec.split("=", 1)
        f = pd.read_parquet(Path(d) / "features_molecule.parquet")
        f["set"] = q["set"].reindex(f["qid"]).to_numpy()
        f = f[f["set"] == "train"]
        f["fold"] = q["fold"].reindex(f["qid"]).to_numpy()
        f = f[f.groupby("qid")["is_truth"].transform("any")].sort_values(["qid", "pidx"]).reset_index(drop=True)
        cols = [c for c in f.columns if c not in NON_FEAT]
        assert len(cols) in (27, 31, 34, 40), (name, len(cols))
        rr, gains = g1.train_arm(f, cols, seeds)
        mol[name] = rr
        res[name] = {"n_feat": len(cols), "mrr_fold4": round(float(rr.mean()), 4), "n": int(len(rr)), "seeds": gains}
        print(name, res[name], flush=True)
    rng = np.random.default_rng(0)
    diffs = {}
    for name in mol:
        if name == "B":
            continue
        dd = (mol[name] - mol["B"]).to_numpy()
        bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        diffs[name] = dd.mean()
        res[f"{name}-B"] = {"d": round(float(dd.mean()), 4), "ci": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]}
        if not name.endswith("_perm") and f"{name}_perm" in mol:
            dp = (mol[name] - mol[f"{name}_perm"]).to_numpy()
            res[f"{name}-{name}_perm"] = round(float(dp.mean()), 4)
    cand = {k: v for k, v in diffs.items() if k in ("X", "X_diff", "X_conf")}
    best = max(cand, key=cand.get)
    res["selected"] = best if cand[best] > 0 else "X"
    res["rule"] = "fold 4 の arm − B が最大の非 perm arm、最大 ≤ 0 なら X (p039-g1b-prereg)"
    out = ROOT / "experiments/evidence/p039-g1"
    (out / "g1b.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    pd.DataFrame(mol).to_parquet(out / "per_molecule_fold4_g1b.parquet")
    print(json.dumps({k: v for k, v in res.items() if "-" in k or k == "selected"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
