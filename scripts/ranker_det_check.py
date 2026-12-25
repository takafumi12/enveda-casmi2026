#!/usr/bin/env python3
"""LightGBM 決定的設定 (deterministic=True・force_row_wise=True) の確認 (判定方式 v3、ledger infra-lgb-deterministic)。
  (1) 同 seed の 2 回の学習 (run1・run2) で score が全行完全一致か
  (2) 旧設定 (ranker_floor_v3 の seed 0-4、同じ環境) と A' (own_cands の元の model) との score / 5 本平均 MRR の比較
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/ranker_det_check.py --out experiments/evidence/infra-lgb-deterministic/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import coverage_keys  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import EXTR, P008, CandExporter  # noqa: E402
from ranker_floor_v3 import PANEL_EX, FastScorer  # noqa: E402

DET = ROOT / "data/processed/ranker_det_v1"
OLD = ROOT / "data/processed/ranker_floor_v3/A_cands"
SEEDS = [0, 1, 2, 3, 4]


def load(d: Path, e: str) -> pd.DataFrame:
    xs = [pd.read_parquet(d / e / f"scores_s{s}.parquet") for s in SEEDS]
    return xs[0][["qid", "pidx"]].assign(**{f"s{s}": x["s"].to_numpy() for s, x in zip(SEEDS, xs)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = CandExporter()
    q = ex.q.set_index("qid")
    srcs, j_keys = baseline_sources()
    cover = {p: coverage_keys(srcs, j_keys, p)[0] for p in PANEL_EX}
    res = {"identical_run1_run2": {}, "max_abs_diff_det_vs_old": {}, "mrr_bag5": {}, "mrr_single_mean": {}}
    boosters = {s: lgb.Booster(model_file=str(P008 / f"own/ranker/model_s{s}.txt")) for s in SEEDS}
    cols = boosters[0].feature_name()
    arms = {}
    for e in ["t0", "t101", "t102"]:
        r1, r2, old = load(DET / "run1/A_cands", e), load(DET / "run2/A_cands", e), load(OLD, e)
        for x in (r2, old):
            assert (x["qid"].to_numpy() == r1["qid"].to_numpy()).all() and (x["pidx"].to_numpy() == r1["pidx"].to_numpy()).all()
        sc = [f"s{s}" for s in SEEDS]
        res["identical_run1_run2"][e] = bool((r1[sc].to_numpy() == r2[sc].to_numpy()).all())
        res["max_abs_diff_det_vs_old"][e] = float(np.abs(r1[sc].to_numpy() - old[sc].to_numpy()).max())
        f = pd.read_parquet(EXTR[e] / "features_molecule.parquet")
        f = f.set_index(["qid", "pidx"]).loc[pd.MultiIndex.from_frame(r1[["qid", "pidx"]])].reset_index()
        ap_ = np.stack([boosters[s].predict(f[cols], num_iteration=boosters[s].best_iteration) for s in SEEDS])
        arms[e] = {"det": r1[sc].to_numpy().T, "old_v3": old[sc].to_numpy().T, "aprime": ap_, "base": r1[["qid", "pidx"]]}
    for p, exs in PANEL_EX.items():
        scs = {e: FastScorer(arms[e]["base"], q, p, cover[p], ex) for e in exs}
        for k in ["det", "old_v3", "aprime"]:
            res["mrr_bag5"].setdefault(k, {})[p] = float(np.mean([scs[e].rr(arms[e][k].mean(0)).mean() for e in exs]))
            res["mrr_single_mean"].setdefault(k, {})[p] = float(np.mean([scs[e].rr(arms[e][k][i]).mean() for e in exs for i in range(5)]))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(out / "det_check.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
