#!/usr/bin/env python3
"""PROP-020: A' と F100×2 の特徴表を、同じ ranker (A' の決定的設定 5 本、score 平均 = 判定方式 v3) で採点し候補表にする。

assert (R-1 R7): FPNet 以外の 23 列が全候補で A' と一致、学習行・T-iso (J 以外) の FPNet 4 列が A' と byte 一致。
出力: data/processed/p020/cands/{A,F100}/{t0,t101,t102}/cands_bag.parquet (eval_panels の --arm <抽出>:0:<path>)、
      experiments/evidence/p020-judge/isolation.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p020_score.py
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p011_common import CandExporter  # noqa: E402

P = ROOT / "data/processed"
FP = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]
SETS = {"t0": ("p008/own", "p020/f100", ["J-np", "J-alt", "J-c1", "J-e180"]),
        "t101": ("p008/own_rs101", "p020/f100_rs101", ["J-alt"]),
        "t102": ("p008/own_rs102", "p020/f100_rs102", ["J-alt"])}
models = [lgb.Booster(model_file=str(P / f"ranker_det_v1/run1/models/A_s{s}.txt")) for s in range(5)]
cols = models[0].feature_name()
q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
ex = CandExporter()
iso = {}
for t, (a_dir, b_dir, panels) in SETS.items():
    fa = pd.read_parquet(P / a_dir / "features_molecule.parquet")
    fb = pd.read_parquet(P / b_dir / "features_molecule.parquet")
    assert len(fa) == len(fb) and (fa[["qid", "pidx"]].to_numpy() == fb[["qid", "pidx"]].to_numpy()).all()
    other = [c for c in fa.columns if c not in set(FP) | {"qid", "unit", "pidx", "is_truth"}]
    nd_other = int(sum((~np.isclose(fa[c].fillna(-9e9), fb[c].fillna(-9e9), rtol=0, atol=0)).sum() for c in other))
    is_j = fa["qid"].map(q["set"]).str.startswith("J-").to_numpy()
    nd_fp_nonj = int(sum((fa.loc[~is_j, c].to_numpy() != fb.loc[~is_j, c].to_numpy()).sum() for c in FP))
    nd_fp_j = int((fa.loc[is_j, "fp_ll_mean"].to_numpy() != fb.loc[is_j, "fp_ll_mean"].to_numpy()).sum())
    iso[t] = {"rows": int(len(fa)), "other_cols_diff_rows": nd_other, "fp_cols_diff_nonJ": nd_fp_nonj,
              "fp_ll_mean_diff_J_rows": nd_fp_j, "J_rows": int(is_j.sum())}
    assert nd_other == 0, f"{t}: FPNet 以外の列が A' と違う ({nd_other})"
    assert nd_fp_nonj == 0, f"{t}: J 以外の行の FPNet 列が A' と違う ({nd_fp_nonj}) — in-sample リーク"
    assert nd_fp_j > 0.5 * is_j.sum(), f"{t}: J の FPNet 列がほとんど変わっていない (配線切れ?)"
    for arm, f in (("A", fa), ("F100", fb)):
        fj = f[is_j].reset_index(drop=True)
        s = np.mean([m.predict(fj[cols], num_iteration=m.best_iteration) for m in models], axis=0)
        c = ex.export(fj, s, panels)
        out = P / "p020/cands" / arm / t
        out.mkdir(parents=True, exist_ok=True)
        c.to_parquet(out / "cands_bag.parquet", index=False)
        print(t, arm, f"rows {len(c):,} / 分子 {c['qid'].nunique():,}", flush=True)
E = ROOT / "experiments/evidence/p020-judge"
E.mkdir(parents=True, exist_ok=True)
json.dump(iso, open(E / "isolation.json", "w"), indent=1)
print(json.dumps(iso))
