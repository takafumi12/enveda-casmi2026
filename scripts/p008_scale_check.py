#!/usr/bin/env python3
"""PROP-008 ③ 司令条件 (1): 推論時 (J・test) は 2 half の logits の平均、ranker の学習行は 1 half の OOF logits。
平均で FPNet 特徴の尺度が縮むことの影響を J-np (と J-alt・J-c1) で見る: 同じ ranker で「2 half 平均」「h0 のみ」「h1 のみ」の
特徴を採点した MRR@25 (強制挿入) と、fp_ll_mean_gap の分布 (学習行 vs J)。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p008_scale_check.py
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data/processed/p008"
q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
variants = {"avg_2half": P / "own/features_molecule.parquet", "h0_only": P / "own_h0gate/features_molecule.parquet",
            "h1_only": P / "own_h1gate/features_molecule.parquet"}
boosters = [lgb.Booster(model_file=str(P / f"own/ranker/model_s{s}.txt")) for s in range(5)]
cols = boosters[0].feature_name()
res = {"mrr25_forced": {}, "fp_gap_quantiles": {}}
for name, path in variants.items():
    f = pd.read_parquet(path)
    f["set"] = q["set"].reindex(f["qid"]).to_numpy()
    if name == "avg_2half":
        tr = f[f["set"] == "train"]
        res["fp_gap_quantiles"]["train_rows_oof_1half"] = np.round(np.quantile(tr["fp_ll_mean_gap"], [0.1, 0.5, 0.9]), 1).tolist()
    for panel in ["J-np", "J-alt", "J-c1"]:
        g = f[f["set"] == panel]
        res["fp_gap_quantiles"][f"{panel}_{name}"] = np.round(np.quantile(g["fp_ll_mean_gap"], [0.1, 0.5, 0.9]), 1).tolist()
        mrr = []
        for b in boosters:
            s = b.predict(g[cols], num_iteration=b.best_iteration)
            d = g[["qid", "pidx", "is_truth"]].assign(s=s).sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
            d["pos"] = d.groupby("qid").cumcount() + 1
            r = d[d["is_truth"]].groupby("qid")["pos"].min()
            n = int((q["set"] == panel).sum())
            mrr.append(float(np.where(r <= 25, 1.0 / r, 0.0).sum() / n))
        res["mrr25_forced"][f"{panel}_{name}"] = [round(x, 4) for x in mrr] + [round(float(np.mean(mrr)), 4)]
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(ROOT / "experiments/evidence/p008-own/scale_check.json", "w"), ensure_ascii=False, indent=1)
