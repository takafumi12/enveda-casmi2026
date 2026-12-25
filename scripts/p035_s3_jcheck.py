#!/usr/bin/env python3
"""PROP-035 段 3 の確認 (PROP-043 p043-g0b の指摘の再現、提出なし): 事前固定の規則 (τ_S 無効・τ_rel 213.7、p035-s3-tau) を
J (t0 抽出、p017 の jt0 表 = A' OOF の list + R1) に当て、panel ごとに昇格の件数と MRR 差 (昇格あり − R1 の固定枠のまま) を出す。
τ の選び直しには使わない。出力: experiments/evidence/p035-s3/jcheck.json・jcheck_per_molecule.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p035_s3_tau as T  # noqa: E402

TAU_REL, LIB = 213.73095703125, 0.9
m = T.molecule_table("jt0", T.ROOT / "data/processed/p008/own/features_molecule.parquet")
m["panel"] = m["qid"].str.split(":").str[0]
m["prom"] = (m["lib_max"] < LIB) & (m["rel"] > TAU_REL)
m["rr_rule"] = np.where(m["prom"], m["rr_prom"], m["rr_base"])
m.to_parquet(T.OUT / "jcheck_per_molecule.parquet", index=False)
out = {}
for p, g in m.groupby("panel"):
    d = g["rr_rule"] - g["rr_base"]
    rng = np.random.default_rng(0)
    bs = [d.sample(len(d), replace=True, random_state=int(rng.integers(1 << 31))).mean() for _ in range(2000)]
    out[p] = {"n_mol": int(len(g)), "eligible": int((g["lib_max"] < LIB).sum()), "promoted": int(g["prom"].sum()),
              "base_mrr": float(g["rr_base"].mean()), "delta": float(d.mean()), "delta_ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
              "promoted_top_is_truth": int((g["prom"] & g["top_is_truth"]).sum()), "promoted_down": int(((g["rr_rule"] < g["rr_base"]) & g["prom"]).sum())}
json.dump({"tau_rel": TAU_REL, "panels": out}, open(T.OUT / "jcheck.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=1))
