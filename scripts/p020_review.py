#!/usr/bin/env python3
"""PROP-020 R-2 (考察レビュー) の追加集計。
  R2: R1 (PubChem 専用 ranker) の入力の尺度のずれ — PubChem 候補の特徴が R1 の学習行 (学習 fold 0-3) の 1-99% 分位の外に出る割合を、
      J の表の A' 版 (p017/data/jt0_pc) と F100 版 (p020/r1data/jt0_pc) で比べる
  R3: 類縁の強弱の層を「A' で正解が 1 位でない被覆分子」に絞った paired 差、FPNet 単独 (強制挿入) の伸びの層別
  R6: test_like のセル (tims_ref × NP_Score 3 分位) ごとの J-alt の差と分子 bootstrap の CI
出力: experiments/evidence/p020-judge/review_r2.json
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_review.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from p017_feat import pc_features  # noqa: E402
from test_like_weight import layers  # noqa: E402

from casmi.evalv2 import boot_ci  # noqa: E402

P = ROOT / "data/processed"
E = ROOT / "experiments/evidence/p020-judge"
rng = np.random.default_rng(0)
out = {}

# R2
feats = json.load(open(ROOT / "experiments/evidence/p017-g0/features.json"))["frozen"]["pc"]
q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
tr = pc_features(pd.read_parquet(P / "p017/data/train_pc.parquet"))
tr = tr[tr["r2"] <= 50]
lo, hi = tr[feats].quantile(0.01), tr[feats].quantile(0.99)
r2 = {}
for tag, path in (("A'", P / "p017/data/jt0_pc.parquet"), ("F100", P / "p020/r1data/jt0_pc.parquet")):
    j = pc_features(pd.read_parquet(path))
    j = j[(j["r2"] <= 50) & (j["qid"].map(q["set"]) == "J-alt").to_numpy()]
    r2[tag] = {c: round(float(((j[c] < lo[c]) | (j[c] > hi[c])).mean()), 4) for c in feats}
    jt = j[j["is_truth"]]
    r2[tag + "_truth"] = {c: round(float(((jt[c] < lo[c]) | (jt[c] > hi[c])).mean()), 4) for c in feats}
out["R2_r1_input_outside_train_1_99"] = r2

# R3
st = json.load(open(ROOT / "experiments/strata/p020-judge.json"))
m = pd.DataFrame(st["panels"]["J-alt"]["mol"]).set_index("qid")
m["rr_a"] = m["rr"] - m["d"]
L = pd.read_parquet(ROOT / "experiments/evidence/p020-design/layers_jalt.parquet").set_index("qid")
m = m.join(L[["covered", "ana_layer"]], how="inner")
sub = m[m["covered"] & (m["rr_a"] < 1.0)]
r3 = {"n_covered_not_top1": int(len(sub))}
for lay in ("高", "低"):
    d = sub.loc[sub["ana_layer"] == lay, "d"].to_numpy()
    r3[f"ana_{lay}"] = [round(float(d.mean()), 4)] + [round(x, 4) for x in boot_ci(d, rng)] + [int(len(d))]
hi_d = sub.loc[sub["ana_layer"] == "高", "d"].to_numpy()
lo_d = sub.loc[sub["ana_layer"] == "低", "d"].to_numpy()
bs = [hi_d[rng.integers(0, len(hi_d), len(hi_d))].mean() - lo_d[rng.integers(0, len(lo_d), len(lo_d))].mean() for _ in range(2000)]
r3["hi_minus_lo"] = [round(float(hi_d.mean() - lo_d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]
# FPNet 単独 (強制挿入) の伸びの層別
rr = {}
for tag, path in (("A", P / "p008/own/features_molecule.parquet"), ("F100", P / "p020/f100/features_molecule.parquet")):
    f = pd.read_parquet(path, columns=["qid", "is_truth", "fp_ll_mean_rk"])
    t = f[f["is_truth"] & f["qid"].str.startswith("J-alt:")].groupby("qid")["fp_ll_mean_rk"].min()
    rr[tag] = pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)
da = (rr["F100"] - rr["A"]).reindex(L.index)
for lay in ("高", "低"):
    d = da[(L["ana_layer"] == lay) & da.notna()].to_numpy()
    r3[f"fpnet_alone_gain_ana_{lay}"] = [round(float(d.mean()), 4)] + [round(x, 4) for x in boot_ci(d, rng)] + [int(len(d))]
out["R3_ceiling_check"] = r3

# R6
lay = layers()
md = m["d"]
cells = {}
la = lay.reindex(md.index)
for (tr_, npc), g in la.groupby(["tims_ref", "np_cat"]):
    d = md.reindex(g.index).dropna().to_numpy()
    cells[f"{tr_}|{npc}"] = [round(float(d.mean()), 4)] + [round(x, 4) for x in boot_ci(d, rng)] + [int(len(d))]
out["R6_test_like_cells_jalt"] = cells
json.dump(out, open(E / "review_r2.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
