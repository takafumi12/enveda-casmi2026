#!/usr/bin/env python3
"""PROP-020 F100+R1: F100×2 の J の順位表を seed ごと (score 列つき、p016/base_j と同じ形) と 5 本平均 (p016/judge/base と同じ形) で書く。

ranker = A' の決定的設定 5 本 (data/processed/ranker_det_v1/run1/models/A_s{0-4}.txt)、特徴 = data/processed/p020/f100*/features_molecule.parquet。
出力: data/processed/p020/base_f100/<抽出>/cands_s{0-4}.parquet (qid / key / pos / source / s)・
      data/processed/p020/base_f100_bag/<抽出>/cands_s0.parquet (5 本平均、p020_score.py の cands_bag と一致を assert)
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p020_base_seeds.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p011_common import CandExporter  # noqa: E402

P = ROOT / "data/processed"
SETS = {"t0": ("p020/f100", ["J-np", "J-alt", "J-c1"]), "t101": ("p020/f100_rs101", ["J-alt"]),
        "t102": ("p020/f100_rs102", ["J-alt"])}
models = [lgb.Booster(model_file=str(P / f"ranker_det_v1/run1/models/A_s{s}.txt")) for s in range(5)]
cols = models[0].feature_name()
q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
ex = CandExporter()
for t, (d, panels) in SETS.items():
    f = pd.read_parquet(P / d / "features_molecule.parquet")
    f = f[f["qid"].map(q["set"]).isin(panels).to_numpy()].reset_index(drop=True)
    scores = [m.predict(f[cols], num_iteration=m.best_iteration) for m in models]
    out = P / "p020/base_f100" / t
    out.mkdir(parents=True, exist_ok=True)
    for s, sc in enumerate(scores):
        c = ex.export(f, sc, panels)
        sk = pd.DataFrame({"qid": f["qid"], "key": ex.key[f["pidx"].to_numpy()], "s": sc})
        c = c.merge(sk, on=["qid", "key"], how="left")
        assert c.loc[c["pos"] > 0, "s"].notna().all()
        c.to_parquet(out / f"cands_s{s}.parquet", index=False)
    bag = ex.export(f, np.mean(scores, axis=0), panels)
    ob = P / "p020/base_f100_bag" / t
    ob.mkdir(parents=True, exist_ok=True)
    bag.to_parquet(ob / "cands_s0.parquet", index=False)
    ref = pd.read_parquet(P / "p020/cands/F100" / t / "cands_bag.parquet")
    ref = ref[ref["qid"].map(q["set"]).isin(panels).to_numpy()]
    a = bag.sort_values(["qid", "pos"]).reset_index(drop=True)
    b = ref.sort_values(["qid", "pos"]).reset_index(drop=True)
    same = (a[["qid", "pos", "source"]].equals(b[["qid", "pos", "source"]])
            and (a["key"].fillna("<none>").to_numpy() == b["key"].fillna("<none>").to_numpy()).all())
    assert same, f"{t}: 5 本平均が p020_score.py の cands_bag と一致しない"
    print(t, f"分子 {bag['qid'].nunique():,} / cands_bag と一致", flush=True)
