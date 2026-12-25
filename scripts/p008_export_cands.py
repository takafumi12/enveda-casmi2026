#!/usr/bin/env python3
"""PROP-008 ④: arm の panel 候補表 (eval_panels.py の --arm 入力) を抽出 seed × ranker seed ごとに書き出す。

規則は scripts/p005_export_cands.py (A のベースライン `data/processed/p005_cands/`) と同じ: source = forced / train_folds /
coconut_2026-10 / jc1_reference、窓内候補 0 の分子は key = NaN・pos = 0 の 1 行で明示する。違いは特徴表と ranker の置き場所だけ。

  .venv/bin/python scripts/p008_export_cands.py --feat t0:data/processed/p008/own --feat t101:data/processed/p008/own_rs101 \\
      --feat t102:data/processed/p008/own_rs102 --ranker-dir data/processed/p008/own/ranker --out data/processed/p008/own_cands
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PANELS = ["J-np", "J-alt", "J-c1", "J-e180"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", action="append", required=True, help="抽出名:特徴表の dir (features_molecule.parquet)")
    ap.add_argument("--ranker-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "j_group"])
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["metric_key", "fold", "group_id"])
    train = set(g.loc[g["fold"].isin(list("01234")), "metric_key"])
    key = pool["key"].to_numpy()
    src = np.where(pool["j_group"].to_numpy() >= 0, "forced",
                   np.where(pool["key"].isin(train).to_numpy(), "train_folds", "coconut_2026-10"))
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    jc1 = pd.read_parquet(ROOT / "data/processed/splits/split_v2/jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    sets = q.set_index("qid")["set"]
    for spec in a.feat:
        t, d = spec.split(":", 1)
        f = pd.read_parquet(Path(d) / "features_molecule.parquet")
        f = f[f["qid"].map(sets).isin(PANELS)]
        panel_q = q.loc[q["set"].isin(PANELS if t == "t0" else ["J-alt"]), "qid"]
        f = f[f["qid"].isin(panel_q)]
        out = Path(a.out) / t
        out.mkdir(parents=True, exist_ok=True)
        for s in [int(x) for x in a.seeds.split(",")]:
            b = lgb.Booster(model_file=str(Path(a.ranker_dir) / f"model_s{s}.txt"))
            cols = b.feature_name()
            c = f[["qid", "pidx"]].assign(s=b.predict(f[cols], num_iteration=b.best_iteration))
            c = c.sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
            c["pos"] = c.groupby("qid").cumcount() + 1
            c["key"] = key[c["pidx"].to_numpy()]
            c["source"] = src[c["pidx"].to_numpy()]
            is_c1 = c["qid"].str.startswith("J-c1:").to_numpy() & (c["source"] == "forced").to_numpy() \
                & np.isin(c["key"].to_numpy(), list(jc1_keys))
            c.loc[is_c1, "source"] = "jc1_reference"
            empty = sorted(set(panel_q) - set(c["qid"]))
            ph = pd.DataFrame({"qid": empty, "pidx": -1, "s": np.nan, "pos": 0, "key": None, "source": "train_folds"})
            c = pd.concat([c, ph], ignore_index=True)
            c[["qid", "key", "pos", "source"]].to_parquet(out / f"cands_s{s}.parquet", index=False)
            print(t, s, f"rows {len(c):,} / 分子 {c['qid'].nunique():,} / 候補 0 の分子 {len(empty)}", flush=True)


if __name__ == "__main__":
    main()
