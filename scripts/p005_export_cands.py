#!/usr/bin/env python3
"""A v2 の panel 候補表 (分子 × 候補、qid / key / pos / source) を、抽出 seed × ranker seed ごとに書き出す (eval_panels.py の入力)。

source: pool で j_group ≥ 0 の行 (§2.2 の強制挿入) = "forced" (J-c1 の自構造は "jc1_reference")、学習 fold の key = "train_folds"、それ以外 = "coconut_2026-10"。
窓内候補 0 の分子は key = NaN・pos = 0・source = "train_folds" の 1 行で明示する (欠損を黙って 0 点にしない — R9)。
出力: data/processed/p005_cands/{t0,t101,t102}/cands_s{0..4}.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SETS = {"t0": ROOT / "data/processed/p002", "t101": ROOT / "data/processed/p005_rs101",
        "t102": ROOT / "data/processed/p005_rs102"}
PANELS = ["J-np", "J-alt", "J-c1", "J-e180"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "j_group"])
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["metric_key", "fold"])
    train = set(g.loc[g["fold"].isin(list("01234")), "metric_key"])
    key = pool["key"].to_numpy()
    src = np.where(pool["j_group"].to_numpy() >= 0, "forced",
                   np.where(pool["key"].isin(train).to_numpy(), "train_folds", "coconut_2026-10"))
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    jc1 = pd.read_parquet(ROOT / "data/processed/splits/split_v2/jc1_reference.parquet", columns=["group_id"])
    gg = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["metric_key", "group_id"])
    jc1_keys = set(gg.loc[gg["group_id"].isin(jc1["group_id"]), "metric_key"])
    for t, d in SETS.items():
        f = pd.read_parquet(d / "features_molecule.parquet")
        sets = q.set_index("qid")["set"]
        f = f[f["qid"].map(sets).isin(PANELS)]
        panel_q = q.loc[q["set"].isin(PANELS if t == "t0" else ["J-alt"]), "qid"]
        f = f[f["qid"].isin(panel_q)]
        out = ROOT / "data/processed/p005_cands" / t
        out.mkdir(parents=True, exist_ok=True)
        for s in [int(x) for x in a.seeds.split(",")]:
            b = lgb.Booster(model_file=str(ROOT / f"data/processed/p002/ranker/model_s{s}.txt"))
            cols = b.feature_name()
            c = f[["qid", "pidx"]].assign(s=b.predict(f[cols], num_iteration=b.best_iteration))
            c = c.sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
            c["pos"] = c.groupby("qid").cumcount() + 1
            c["key"] = key[c["pidx"].to_numpy()]
            c["source"] = src[c["pidx"].to_numpy()]
            # J-c1 は class 1 の模擬: 自構造は参照 (jc1_reference) を持つ学習ライブラリ側の構造として pool に入る (R-2 R10)
            is_c1 = c["qid"].str.startswith("J-c1:").to_numpy() & (c["source"] == "forced").to_numpy() \
                & np.isin(c["key"].to_numpy(), list(jc1_keys))
            c.loc[is_c1, "source"] = "jc1_reference"
            empty = sorted(set(panel_q) - set(c["qid"]))
            ph = pd.DataFrame({"qid": empty, "pidx": -1, "s": np.nan, "pos": 0, "key": None, "source": "train_folds"})
            c = pd.concat([c, ph], ignore_index=True)
            c[["qid", "key", "pos", "source"]].to_parquet(out / f"cands_s{s}.parquet", index=False)
            print(t, s, f"rows {len(c):,} / 分子 {c['qid'].nunique():,} / 候補 0 の分子 {len(empty)}")


if __name__ == "__main__":
    main()
