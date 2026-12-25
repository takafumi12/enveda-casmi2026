#!/usr/bin/env python3
"""PROP-007: 提出用 ranker を train 全体で学習 (A-full)。特徴・パラメータ・seed 数は PROP-002 (A v2) と同じ。

学習 query (PROP-002 と同じ特徴の作り方。FPNet 特徴だけ下記の 2-fold OOF で作り直した data/processed/p007/features_molecule.parquet):
  - 学習分子 (fold 0-4、c1/c2 実効 50/50) と T-iso (fold の構造、c2)
  - J の panel 分子のうち、**正解が学習 fold ∪ COCONUT に自然に入っているもの** (J-np / J-alt / J-e180、c2)。
    強制挿入でしか pool に入らない正解は除く (候補集団がずれて当てやすい — PROP-002 §6.10。test では pool 外)
  - J-c1 (c1: 自構造の他装置 spectrum を参照に残す = 学習分子の c1 と同じ規則)
  - 正解が候補に無い query は除く (lambdarank に正例が要る)
c1/c2 の比率: 学習分子の規則 (実効 50/50) に合わせ、query 重みで c1 と c2 の総重みをそろえる。
FPNet 特徴は train 全体 (J を含む) を group の偶奇で 2-fold にした OOF の logits (全分子が自分の group を見ていない half。
PROP-007 §1 の変更 — 当初は PROP-002 の OOF のままで、推論の全 train 1 本と分布がずれるため作り直した)。
早期停止: 構造 group 単位で 5% の query (seed 固定) を外し、残りで学習。
出力: data/processed/p007/ranker/model_s{0,1,2}.txt / ranker_full.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p002_ranker import NON_FEAT, PARAMS  # noqa: E402

P002 = ROOT / "data/processed/p002"
OUT = ROOT / "data/processed/p007/ranker"
CEIL = ROOT / "experiments/evidence/p002-ceiling/ceiling_molecules.parquet"
ES_FRAC = 0.05
ES_SEED = 20261010


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--rounds", type=int, default=3000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    # FPNet 特徴は全 train の 2-fold OOF (PROP-007 §1、CASMI_FPNET_OOF_ALL=1 で作った p007 の特徴表)
    feat = pd.read_parquet(ROOT / "data/processed/p007/features_molecule.parquet")
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    ceil = pd.read_parquet(CEIL)
    ceil.index = ceil["panel"] + ":" + ceil["molecule_id"]
    sets = q["set"].reindex(feat["qid"]).to_numpy()
    nat = ceil["in_natural"].reindex(feat["qid"]).fillna(False).astype(bool).to_numpy()
    keep = (sets == "train") | (sets == "T-iso") | (sets == "J-c1") | (np.isin(sets, ["J-np", "J-alt", "J-e180"]) & nat)
    f = feat[keep].copy()
    f = f[f.groupby("qid")["is_truth"].transform("any")]
    qi = q.loc[f["qid"].unique()]
    mode = np.where(qi["set"] == "J-c1", "c1", np.where(qi["set"] == "train", qi["mode"], "c2"))
    qmode = pd.Series(mode, index=qi.index)
    n1, n2 = int((qmode == "c1").sum()), int((qmode == "c2").sum())
    w = qmode.map({"c1": 1.0, "c2": n1 / n2})          # c1 と c2 の総重みをそろえる
    gids = qi["group_id"].unique()
    es_g = set(np.random.default_rng(ES_SEED).choice(gids, int(len(gids) * ES_FRAC), replace=False).tolist())
    is_es = qi["group_id"].isin(es_g)
    cols = [c for c in f.columns if c not in NON_FEAT]

    def ds(d):
        d = d.sort_values(["qid", "pidx"])
        sizes = d.groupby("qid", sort=True).size()
        return lgb.Dataset(d[cols], d["is_truth"].astype(int), group=sizes.to_numpy(),
                           weight=w.reindex(d["qid"]).to_numpy(), free_raw_data=False)

    fit = f[f["qid"].isin(qi.index[~is_es])]
    es = f[f["qid"].isin(qi.index[is_es])]
    info = {"n_query": int(len(qi)), "by_set": qi["set"].value_counts().to_dict(), "n_c1": n1, "n_c2": n2,
            "c2_weight": n1 / n2, "n_es_query": int(is_es.sum()), "n_fit_rows": len(fit), "features": cols,
            "excluded_forced_only_J_queries": int(feat.loc[np.isin(sets, ["J-np", "J-alt", "J-e180"]) & ~nat, "qid"].nunique())}
    print(json.dumps({k: v for k, v in info.items() if k != "features"}, ensure_ascii=False), flush=True)
    dfit, des = ds(fit), ds(es)
    info["models"] = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        p = dict(PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        m = lgb.train(p, dfit, a.rounds, valid_sets=[des], valid_names=["es"],
                      callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
        m.save_model(OUT / f"model_s{seed}.txt")
        info["models"][seed] = {"best_iter": m.best_iteration,
                                "es_ndcg": {k: float(v) for k, v in m.best_score["es"].items()}}
        print(seed, info["models"][seed], flush=True)
    json.dump(info, open(OUT / "ranker_full.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
