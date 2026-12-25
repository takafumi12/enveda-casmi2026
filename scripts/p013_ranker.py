#!/usr/bin/env python3
"""PROP-013: A' と同じ特徴・PARAMS (決定的設定) で、学習 fold と早期停止 fold を指定して ranker を学習する。

  A'₃ (§2.1): --fit-folds 0,1,2 --es-fold 3 (fold 4 は gate 0 と w の選択の評価専用)
  W (§2.3、記録): --tims-weight w — timsTOF の query (qid が train:t…) の行の重みを w に (同一 query 内は同じ値)。
                   valid set (早期停止) には重みを渡さない (事前登録)
  X (§2.3): --indicator — 指示子 is_tims と、それと非 library チャネルの主スコアの積 3 列を足す
学習行 = set "train" の query (正例の無い query は落とす — p002_ranker と同じ)。
  CASMI_MAX_WORKERS=16 .venv/bin/python scripts/p013_ranker.py --feat-dir data/processed/p008/own --out data/processed/p013/ranker_a3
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
sys.path.insert(0, str(ROOT / "scripts"))

from p002_ranker import NON_FEAT, PARAMS  # noqa: E402

IND_BASE = ["fp_ll_mean", "ana_p3_max", "mf_mean"]   # 非 library チャネルの主スコア (casmi.channels.features.MAIN から library を除く)


def add_indicator(f: pd.DataFrame, is_tims: np.ndarray) -> pd.DataFrame:
    """X の 4 列: is_tims と、is_tims × 非 library チャネルの主スコア。is_tims は 0/1 の配列 (行ごと)。"""
    f = f.copy()
    t = np.asarray(is_tims, float)
    assert t.shape[0] == len(f) and set(np.unique(t)) <= {0.0, 1.0}
    f["is_tims"] = t
    for c in IND_BASE:
        f[f"tims_x_{c}"] = t * f[c].fillna(0).to_numpy()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--fit-folds", default="0,1,2")
    ap.add_argument("--es-fold", default="3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tims-weight", type=float, default=1.0)
    ap.add_argument("--indicator", action="store_true")
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = Path(a.feat_dir)
    feat = pd.read_parquet(d / "features_molecule.parquet")
    q = pd.read_parquet(d / "queries.parquet").set_index("qid")
    feat["set"] = q["set"].reindex(feat["qid"]).to_numpy()
    feat["fold"] = q["fold"].reindex(feat["qid"]).astype(str).to_numpy()
    tr = feat[feat["set"] == "train"].copy()
    tr = tr[tr.groupby("qid")["is_truth"].transform("any")]
    tims = tr["qid"].str.startswith("train:t").to_numpy()
    if a.indicator:
        tr = add_indicator(tr, tims)
    cols = [c for c in tr.columns if c not in NON_FEAT | {"set", "fold"}]
    assert len(cols) == 27 + (4 if a.indicator else 0), len(cols)
    fit = tr[tr["fold"].isin(a.fit_folds.split(","))]
    es = tr[tr["fold"] == a.es_fold]
    assert len(fit) and len(es) and not set(fit["fold"]) & set(es["fold"])
    info = {"fit_folds": a.fit_folds, "es_fold": a.es_fold, "tims_weight": a.tims_weight, "indicator": a.indicator,
            "n_fit_q": int(fit["qid"].nunique()), "n_es_q": int(es["qid"].nunique()),
            "n_fit_tims_q": int(fit.loc[fit["qid"].str.startswith("train:t"), "qid"].nunique()), "cols": cols}
    print(json.dumps({k: v for k, v in info.items() if k != "cols"}, ensure_ascii=False), flush=True)

    def ds(x, weighted):
        x = x.sort_values(["qid", "pidx"])
        w = None
        if weighted and a.tims_weight != 1.0:
            w = np.where(x["qid"].str.startswith("train:t"), a.tims_weight, 1.0)
        return lgb.Dataset(x[cols], x["is_truth"].astype(int), group=x.groupby("qid", sort=True).size().to_numpy(),
                           weight=w, free_raw_data=False)

    dfit, des = ds(fit, True), ds(es, False)          # valid には重みを渡さない
    res = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        p = dict(PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        m = lgb.train(p, dfit, a.rounds, valid_sets=[des], valid_names=[f"fold{a.es_fold}"],
                      callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
        m.save_model(out / f"model_s{seed}.txt")
        res[seed] = {"best_iter": m.best_iteration}
        print(seed, m.best_iteration, flush=True)
    json.dump({"info": info, "seeds": res}, open(out / "ranker.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
