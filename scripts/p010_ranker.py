#!/usr/bin/env python3
"""PROP-010: M1 の ranker (A' と同じ LightGBM lambdarank・同じ PARAMS、fold 0-3 で学習・fold 4 で早期停止)。

学習行 = set "train" の query (M1 の候補 = fold 内自然被覆 + PubChem 上位 K、c1 / c2 は A' のまま)。正例の無い query は落とす
(p002_ranker と同じ)。§2.2 論点 2 の選択肢:
  --pconly natural : そのまま
  --pconly cap30   : 正解が PubChem の行にだけある query を、正例のある query の 30% まで間引く (seed 固定)
採点と panel の評価は scripts/p010_score.py → eval_panels.py で行う (p002_ranker の panel 照合は pool_v1 前提なので使わない)。
  CASMI_P002_DIR=data/processed/p010/m1/t0 .venv/bin/python scripts/p010_ranker.py --pconly natural --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p002_ranker import NON_FEAT, PARAMS  # noqa: E402

P002 = Path(os.environ["CASMI_P002_DIR"])
CAP = 0.30
CAP_SEED = 20261004


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--pconly", required=True, choices=["natural", "cap30"])
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feat = pd.read_parquet(P002 / "features_molecule.parquet")
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    pc = pd.read_parquet(P002 / "pc_rows.parquet")
    feat["set"] = q["set"].reindex(feat["qid"]).to_numpy()
    feat["fold"] = q["fold"].reindex(feat["qid"]).astype(str).to_numpy()
    feat["is_pc"] = pd.MultiIndex.from_frame(feat[["qid", "pidx"]]).isin(pd.MultiIndex.from_frame(pc[["qid", "pidx"]]))
    cols = [c for c in feat.columns if c not in NON_FEAT | {"set", "fold", "is_pc"}]
    assert len(cols) == 27, f"特徴の数が A' と違う: {len(cols)}"
    tr = feat[feat["set"] == "train"]
    pos = tr[tr["is_truth"]].groupby("qid")["is_pc"].agg(["any", "all"])
    keep_q = set(pos.index)
    pconly = set(pos.index[pos["all"]])
    info = {"pconly": a.pconly, "n_query_pos": len(keep_q), "n_pconly": len(pconly),
            "share_pconly_natural": len(pconly) / max(len(keep_q), 1),
            "n_query_all": int(tr["qid"].nunique())}
    if a.pconly == "cap30" and len(pconly) > CAP * len(keep_q):
        # 間引いた後の割合が CAP になる本数: n_pc' = CAP / (1 - CAP) × n_other
        n_other = len(keep_q) - len(pconly)
        n_keep = int(CAP / (1 - CAP) * n_other)
        rng = np.random.default_rng(CAP_SEED)
        drop = set(rng.choice(sorted(pconly), len(pconly) - n_keep, replace=False))
        keep_q -= drop
        info["n_pconly_kept"] = n_keep
    tr = tr[tr["qid"].isin(keep_q)]
    info["share_pconly_used"] = float(tr[tr["is_truth"]].groupby("qid")["is_pc"].all().mean())
    fit, es = tr[tr["fold"].isin(list("0123"))], tr[tr["fold"] == "4"]
    info.update(n_fit=int(fit["qid"].nunique()), n_es=int(es["qid"].nunique()))
    print(json.dumps(info, ensure_ascii=False), flush=True)

    def ds(d):
        d = d.sort_values(["qid", "pidx"])
        return lgb.Dataset(d[cols], d["is_truth"].astype(int), group=d.groupby("qid", sort=True).size().to_numpy(),
                           free_raw_data=False)

    dfit, des = ds(fit), ds(es)
    res = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        p = dict(PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        m = lgb.train(p, dfit, a.rounds, valid_sets=[des], valid_names=["fold4"],
                      callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
        m.save_model(out / f"model_s{seed}.txt")
        res[seed] = {"best_iter": m.best_iteration,
                     "gain": dict(zip(cols, m.feature_importance("gain").round(1).tolist()))}
        print(seed, m.best_iteration, flush=True)
    json.dump({"info": info, "seeds": res}, open(out / "ranker.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
