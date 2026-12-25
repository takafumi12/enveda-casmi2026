#!/usr/bin/env python3
"""PROP-017 R1 (施策 2): PubChem 専用 ranker で PubChem 内を並べ、R0 と同じ固定枠 (K=3・間隔 2・5 本) に差し込む — T-alt の gate 0。

ranker: 学習 fold 0-3 の query の PubChem の表 (上位 m 本、PubChem の候補どうしだけ) で LightGBM lambdarank。
  特徴は G0-4 で凍結したもの (experiments/evidence/p017-g0/features.json の pc)、葉 7・木 100・学習率 0.05、s2_pct 増加・lr2 減少の単調制約。
  床 (B3): seed 5 本 (bagging 0.8・feature 0.9、決定的) で学習し、R0 比の差の seed 間 SD を床とする。判定 arm = 5 本の score 平均。
T-alt は学習に使わない (完全に外側)。R0 = 同じ固定枠で FPNet 順 (r2)。
identity (G0-5 c): ranker の代わりに r2 の順を使うと R0 と全分子で一致。
出力: experiments/evidence/p017-g0/r1_<tag>.json、data/processed/p017/ranker/<tag>_m{m}_s{seed}.txt (既定 tag = talt。判定の model は p017_train.py の r1_m{m}_s{seed}.txt)
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p017_r1.py --m 20,50,100
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p016_gate0 import boot, merge_rank, rr  # noqa: E402
from p017_feat import pc_features  # noqa: E402

D = ROOT / "data/processed/p017/data"
EV = ROOT / "experiments/evidence/p017-g0"
MD = ROOT / "data/processed/p017/ranker"
TIE = 0.0036
SEEDS = range(5)


def train_ranker(tr: pd.DataFrame, feats: list, seed: int, threads: int):
    import lightgbm as lgb

    tr = tr.sort_values(["qid", "r2"])
    grp = tr.groupby("qid", sort=False).size().to_numpy()
    mono = [1 if f == "s2_pct" else (-1 if f == "lr2" else 0) for f in feats]
    ds = lgb.Dataset(tr[feats].to_numpy(np.float32), tr["is_truth"].astype(int).to_numpy(), group=grp, free_raw_data=False)
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5], "num_leaves": 7, "learning_rate": 0.05,
              "min_data_in_leaf": 50, "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.9,
              "monotone_constraints": mono, "seed": seed, "deterministic": True, "force_row_wise": True,
              "num_threads": threads, "verbose": -1, "lambdarank_truncation_level": 20}
    return lgb.train(params, ds, num_boost_round=100)


def fixed_slot_rr(ids, alist, blist, tk):
    return rr(np.array([merge_rank(alist.get(u, []), blist.get(u, []), tk[u], 3, 2, 5) for u in ids]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default="20,50,100")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    ap.add_argument("--drop", default="", help="外す特徴 (カンマ区切り、ablation 用)")
    ap.add_argument("--tag", default="talt", help="model と出力の名前 (判定の model r1_m{m}_s{seed}.txt を上書きしない)")
    a = ap.parse_args()
    feats = json.load(open(EV / "features.json"))["frozen"]["pc"]
    drop = [x for x in a.drop.split(",") if x]
    assert set(drop) <= set(feats), f"知らない特徴 {drop}"
    feats = [f for f in feats if f not in drop]
    rng = np.random.default_rng(0)
    tq = pd.read_parquet(D / "talt_q.parquet")
    ids = sorted(tq.index)
    ta = pd.read_parquet(D / "talt_a.parquet").sort_values(["qid", "pos"])
    alist = ta.groupby("qid")["key"].apply(list).to_dict()
    tk = {u: set(ta.loc[(ta["qid"] == u) & ta["is_truth"], "key"]) for u in ids}
    tp = pc_features(pd.read_parquet(D / "talt_pc.parquet"))
    for u, d in tp[tp["is_truth"]].groupby("qid"):
        tk[u] = tk[u] | set(d["key"])
    base_r = ta[ta["is_truth"]].groupby("qid")["pos"].min().reindex(ids).fillna(0).astype(int)
    base = rr(np.where((base_r >= 1) & (base_r <= 25), base_r, 0))
    covered = (base_r > 0).to_numpy()
    tr_all = pc_features(pd.read_parquet(D / "train_pc.parquet"))
    res = {"features": feats, "n_train_mol": int(tr_all["qid"].nunique()), "n_train_pos_mol": int(tr_all.groupby("qid")["is_truth"].any().sum()),
           "m": {}}
    MD.mkdir(parents=True, exist_ok=True)
    for m in [int(x) for x in a.m.split(",")]:
        tpm = tp[tp["r2"] <= m]
        r0_list = tpm.sort_values(["qid", "r2"]).groupby("qid")["key"].apply(list).to_dict()
        r0 = fixed_slot_rr(ids, alist, r0_list, tk)
        # identity (G0-5 c): r2 の順 = R0。m に依らず R0 は上位 5 本しか使わない
        tr = tr_all[tr_all["r2"] <= m]
        X = tpm[feats].to_numpy(np.float32)
        scores, per_seed = [], []
        for s in SEEDS:
            bst = train_ranker(tr, feats, s, a.threads)
            bst.save_model(str(MD / f"{a.tag}_m{m}_s{s}.txt"))
            sc = bst.predict(X, num_threads=a.threads)
            scores.append(sc)
            o = tpm.assign(sc=sc).sort_values(["qid", "sc", "r2"], ascending=[True, False, True])
            per_seed.append(fixed_slot_rr(ids, alist, o.groupby("qid")["key"].apply(list).to_dict(), tk))
        o = tpm.assign(sc=np.mean(scores, 0)).sort_values(["qid", "sc", "r2"], ascending=[True, False, True])
        r1 = fixed_slot_rr(ids, alist, o.groupby("qid")["key"].apply(list).to_dict(), tk)
        d = r1 - r0
        ds = [float((x - r0).mean()) for x in per_seed]
        floor = float(np.std(ds, ddof=1))
        tie = max(TIE, 2 * floor)
        res["m"][m] = {"r0_vs_base": round(float((r0 - base).mean()), 4), "r1_vs_base": round(float((r1 - base).mean()), 4),
                       "delta_r1_r0": round(float(d.mean()), 4), "ci": [round(x, 4) for x in boot(d, rng)],
                       "delta_by_seed": [round(x, 4) for x in ds], "floor_sd": round(floor, 4), "tie": round(tie, 4),
                       "gain": round(float(d[~covered].sum() / len(d)), 4), "dilution": round(float(d[covered].sum() / len(d)), 4),
                       "covered_changed": int((d[covered] != 0).sum()),
                       "q1_share_pc_only": {"r0": round(float((r0[~covered] == 0.25).mean()), 4), "r1": round(float((r1[~covered] == 0.25).mean()), 4)},
                       "pass_2tie": bool(d.mean() >= 2 * tie and boot(d, rng)[0] > 0)}
        print(m, res["m"][m], flush=True)
    EV.mkdir(parents=True, exist_ok=True)
    res["drop"] = drop
    json.dump(res, open(EV / f"r1_{a.tag}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
