#!/usr/bin/env python3
"""PROP-011 ①②: 2×2 (B1 = ① + lambdarank / B2 = 27 特徴 + HistGB / B12 = ① + HistGB) の学習と panel 候補表の書き出し。

学習行 = A' と同じ (set "train" の正解を含む query、fold 0-3)。
  lambdarank (B1): scripts/p002_ranker.py の PARAMS・fold 4 の ndcg で early stopping をそのまま (特徴だけ 33 本)
  HistGB (B2・B12): 公開値 GBM = max_depth 6・max_iter 500・lr 0.03・min_samples_leaf 80・l2 1.0、early stopping なし
                    (事前登録)。seed i = 学習分子 (query group) の 80% を seed i で抽出して学習 (B2 の揺れの源)。
                    fold 4 は使わない (A' の学習 fit と同じ行集合の部分集合)
採点: J-alt は抽出 t0/t101/t102、J-np・J-c1・J-e180 は t0。score = predict_proba[:, 1] (HistGB) / raw score (lambdarank)
出力: <out>/<arm>_cands/<抽出>/cands_s<seed>.parquet (eval_panels の --arm 入力)、<out>/models/、<out>/<arm>_meta.json

  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p011_rank.py --arm B12 \
      --feat-prefix own --out data/processed/p011
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = os.environ.get("CASMI_MAX_WORKERS", "16")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p011_common import NON_FEAT, P008, XFEAT, CandExporter, add_xfeat, wiring_report  # noqa: E402

PANELS_T0 = ["J-np", "J-alt", "J-c1", "J-e180"]
LGB_PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[1, 5, 25], learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambdarank_truncation_level=30, verbose=-1, num_threads=int(os.environ.get("CASMI_MAX_WORKERS", 16)),
                  deterministic=True, force_row_wise=True)  # 判定方式 v3 (= p002_ranker.PARAMS)
GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0,
           early_stopping=False)
ARMS = {"A": (False, "lgb"),  # A' と同じ設定 (床の測り直し — ranker-floor-v3)
        "B1": (True, "lgb"), "B2": (False, "hgb"), "B12": (True, "hgb")}


def load(d: Path, q: pd.DataFrame, use_x: bool) -> pd.DataFrame:
    f = pd.read_parquet(d / "features_molecule.parquet")
    assert len(f) > 0, f"特徴表が空: {d}"
    return add_xfeat(f) if use_x else f.sort_values(["qid", "pidx"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--feat-prefix", default="own", help="data/processed/p008/<prefix>{,_rs101,_rs102} (A'' は own_b)")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--drop", default=None,
                    help="info-channel-ablation: この接頭辞の特徴群 (相対特徴 _rk/_gap を含む) を外す。カンマ区切りで複数 (lib/ana/fp/mf)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feat-root", default=str(P008),
                    help="PROP-039: 特徴表の dir の親 (<root>/<prefix>{,_rs101,_rs102})。既定は data/processed/p008")
    a = ap.parse_args()
    use_x, kind = ARMS[a.arm]
    tag = a.arm if a.feat_prefix == "own" else f"{a.arm}_{a.feat_prefix}"
    if a.drop:
        drops = a.drop.split(",")
        assert set(drops) <= {"lib", "ana", "fp", "mf"}, drops
        tag = f"{tag}_no{'+'.join(drops)}"
    out = Path(a.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    ex = CandExporter()
    q = ex.q.set_index("qid")
    root = Path(a.feat_root)
    extr = {"t0": root / a.feat_prefix, "t101": root / f"{a.feat_prefix}_rs101", "t102": root / f"{a.feat_prefix}_rs102"}
    t = time.time()
    f0 = load(extr["t0"], q, use_x)
    f0["set"] = q["set"].reindex(f0["qid"]).to_numpy()
    f0["fold"] = q["fold"].reindex(f0["qid"]).to_numpy()
    cols = [c for c in f0.columns if c not in NON_FEAT]
    # PROP-039: D (DreaMS) の fp_ll 系 4 列 (+ X_diff の 3 列 / X_conf の 9 列、scripts/p039_xfeat.py)
    p039 = {"rank_diff", "score_diff", "top5_rescue", "d_margin", "d_spread", "fd_spearman", "d_bitdis", "q_npeaks", "q_prec"}
    n_d = sum(c.startswith("dfp_") or c in p039 for c in cols)
    assert n_d in (0, 4, 7, 13) and len(cols) == (33 if use_x else 27) + n_d, f"特徴数 {len(cols)}"
    if a.drop:
        gone = [c for c in cols if c.startswith(tuple(d + "_" for d in drops))]
        assert gone, f"--drop {a.drop} で外す列が無い"
        cols = [c for c in cols if c not in gone]
        print(f"[{a.arm}] 外した {len(gone)} 列: {gone}", flush=True)
    meta = {"arm": a.arm, "feat_prefix": a.feat_prefix, "kind": kind, "features": cols,
            "params": LGB_PARAMS if kind == "lgb" else GBM}
    if use_x:
        meta["wiring"] = {"t0": wiring_report(f0, q["set"])}
        print("配線", json.dumps(meta["wiring"]["t0"], ensure_ascii=False), flush=True)
    tr = f0[f0["set"] == "train"]
    tr = tr[tr.groupby("qid")["is_truth"].transform("any")]
    fit, es = tr[tr["fold"].isin(list("0123"))], tr[tr["fold"] == "4"]
    fit_q = np.array(sorted(fit["qid"].unique()))
    print(f"[{a.arm}] 学習 query {len(fit_q):,} 行 {len(fit):,} 特徴 {len(cols)} ({time.time() - t:.0f}s)", flush=True)
    ev = {"t0": f0[f0["set"].isin(PANELS_T0)].reset_index(drop=True)}
    for e in ("t101", "t102"):
        fe = load(extr[e], q, use_x)
        fe = fe[fe["qid"].map(q["set"]) == "J-alt"].reset_index(drop=True)
        assert fe["qid"].nunique() > 1400, f"{e}: J-alt の分子が少ない"
        if use_x:
            meta["wiring"][e] = wiring_report(fe, q["set"])
        ev[e] = fe
    seeds = [int(s) for s in a.seeds.split(",")]
    meta["seeds"] = {}
    for s in seeds:
        t = time.time()
        if kind == "lgb":
            def ds(d):
                d = d.sort_values(["qid", "pidx"])
                return lgb.Dataset(d[cols], d["is_truth"].astype(int),
                                   group=d.groupby("qid", sort=True).size().to_numpy(), free_raw_data=False)
            p = dict(LGB_PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s)
            m = lgb.train(p, ds(fit), 3000, valid_sets=[ds(es)], valid_names=["fold4"],
                          callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
            m.save_model(out / "models" / f"{tag}_s{s}.txt")
            score = lambda X: m.predict(X, num_iteration=m.best_iteration)  # noqa: E731
            info = {"best_iter": m.best_iteration,
                    "gain": dict(zip(cols, m.feature_importance("gain").round(1).tolist()))}
        else:
            rng = np.random.default_rng(s)
            sub_q = rng.choice(fit_q, int(round(0.8 * len(fit_q))), replace=False)
            d = fit[fit["qid"].isin(sub_q)]
            m = HistGradientBoostingClassifier(random_state=s, **GBM)
            m.fit(d[cols].to_numpy(np.float64), d["is_truth"].astype(int).to_numpy())
            assert m.n_iter_ == GBM["max_iter"], f"iter {m.n_iter_}"
            pickle.dump(m, open(out / "models" / f"{tag}_s{s}.pkl", "wb"))
            score = lambda X: m.predict_proba(X.to_numpy(np.float64))[:, 1]  # noqa: E731
            info = {"n_iter": int(m.n_iter_), "n_query": int(len(sub_q)), "n_rows": int(len(d))}
        for e, fe in ev.items():
            sc = score(fe[cols])
            assert np.isfinite(sc).all() and np.std(sc) > 0, f"{e}: score が不正"
            c = ex.export(fe, sc, PANELS_T0 if e == "t0" else ["J-alt"])
            od = out / f"{tag}_cands" / e
            od.mkdir(parents=True, exist_ok=True)
            c.to_parquet(od / f"cands_s{s}.parquet", index=False)
            # bag 用に J の score も保存 (記録のみ)
            fe[["qid", "pidx"]].assign(s=sc).to_parquet(od / f"scores_s{s}.parquet", index=False)
        info["sec"] = round(time.time() - t, 1)
        meta["seeds"][s] = info
        print(f"[{a.arm}] seed {s} {json.dumps({k: v for k, v in info.items() if k != 'gain'})}", flush=True)
    json.dump(meta, open(out / f"{tag}_meta.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(f"DONE p011-rank {tag}", flush=True)


if __name__ == "__main__":
    main()
