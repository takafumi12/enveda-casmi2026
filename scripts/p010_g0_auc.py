#!/usr/bin/env python3
"""PROP-010 G0-6: 由来の判別 AUC (T-alt の M1 の候補)。

「PubChem の候補 (pc_rows) / COCONUT の候補 (自然被覆の行で key が COCONUT にあるもの)」を、
  (i) 27 特徴全体、(ii) FPNet の 4 列 (fp_ll_mean / fp_ll_max / fp_ll_mean_rk / fp_ll_mean_gap) だけ
で当てる LightGBM 分類器の out-of-fold AUC (query の group で 5 分割)。CI は query クラスタ bootstrap。
記録のみ (§2.3)。(ii) が高いと、FPNet 自体が PubChem の候補を区別できる (PROP-008 §6.5 の decoy の仮説) — g の読みに使う。
  CASMI_P002_DIR=data/processed/p010/m1tmp/talt CASMI_POOL_DIR=data/processed/p010/pool_talttmp \\
    .venv/bin/python scripts/p010_g0_auc.py --out experiments/evidence/p010-g0/g0_6_auc.json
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p002_ranker import NON_FEAT  # noqa: E402

P002 = Path(os.environ["CASMI_P002_DIR"])
POOL = Path(os.environ["CASMI_POOL_DIR"])
FP_COLS = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]


def oof_auc(X, y, grp, rng):
    pred = np.zeros(len(y))
    fold = grp % 5
    for f in range(5):
        tr, te = fold != f, fold == f
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, verbose=-1,
                           num_threads=4, seed=0, force_col_wise=True, deterministic=True),
                      lgb.Dataset(X[tr].astype(np.float32), y[tr]), 300)
        print(f"  fold {f} 済", flush=True)
        pred[te] = m.predict(X[te])
    auc = roc_auc_score(y, pred)
    ug = np.unique(grp)
    idx = {g: np.where(grp == g)[0] for g in ug}
    bs = []
    print(f"  AUC {auc:.3f}、bootstrap 中", flush=True)
    for _ in range(200):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[s])) == 2:
            bs.append(roc_auc_score(y[s], pred[s]))
    return float(auc), [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = pd.read_parquet(P002 / "features_molecule.parquet")
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    pc = pd.read_parquet(P002 / "pc_rows.parquet")
    key = pd.read_parquet(POOL / "pool.parquet", columns=["key"])["key"].to_numpy()
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    is_pc = pd.MultiIndex.from_frame(f[["qid", "pidx"]]).isin(pd.MultiIndex.from_frame(pc[["qid", "pidx"]]))
    in_coco = pd.Series(key[f["pidx"].to_numpy()]).isin(coco).to_numpy()
    sel = is_pc | (~is_pc & in_coco)
    d = f[sel].reset_index(drop=True)
    y = is_pc[sel].astype(int)
    grp = q["group_id"].reindex(d["qid"]).to_numpy(np.int64)
    cols = [c for c in d.columns if c not in NON_FEAT]
    assert len(cols) == 27, len(cols)
    rng = np.random.default_rng(0)
    res = {"n_rows": int(len(d)), "n_pubchem": int(y.sum()), "n_coconut": int((1 - y).sum()),
           "n_query": int(d["qid"].nunique())}
    res["auc_all27"], res["auc_all27_ci"] = oof_auc(d[cols].to_numpy(), y, grp, rng)
    res["auc_fpnet4"], res["auc_fpnet4_ci"] = oof_auc(d[FP_COLS].to_numpy(), y, grp, rng)
    res["note"] = "0.8 は PROP-010 §2.3 の目安 (由来の点閾値ではなく記録)。同じ窓の候補どうしを比べているので、質量の分布の差は小さい"
    print(json.dumps(res, ensure_ascii=False, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
