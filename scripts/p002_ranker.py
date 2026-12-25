#!/usr/bin/env python3
"""PROP-002 #3: GBDT ranker (LightGBM lambdarank) の学習と panel 採点。

学習行 = set "train" の query (class 2 モードの特徴)。tuning fold 0-3 で学習、fold 4 で早期停止。seed 3 本。
panel の採点は提出 CSV を作って `casmi.scoring.molecule_ranks` (公式と同一の照合) で行い、
内部の順位 (候補の全順位) と 25 位以内で一致することを assert する。

出力 (data/processed/p002/ranker/): model_s{seed}.txt / ranks_s{seed}.parquet / scores_s{seed}.parquet
evidence: --out に panel 別の指標 json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.scoring import molecule_ranks, summarize  # noqa: E402

P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data" / "processed" / "p002"))  # 別版の再現用に差し替え可
POOL_DIR = ROOT / "data" / "processed" / "candidate_db" / "pool_v1"
PANELS = ["J-np", "J-e180", "J-alt", "J-c1", "T-iso"]
NON_FEAT = {"qid", "unit", "pidx", "is_truth"}
PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[1, 5, 25], learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambdarank_truncation_level=30, verbose=-1, num_threads=int(os.environ.get("CASMI_MAX_WORKERS", 16)),
              deterministic=True, force_row_wise=True)  # 判定方式 v3: 同 seed で完全一致 (ledger infra-lgb-deterministic)


def full_ranks(df: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """unit ごとに score 降順 (同点は pidx 昇順) に並べ、正解の全順位 (無ければ 0) を返す。"""
    d = df[["unit", "pidx", "is_truth"]].assign(s=score).sort_values(["unit", "s", "pidx"],
                                                                     ascending=[True, False, True])
    d["pos"] = d.groupby("unit").cumcount() + 1
    r = d[d["is_truth"]].groupby("unit")["pos"].min()
    n = d.groupby("unit").size()
    return pd.DataFrame({"rank_full": r.reindex(n.index).fillna(0).astype(int), "n_cand": n}), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rd = P002 / "ranker"
    rd.mkdir(exist_ok=True)
    feat = pd.read_parquet(P002 / "features_molecule.parquet")
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    pool = pd.read_parquet(POOL_DIR / "pool.parquet", columns=["pidx", "smiles"]).set_index("pidx")["smiles"]
    feat["set"] = q["set"].reindex(feat["qid"]).to_numpy()
    feat["fold"] = q["fold"].reindex(feat["qid"]).to_numpy()
    cols = [c for c in feat.columns if c not in NON_FEAT | {"set", "fold"}]
    tr = feat[feat["set"] == "train"]
    has_pos = tr.groupby("qid")["is_truth"].transform("any")
    tr = tr[has_pos]
    fit, es = tr[tr["fold"].isin(list("0123"))], tr[tr["fold"] == "4"]
    print(f"学習 query {fit['qid'].nunique():,} 行 {len(fit):,} / 早期停止 {es['qid'].nunique():,} / 特徴 {len(cols)}",
          flush=True)

    def ds(d):
        d = d.sort_values(["qid", "pidx"])
        return lgb.Dataset(d[cols], d["is_truth"].astype(int), group=d.groupby("qid", sort=True).size().to_numpy(),
                           free_raw_data=False)

    dfit, des = ds(fit), ds(es)
    ev = feat[feat["set"].isin(PANELS)].reset_index(drop=True)
    res = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        p = dict(PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        m = lgb.train(p, dfit, a.rounds, valid_sets=[des], valid_names=["fold4"],
                      callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
        m.save_model(rd / f"model_s{seed}.txt")
        sc = m.predict(ev[cols], num_iteration=m.best_iteration)
        ranks, ordered = full_ranks(ev, sc)
        ranks["qid"] = ranks.index
        ranks["set"] = q["set"].reindex(ranks["qid"]).to_numpy()
        ranks.to_parquet(rd / f"ranks_s{seed}.parquet")
        ordered[["unit", "pidx", "s", "pos"]].to_parquet(rd / f"scores_s{seed}.parquet", index=False)
        imp = dict(zip(cols, m.feature_importance("gain").round(1).tolist()))
        panel_res = {}
        for panel in PANELS:
            # 分母は panel の全分子 (窓内候補 0 の分子は特徴表に無い → rank 0・候補 0 で数える)
            all_q = q.index[q["set"] == panel]
            pr = ranks.reindex(all_q)
            pr["rank_full"] = pr["rank_full"].fillna(0).astype(int)
            pr["n_cand"] = pr["n_cand"].fillna(0).astype(int)
            top = ordered[ordered["unit"].isin(pr.index) & (ordered["pos"] <= 25)]
            sub = top.assign(smiles=pool.reindex(top["pidx"]).to_numpy()).groupby("unit", sort=True)["smiles"] \
                .apply(";".join).reset_index()
            sub["molecule_id"] = sub["unit"].str.split(":").str[1]
            sol = q.loc[pr.index, ["molecule_id", "truth_smiles"]].rename(columns={"truth_smiles": "smiles"})
            r_off = molecule_ranks(sub[["molecule_id", "smiles"]], sol)
            r_int = pr.set_index(pr.index.str.split(":").str[1])["rank_full"]
            r_int = r_int.where(r_int <= 25, 0)
            mism = int((r_off.reindex(r_int.index) != r_int).sum())
            assert mism == 0, f"{panel}: 公式照合と内部順位が {mism} 分子で不一致"
            recalled = pd.Series(pr["rank_full"].to_numpy() > 0, index=r_int.index)
            panel_res[panel] = summarize(r_off, recalled=recalled)
            panel_res[panel]["n_no_candidate"] = int((pr["n_cand"] == 0).sum())
        res[seed] = {"best_iter": m.best_iteration, "panels": panel_res, "gain": imp}
        print(seed, json.dumps({k: round(v["mrr25"], 4) for k, v in panel_res.items()}), flush=True)
    json.dump(res, open(out / "ranker_panels.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
