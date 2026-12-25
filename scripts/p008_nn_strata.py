#!/usr/bin/env python3
"""PROP-008 R-2 B3: 学習行 (OOF) と J の FPNet 単独 MRR の差は「近縁構造による過信」か「分布の差」か。

各 query の正解構造について、その query の FPNet が学習した構造集合への最近傍 Tanimoto (ECFP4 2048) を出す:
  学習行 (set=train) = 逆の half の学習構造 (OOF の model が見た構造)、J = fold 0-4 全体 (2 half の平均の model が見た構造)。
最近傍類似の層ごとに FPNet 単独 MRR@25 (強制挿入、fp_ll_mean の順位) を並べる。A の FPNet (同じ OOF 規則) も同じ層で並べる。
出力: experiments/evidence/p008-own/nn_strata.json

  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p008_nn_strata.py
"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
P = ROOT / "data/processed"
G = {}


def nn_sim(args):
    """query の packed FP の塊 × 参照集合 → 最近傍 Tanimoto。"""
    Q, ref_name = args
    R = G[ref_name]
    pr = np.bitwise_count(R).sum(1, dtype=np.int32)
    out = np.zeros(len(Q))
    for i, a in enumerate(Q):
        inter = np.bitwise_count(R & a).sum(1, dtype=np.int32)
        pa = int(np.bitwise_count(a).sum())
        un = pa + pr - inter
        out[i] = float((inter / np.maximum(un, 1)).max())
    return out


def main():
    q = pd.read_parquet(P / "p002/queries.parquet")
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"])
    fp = np.load(P / "candidate_db/pool_v1/fp.npy")
    k2p = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "fold", "group_id"])
    tr = g[g["fold"].isin(list("01234"))]
    for h in (0, 1):
        G[f"h{h}"] = fp[k2p.reindex(tr.loc[tr["group_id"] % 2 == h, "metric_key"]).dropna().astype(np.int64).to_numpy()]
    G["all"] = np.concatenate([G["h0"], G["h1"]])
    from casmi.metric import metric_key

    rng = np.random.default_rng(0)
    sel = []
    for st, n in [("train", 3000), ("J-alt", 1500), ("J-np", 250), ("J-c1", 271)]:
        d = q[q["set"] == st]
        sel.append(d.sample(min(n, len(d)), random_state=0))
    s = pd.concat(sel)
    s["tkey"] = [metric_key(x) for x in s["truth_smiles"]]
    s["tp"] = k2p.reindex(s["tkey"]).to_numpy()
    s = s.dropna(subset=["tp"])
    s["ref"] = np.where(s["set"] == "train", np.where(s["group_id"] % 2 == 0, "h1", "h0"), "all")
    jobs, idx = [], []
    for ref, d in s.groupby("ref"):
        Q = fp[d["tp"].astype(np.int64).to_numpy()]
        for c in range(0, len(Q), 100):
            jobs.append((Q[c:c + 100], ref))
            idx.append(d.index[c:c + 100])
    with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        res = p.map(nn_sim, jobs)
    s["nn_tan"] = pd.concat([pd.Series(r, index=i) for r, i in zip(res, idx)])
    out = {"bins": [0, 0.5, 0.7, 0.85, 1.01]}
    for tag, path in [("own", P / "p008/own/features_molecule.parquet"), ("A", P / "p002/features_molecule.parquet")]:
        f = pd.read_parquet(path, columns=["qid", "is_truth", "fp_ll_mean_rk"])
        r = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
        s[f"rr_{tag}"] = pd.Series(np.where(r <= 25, 1 / r, 0.0), index=r.index).reindex(s["qid"]).fillna(0).to_numpy()
    s["bin"] = pd.cut(s["nn_tan"], out["bins"], right=False)
    tab = s.groupby(["set", "bin"], observed=False).agg(n=("qid", "size"), rr_own=("rr_own", "mean"), rr_A=("rr_A", "mean"))
    out["by_set_bin"] = {f"{a}|{b}": {k: (round(float(v), 4) if k != "n" else int(v)) for k, v in row.items()}
                         for (a, b), row in tab.iterrows()}
    out["nn_tan_median_by_set"] = {k: round(float(v), 3) for k, v in s.groupby("set")["nn_tan"].median().items()}
    out["overall_by_set"] = {k: {"rr_own": round(float(d["rr_own"].mean()), 4), "rr_A": round(float(d["rr_A"].mean()), 4),
                                 "n": int(len(d))} for k, d in s.groupby("set")}
    # J の nn_tan 分布に学習行を重み付けしたときの学習行の MRR (類似を揃えた比較)
    jb = s[s["set"] == "J-alt"]["bin"].value_counts(normalize=True)
    trb = s[s["set"] == "train"]
    w = trb["bin"].map(jb / trb["bin"].value_counts(normalize=True)).astype(float).fillna(0)
    out["train_reweighted_to_Jalt_nn"] = {"rr_own": round(float((trb["rr_own"] * w).sum() / w.sum()), 4),
                                          "rr_A": round(float((trb["rr_A"] * w).sum() / w.sum()), 4)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(ROOT / "experiments/evidence/p008-own/nn_strata.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
