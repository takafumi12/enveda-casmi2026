#!/usr/bin/env python3
"""PROP-020 §3 の層の事前宣言 (実行前に作る): J-alt の被覆内の分子について
  Δnn = 正解構造の学習 fold 0-4 全体への最近傍 Tanimoto − half 0・half 1 への最近傍の平均 (ECFP4 2048)
  ana = 正解の ana_p3_max (A' の特徴表、抽出 t0)
を出し、それぞれ中央値で上下 2 層に分ける。層ごとの検出力 (gate_power の規則を層の分子だけに当てる) も出す。
出力: experiments/evidence/p020-design/layers_jalt.parquet (qid / covered / dnn / ana / dnn_layer / ana_layer)、layers_power.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p020_layers.py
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
sys.path.insert(0, str(ROOT / "scripts"))
from eval_panels import baseline_sources  # noqa: E402
from gate_power import power  # noqa: E402

from casmi.evalv2 import coverage_keys, covered_flags  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.oof import oof_half  # noqa: E402

P = ROOT / "data/processed"
OUT = ROOT / "experiments/evidence/p020-design"
G = {}


def nn(args):
    Q, ref = args
    R = G[ref]
    pr = np.bitwise_count(R).sum(1, dtype=np.int32)
    o = np.zeros(len(Q))
    for i, a in enumerate(Q):
        inter = np.bitwise_count(R & a).sum(1, dtype=np.int32)
        o[i] = float((inter / np.maximum(int(np.bitwise_count(a).sum()) + pr - inter, 1)).max())
    return o


def main():
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"])
    fp = np.load(P / "candidate_db/pool_v1/fp.npy")
    k2p = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "fold", "group_id"])
    tr = g[g["fold"].isin(list("01234"))]
    half = oof_half(tr["group_id"].to_numpy(), 0)
    for h in (0, 1):
        G[f"h{h}"] = fp[k2p.reindex(tr.loc[half == h, "metric_key"]).dropna().astype(np.int64).to_numpy()]
    jq = q[q["set"] == "J-alt"].copy()
    srcs, j_keys = baseline_sources()
    cover = coverage_keys(srcs, j_keys, "J-alt")[0]
    jq["covered"] = covered_flags(q, "J-alt", cover).reindex(jq.index).to_numpy()
    jq["tp"] = k2p.reindex([metric_key(s) for s in jq["truth_smiles"]]).to_numpy()
    n_miss = int(jq["tp"].isna().sum())
    assert n_miss < 0.01 * len(jq), f"J-alt の正解が pool_v1 に無い分子が多すぎる: {n_miss}"
    jq = jq[jq["tp"].notna()].copy()  # metric key が pool の key と合わない数件 (層は付けない = 「対象外」)
    Qfp = fp[jq["tp"].astype(np.int64).to_numpy()]
    jobs = [(Qfp[i:i + 50], r) for r in ("h0", "h1") for i in range(0, len(Qfp), 50)]
    with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        res = p.map(nn, jobs)
    k = len(range(0, len(Qfp), 50))
    n0, n1 = np.concatenate(res[:k]), np.concatenate(res[k:])
    jq["dnn"] = np.maximum(n0, n1) - (n0 + n1) / 2
    f = pd.read_parquet(P / "p008/own/features_molecule.parquet", columns=["qid", "is_truth", "ana_p3_max"])
    jq["ana"] = f[f["is_truth"]].groupby("qid")["ana_p3_max"].max().reindex(jq.index).to_numpy()
    cov = jq[jq["covered"]]
    for col in ("dnn", "ana"):
        med = float(cov[col].median())
        jq[f"{col}_layer"] = np.where(~jq["covered"], "被覆外", np.where(jq[col] > med, "高", "低"))
        jq.attrs[f"{col}_median"] = med
    OUT.mkdir(parents=True, exist_ok=True)
    jq.reset_index()[["qid", "covered", "dnn", "ana", "dnn_layer", "ana_layer"]].to_parquet(OUT / "layers_jalt.parquet", index=False)
    # 層ごとの検出力: 分散の形 = 片 half → 平均 (自然被覆) の分子差。層の中の分子だけに δ を足す (層の平均差が δ)
    shape = pd.read_parquet(OUT / "slope_mol_jalt.parquet").set_index("qid")["d_h0"]
    pw = {}
    for col in ("dnn_layer", "ana_layer"):
        for lay in ("高", "低"):
            d = shape.reindex(jq.index[jq[col] == lay]).dropna().to_numpy()
            pw[f"{col}={lay}"] = {"n": int(len(d)), **{f"delta_{x}": round(power(d, x)["pass_prob"], 3) for x in (0.008, 0.015)}}
    out = {"dnn_median": jq.attrs["dnn_median"], "ana_median": jq.attrs["ana_median"], "n_covered": int(jq["covered"].sum()),
           "dnn_quantiles_covered": np.round(np.quantile(cov["dnn"], [0.1, 0.5, 0.9]), 3).tolist(),
           "n_truth_key_not_in_pool": n_miss, "power_rule": "層の分子だけで CI 下端 > 0 (min_diff 0)", "power": pw}
    json.dump(out, open(OUT / "layers_power.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
