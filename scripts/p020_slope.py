#!/usr/bin/env python3
"""PROP-020 R-1 R1・R2: FPNet 単独の伸び → パイプラインの J-alt 自然被覆の伸び の傾きを、既存資産で実測する。

同じ ranker (A' の決定的設定 5 本、score 平均) で、J 側の FPNet 特徴だけを替えた 3 つの特徴表を採点する:
  avg = 2 half の平均 (A')、h0 = half 0 の対だけ、h1 = half 1 の対だけ (`p008/own_h{0,1}gate`、J-np / J-alt / J-c1、抽出 t0)。
出力: 自然被覆 MRR と paired 差 (avg − h0、avg − h1)、FPNet 単独 MRR の差との比 (傾き)、分子ごとの差 (gate_power の分散の形)
  → experiments/evidence/p020-design/slope.json・slope_mol_jalt.parquet
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p020_slope.py
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_panels import baseline_sources  # noqa: E402

from casmi.evalv2 import boot_ci, coverage_keys, natural_table  # noqa: E402
from casmi.metric import metric_key  # noqa: E402

P = ROOT / "data/processed"
OUT = ROOT / "experiments/evidence/p020-design"
q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
pool_key = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
srcs, j_keys = baseline_sources()
models = [lgb.Booster(model_file=str(P / f"ranker_det_v1/run1/models/A_s{s}.txt")) for s in range(5)]
cols = models[0].feature_name()
variants = {"avg": P / "p008/own/features_molecule.parquet", "h0": P / "p008/own_h0gate/features_molecule.parquet",
            "h1": P / "p008/own_h1gate/features_molecule.parquet"}
alone = json.load(open(ROOT / "experiments/evidence/p008-own/gate_fpnet_alone.json"))
res, mol = {}, {}
for panel in ["J-alt", "J-np", "J-c1"]:
    cover = coverage_keys(srcs, j_keys, panel)[0]
    tk = {u: metric_key(s) for u, s in zip(q.index[q["set"] == panel], q.loc[q["set"] == panel, "truth_smiles"])}
    rr = {}
    for name, path in variants.items():
        f = pd.read_parquet(path)
        f = f[f["qid"].str.startswith(panel + ":")]
        s = np.mean([m.predict(f[cols], num_iteration=m.best_iteration) for m in models], axis=0)
        d = f[["qid", "pidx", "is_truth"]].assign(s=s).sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
        d["pos"] = d.groupby("qid").cumcount() + 1
        d["key"] = pool_key.reindex(d["pidx"]).to_numpy()
        # 自然被覆: 強制挿入の正解 (pool で j_group ≥ 0) は被覆外として natural_table が 0 にする。順位は正解 key の最小 pos
        hit = d[d["key"].to_numpy() == d["qid"].map(tk).to_numpy()]
        ranks = hit.groupby("qid")["pos"].min().reindex(q.index[q["set"] == panel]).fillna(0).astype(int)
        rr[name] = natural_table(q, ranks, cover, panel)["rr"]
    rng = np.random.default_rng(0)
    r = {k: round(float(v.mean()), 4) for k, v in rr.items()}
    for b in ("h0", "h1"):
        dd = (rr["avg"] - rr[b]).to_numpy()
        r[f"avg_minus_{b}"] = round(float(dd.mean()), 4)
        r[f"avg_minus_{b}_ci"] = [round(x, 4) for x in boot_ci(dd, rng)]
        if panel == "J-alt":
            mol[b] = dd
    if panel in alone.get("own_oof", {}) and panel in alone.get("own_h0pair", {}):
        da = alone["own_oof"][panel] - alone["own_h0pair"][panel]
        r["fpnet_alone_avg_minus_h0"] = round(da, 4)
        r["slope_pipeline_per_alone_h0"] = round(r["avg_minus_h0"] / da, 3) if da else None
    res[panel] = r
OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / "slope.json", "w"), ensure_ascii=False, indent=1)
qa = q.index[q["set"] == "J-alt"]
pd.DataFrame({"qid": qa, "d_h0": mol["h0"], "d_h1": mol["h1"]}).to_parquet(OUT / "slope_mol_jalt.parquet", index=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
