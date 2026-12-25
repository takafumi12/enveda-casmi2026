#!/usr/bin/env python3
"""PROP-010 G0-2 / G0-3 / G0-4 の要約 (T-alt)。

G0-2: 固定枠の算術 δ の比 δ_T / δ_J (分子 bootstrap、T-alt と J-alt を独立に再標本化) — 記録のみ
G0-3: T-alt の分類 (base / pubchem_only / nowhere、fold 内自然被覆)
G0-4: T-alt の pubchem_only 分子で、正解が M1 の候補 (上位 K) に入る割合。2 段 (前段 A の FPNet 上位 K1 → 後段 A' の FPNet)
      を K1 ∈ {500, 1000, 2000}・K ∈ {25, 50, 100} で、前段だけ (A の FPNet 上位 K) も参考に。進む条件: K1 のどれかで K=25 ≥ 0.15
時間: 1 分子の秒 (前段・後段・key の歩行 (3 つの K1 で共有)) の p50 / p99 (16 worker 並行)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data/processed/p010"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pc", default=str(P / "pc/talt_t0_k1cmp_v2.parquet"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    # G0-2
    dj = pd.read_parquet(P / "arith_mol/J-alt.parquet")["slot"].to_numpy()
    dt = pd.read_parquet(P / "arith_mol/T-alt.parquet")["slot"].to_numpy()
    bs = [rng.choice(dt, len(dt)).mean() / rng.choice(dj, len(dj)).mean() for _ in range(2000)]
    res["G0-2"] = {"delta_slot_T": float(dt.mean()), "delta_slot_J": float(dj.mean()),
                   "ratio": float(dt.mean() / dj.mean()), "ratio_ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                   "n_cov_T": len(dt), "n_cov_J": len(dj)}
    # G0-3
    tp = pd.read_parquet(P / "talt_pc/truth_pc.parquet", columns=["qid", "cls", "pc_window_n"])
    res["G0-3"] = {"n": len(tp), **{k: int(v) for k, v in tp["cls"].value_counts().items()},
                   "window_median": float(tp["pc_window_n"].median())}
    # G0-4 (分子ごとの記録の truth_r2_k1_*: M1 の候補 (上位 K) の中の正解の位置)
    mol = pd.read_parquet(str(a.pc).replace(".parquet", ".mol.parquet")).set_index("qid")
    po = sorted(set(tp.loc[tp["cls"] == "pubchem_only", "qid"]))
    rec = {}
    for c in [c for c in mol.columns if c.startswith("truth_r2_k1_")]:
        tr = mol[c].reindex(po).fillna(0)
        rec[c.replace("truth_r2_", "")] = {f"K{k}": float(((tr >= 1) & (tr <= k)).mean()) for k in (1, 5, 25, 50, 100)}
    res["G0-4"] = {"n_pubchem_only": len(po), "recall": rec, "pass_k25_ge_0.15": any(v["K25"] >= 0.15 for v in rec.values())}
    tt = mol[["t_stage1", "t_stage2", "t_walk"]]
    res["time_sec_per_mol"] = {c: {"p50": float(tt[c].median()), "p99": float(tt[c].quantile(.99))} for c in tt.columns}
    res["time_sec_per_mol"]["total"] = {"p50": float(tt.sum(1).median()), "p99": float(tt.sum(1).quantile(.99))}
    res["n_keys_per_mol"] = {"p50": float(mol["n_keys"].median()), "p99": float(mol["n_keys"].quantile(.99))}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
