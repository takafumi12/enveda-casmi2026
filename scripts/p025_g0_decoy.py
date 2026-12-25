#!/usr/bin/env python3
"""PROP-025 gate 0 (1): FPNet (scripts/p008_fpnet.py) の対照学習 decoy の棚卸し。

p008_fpnet.py の Data.negs と同じ規則 (pool_v1 から J 構造を除き質量順 → 正解の ±10 ppm 窓から 63 本を一様・復元抽出、
自分を引いたら隣へ、窓に他が無ければ pool 全体から乱択) を学習行の無作為抽出で再現し、decoy が
同じ分子式の異性体か・ECFP4 Tanimoto がいくつか・何種類の構造か を数える。val の hardneg-top1 も同じ関数 (D.batch) を通る。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p025_g0_decoy.py
出力: experiments/evidence/p025-g0/decoy_inventory.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.fp import tanimoto  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "experiments/evidence/p025-g0"
K, PPM, N_SAMPLE = 63, 10.0, 20000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet",
                           columns=["pidx", "key", "formula", "mass", "j_group"])
    fp = np.load(ROOT / "data/processed/candidate_db/pool_v1/fp.npy")
    keep = (pool["j_group"] == -1).to_numpy()
    pool, fp = pool[keep].reset_index(drop=True), fp[keep]
    o = np.argsort(pool["mass"].to_numpy(), kind="stable")
    pool, fp = pool.iloc[o].reset_index(drop=True), fp[o]
    pmass, pform = pool["mass"].to_numpy(), pool["formula"].to_numpy()
    # 学習行 (fold 0-4、label 衝突除外) → 構造 key → pool 位置 (Data と同じ写像。peak 0 本の行の除外は省く)
    rows = pd.read_parquet(SPLIT / "rows.parquet", columns=["row", "group_id", "fold"])
    ex = pd.read_parquet(SPLIT / "excluded_rows.parquet")["row"]
    r = rows[rows["fold"].isin(list("01234")) & ~rows["row"].isin(ex)]
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "normalized_smiles"])
    gk = pd.read_parquet(SPLIT / "groups.parquet", columns=["normalized_smiles", "metric_key"]) \
        .set_index("normalized_smiles")["metric_key"]
    key = gk.reindex(meta.set_index("row").loc[r["row"], "normalized_smiles"]).to_numpy()
    s2p = pd.Series(np.arange(len(pool)), index=pool["key"]).reindex(key).to_numpy()
    assert np.isfinite(s2p).mean() > 0.99, "学習構造が pool に無い"
    pos_all = s2p[np.isfinite(s2p)].astype(np.int64)
    rng = np.random.default_rng(0)
    pos = rng.choice(pos_all, N_SAMPLE, replace=False)  # 学習は行 (spectrum) 単位で一様に引く → 行の無作為抽出
    m = pmass[pos]
    lo = np.searchsorted(pmass, m - m * PPM / 1e6, "left")
    hi = np.searchsorted(pmass, m + m * PPM / 1e6, "right")
    recs = []
    for p, a, b in zip(pos, lo, hi):
        n_win = int(b - a - 1)
        if n_win <= 0:
            c = rng.integers(0, len(pmass), K)
            fallback = True
        else:
            c = rng.integers(a, b, K)
            bad = c == p
            c[bad] = np.where(c[bad] + 1 < b, c[bad] + 1, a)
            fallback = False
        same = pform[c] == pform[p]
        tc = tanimoto(fp[p], fp[c])
        win = np.setdiff1d(np.arange(a, b), [p])
        wsame = (pform[win] == pform[p]).mean() if n_win > 0 else np.nan
        wtc = tanimoto(fp[p], fp[win]) if n_win > 0 else np.zeros(0)
        recs.append({"n_win": n_win, "fallback": fallback, "n_unique": len(np.unique(c)),
                     "frac_same_formula": float(same.mean()), "frac_tc07": float((tc >= 0.7).mean()),
                     "frac_tc0507": float(((tc >= 0.5) & (tc < 0.7)).mean()), "mean_tc": float(tc.mean()),
                     "max_tc_drawn": float(tc.max()),
                     "win_frac_same_formula": float(wsame), "win_max_tc": float(wtc.max()) if n_win > 0 else np.nan,
                     "win_n_tc07": int((wtc >= 0.7).sum())})
    d = pd.DataFrame(recs)
    nw = d["n_win"]
    res = {
        "rule": "p008_fpnet.py Data.negs: pool_v1 (train fold 構造 + COCONUT 2026-10、J 構造を除く) の ±10 ppm 窓から 63 本を一様・復元抽出。"
                "in-batch 負例なし・PubChem なし・Tanimoto や式による選別なし。val の hardneg-top1 も同じ関数",
        "n_sample_rows": N_SAMPLE, "pool_size": int(len(pool)),
        "window_others": {"frac_zero_fallback_random": float((nw == 0).mean()), "frac_1to9": float(((nw >= 1) & (nw < 10)).mean()),
                          "frac_10to62": float(((nw >= 10) & (nw < 63)).mean()), "frac_ge63": float((nw >= 63).mean()),
                          "median": float(nw.median()), "p90": float(nw.quantile(0.9))},
        "decoys_drawn": {"frac_same_formula": float(d["frac_same_formula"].mean()),
                         "frac_tc_ge07": float(d["frac_tc07"].mean()), "frac_tc_05_07": float(d["frac_tc0507"].mean()),
                         "mean_tc": float(d["mean_tc"].mean()), "median_unique_structures_of_63": float(d["n_unique"].median()),
                         "frac_rows_with_any_tc07_drawn": float((d["max_tc_drawn"] >= 0.7).mean())},
        "window_available": {"frac_same_formula_mean": float(d["win_frac_same_formula"].mean()),
                             "frac_rows_with_tc07_neighbor_in_window": float((d["win_n_tc07"] > 0).mean()),
                             "median_n_tc07_neighbors": float(d["win_n_tc07"].median())},
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(OUT / "decoy_inventory.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
