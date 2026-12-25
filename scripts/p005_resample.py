#!/usr/bin/env python3
"""PROP-005 ノイズ床: J-alt の「分子あたり spectrum の抽出」を別 seed で引き直した query 表を作る。

split_v2 の panel と同じ規則 (make_split.make_molecules): 分子 = (構造, query lib)、適格 spectrum = test の 10 adduct・
|precursor_error_ppm| ≤ 10・label 衝突でない (非 timsTOF なので base peak 条件なし)、k ~ lognormal(中央 3, σ 0.668) ≤ 16。
構造・query lib は split_v2 と同じで、k と spectrum の選び方だけを seed で変える。
出力: data/processed/p005_rs{seed}/queries.parquet・query_spectra.parquet (J-alt のみ) + FPNet 重みの写し
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data/processed/splits/split_v2"
ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
           "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    out = ROOT / f"data/processed/p005_rs{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    q = q[q["set"] == "J-alt"].sort_values("qid").reset_index(drop=True)
    rows = pd.read_parquet(SPLIT / "rows.parquet")
    ex = pd.read_parquet(SPLIT / "excluded_rows.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "precursor_error_ppm", "normalized_smiles"])
    r = rows.merge(meta, on="row")
    ok = (r["adduct"].isin(ADDUCTS) & (r["precursor_error_ppm"].abs() <= 10.0) & ~r["label_conflict"]
          & ~r["row"].isin(ex["row"]))
    r = r[ok & r["group_id"].isin(q["group_id"])]
    by = {k: v for k, v in r.groupby(["group_id", "ingest_lib"])}
    ks = np.clip(np.rint(rng.lognormal(np.log(3.0), 0.668, len(q))).astype(int), 1, 16)
    spec = []
    for (_, m), k in zip(q.iterrows(), ks):
        cand = by[(m["group_id"], m["query_lib"])].sort_values("row")
        take = cand.iloc[np.sort(rng.choice(len(cand), min(int(k), len(cand)), replace=False))]
        spec.extend({"qid": m["qid"], "row": int(x)} for x in take["row"])
    qs = pd.DataFrame(spec)
    q = q.assign(n_spectra=q["qid"].map(qs.groupby("qid").size()))
    q.to_parquet(out / "queries.parquet", index=False)
    qs.to_parquet(out / "query_spectra.parquet", index=False)
    for f in ["fpnet_h0.pt", "fpnet_h1.pt", "fpnet_h0.json", "fpnet_h1.json", "metfrag_frags.pkl"]:
        shutil.copy(ROOT / "data/processed/p002" / f, out / f)
    orig = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    orig = orig[orig["qid"].isin(q["qid"])]
    same = len(set(map(tuple, qs.values)) & set(map(tuple, orig.values))) / len(qs)
    print(f"{out}: 分子 {len(q)} / spectrum {len(qs)} (平均 {len(qs) / len(q):.2f})、元の抽出と同じ (qid,row) の割合 {same:.3f}")


if __name__ == "__main__":
    main()
