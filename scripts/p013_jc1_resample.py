#!/usr/bin/env python3
"""PROP-013 §2.3 S: J-c1 の未見の抽出 (t101 / t102)。scripts/p005_resample.py (J-alt) と同じ作り方を J-c1 に当てる。

構造・query lib・qid は split_v2 の J-c1 と同じで、分子あたりの spectrum の本数 k と選び方だけを seed で変える。
適格 spectrum は J-c1 (timsTOF の query) の規則 (make_split の q_ok): test の 10 adduct・|ppm| ≤ 10・label 衝突でない・
base peak ≥ 1000・excluded_rows を除く。参照 (jc1_reference) は p002_spectral が set = "J-c1" から付ける (変えない)。
出力: data/processed/p013/jc1_rs{seed}/queries.parquet・query_spectra.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_split import TEST_ADDUCTS  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    out = ROOT / f"data/processed/p013/jc1_rs{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    q = q[q["set"] == "J-c1"].sort_values("qid").reset_index(drop=True)
    rows = pd.read_parquet(SPLIT / "rows.parquet")
    ex = set(pd.read_parquet(SPLIT / "excluded_rows.parquet")["row"])
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "precursor_error_ppm", "base_peak_intensity"])
    r = rows[rows["group_id"].isin(q["group_id"])].merge(meta, on="row")
    ok = (r["adduct"].isin(TEST_ADDUCTS) & (r["precursor_error_ppm"].abs() <= 10.0) & ~r["label_conflict"]
          & ~r["row"].isin(ex) & (r["base_peak_intensity"].fillna(0) >= 1000.0))
    by = {k: v for k, v in r[ok].groupby(["group_id", "ingest_lib"])}
    ks = np.clip(np.rint(rng.lognormal(np.log(3.0), 0.668, len(q))).astype(int), 1, 16)
    spec = []
    for (_, m), k in zip(q.iterrows(), ks):
        cand = by[(m["group_id"], m["query_lib"])].sort_values("row")
        assert len(cand) > 0, f"{m['qid']}: 適格 spectrum が無い"
        take = cand.iloc[np.sort(rng.choice(len(cand), min(int(k), len(cand)), replace=False))]
        spec.extend({"qid": m["qid"], "row": int(x)} for x in take["row"])
    qs = pd.DataFrame(spec)
    assert not qs["row"].isin(ex).any()
    q = q.assign(n_spectra=q["qid"].map(qs.groupby("qid").size()))
    q.to_parquet(out / "queries.parquet", index=False)
    qs.to_parquet(out / "query_spectra.parquet", index=False)
    orig = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    orig = orig[orig["qid"].isin(q["qid"])]
    same = len(set(map(tuple, qs.values)) & set(map(tuple, orig.values))) / len(qs)
    print(f"{out}: 分子 {len(q)} / spectrum {len(qs)} (平均 {len(qs) / len(q):.2f})、元の抽出と同じ (qid,row) の割合 {same:.3f}")


if __name__ == "__main__":
    main()
