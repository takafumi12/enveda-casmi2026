#!/usr/bin/env python3
"""PROP-008 ①: A の analog 上位 N_ANALOG 行に何構造・どの装置が入っているか (prvsiyan は 1 構造 1 代表・装置一致・200 構造)。

入力: data/processed/p002/analog.parquet (qid,row,ref_row,...) / queries.parquet / data/raw/train.parquet (inchikey14, instrument_type)
出力: experiments/evidence/p008-diff/analog_census.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
a = pd.read_parquet(ROOT / "data/processed/p002/analog.parquet")
q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
tr = pq.read_table(ROOT / "data/raw/train.parquet", columns=["inchikey14", "instrument_type"]).to_pandas()
assert len(a) > 0 and len(tr) > 1_000_000
rr = a["ref_row"].to_numpy()
a["ik"] = tr["inchikey14"].to_numpy()[rr]
a["tims"] = tr["instrument_type"].astype(str).str.lower().str.contains("timstof").to_numpy()[rr]
per_spec = a.groupby(["qid", "row"]).agg(n_rows=("ik", "size"), n_struct=("ik", "nunique"), tims_frac=("tims", "mean"))
per_mol = a.groupby("qid").agg(n_struct_mol=("ik", "nunique"))
s = per_spec.reset_index().merge(q[["qid", "set"]], on="qid")
m = per_mol.reset_index().merge(q[["qid", "set"]], on="qid")
out = {}
for k, g in s.groupby("set"):
    gm = m[m["set"] == k]
    out[k] = {"n_spectra": int(len(g)), "rows_median": float(g["n_rows"].median()),
              "struct_per_spectrum_median": float(g["n_struct"].median()),
              "struct_per_spectrum_mean": round(float(g["n_struct"].mean()), 2),
              "struct_per_molecule_median": float(gm["n_struct_mol"].median()),
              "timstof_frac_mean": round(float(g["tims_frac"].mean()), 3),
              "timstof_frac_median": round(float(g["tims_frac"].median()), 3)}
d = ROOT / "experiments/evidence/p008-diff"
d.mkdir(parents=True, exist_ok=True)
json.dump(out, open(d / "analog_census.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1))
