"""PROP-067 (p067-prep-deviation): MAGMa の木が付かなかった spectrum の内訳 (層・ライブラリ・装置・NP・分子量・peak 数・CE)。.venv_fwd (h5py)。
出力: experiments/evidence/p067-data/tree_cover.json
実行: scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p067_tree_cover.py
"""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data/processed/p067/work/data/spec_datasets/p067"
with h5py.File(DS / "magma_outputs/magma_tree_with_inten.hdf5", "r") as h5:
    have = {k.rsplit("_collision", 1)[0] for k in h5.keys()}
sel = pd.read_parquet(ROOT / "data/processed/p067/sel.parquet")
meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "num_peaks"])
sel = sel.merge(meta, on="row", how="left")
sel["tree"] = ("tr" + sel.row.astype(str)).isin(have)
sel["mass_bin"] = pd.cut(sel.precursor_mz, [0, 200, 300, 400, 500, 700, 5000])
sel["peak_bin"] = pd.cut(sel.num_peaks, [0, 5, 10, 20, 50, 100, 1e6])
sel["ce_bin"] = pd.cut(sel.ce1, [0, 10, 20, 30, 40, 60, 1000])
out = {}
for layer, g in sel.groupby("layer"):
    o = {"n": int(len(g)), "tree_frac": round(float(g.tree.mean()), 4), "no_tree": int((~g.tree).sum())}
    for col in ["ingest_lib", "instr_tok", "np", "mass_bin", "peak_bin", "ce_bin"]:
        t = g.groupby(col, observed=True).tree.agg(["size", "mean"])
        o[col] = {str(k): {"n": int(r["size"]), "tree_frac": round(float(r["mean"]), 4)} for k, r in t.iterrows()}
    out[layer] = o
(ROOT / "experiments/evidence/p067-data/tree_cover.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
