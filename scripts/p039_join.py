#!/usr/bin/env python3
"""PROP-039: F100 の特徴表に D の特徴を結合した表を作る (p011_rank.py --feat-root の入力)。

  --mode add:     F100 の 27 特徴 + dfp_* 4 列 (X・X_perm・X_h)
  --mode replace: F100 の fp_ll 4 列を dfp_* で置き換える (Z25・Z50 = 融合 logits を p039_dfeat.py に D として渡した表)
                  学習行の fp_* が元と一致することを assert (J 以外は変わらない)
(qid, unit, pidx) の対応は F100 の表と完全一致を assert。出力 <out>/features_molecule.parquet

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p039_join.py --base data/processed/p020/f100 \
      --dfeat data/processed/p039/dfeat_X_t0.parquet --mode add --out data/processed/p039/feat/X
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FP = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--dfeat", required=True)
    ap.add_argument("--mode", required=True, choices=["add", "replace"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = pd.read_parquet(Path(a.base) / "features_molecule.parquet").sort_values(["qid", "unit", "pidx"]).reset_index(drop=True)
    d = pd.read_parquet(a.dfeat).sort_values(["qid", "unit", "pidx"]).reset_index(drop=True)
    assert len(f) == len(d) and (f[["qid", "unit", "pidx"]].values == d[["qid", "unit", "pidx"]].values).all(), "行の対応が F100 と違う"
    if a.mode == "add":
        for c in FP:
            f["d" + c] = d["d" + c].to_numpy()
        assert f["dfp_ll_mean"].notna().mean() > 0.5
    else:
        isj = f["qid"].str.startswith("J-").to_numpy()
        for c in FP:
            assert np.allclose(f.loc[~isj, c].to_numpy(), d.loc[~isj, "d" + c].to_numpy(), equal_nan=True), f"学習行の {c} が変わった"
            assert d["d" + c].notna().all()
            f[c] = d["d" + c].to_numpy()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f.to_parquet(out / "features_molecule.parquet", index=False)
    print(f"DONE join {a.mode} {out} {f.shape}")


if __name__ == "__main__":
    main()
