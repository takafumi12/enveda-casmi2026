#!/usr/bin/env python3
"""判定方式 v3 用: seed 0-4 の score (p011_rank.py が書く <cands_dir>/<抽出>/scores_s{seed}.parquet) を平均した 1 本の候補表を
<out>/<抽出>/cands_bag.parquet に書く (eval_panels の --arm <抽出>:0:<path>)。並べ方は CandExporter (= p008_export_cands と同じ規則)。

  .venv/bin/python scripts/bag_cands.py --cands data/processed/info_ablation/A_nolib_cands --out data/processed/info_ablation/bag/A_nolib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p011_common import CandExporter  # noqa: E402

PANELS = {"t0": ["J-np", "J-alt", "J-c1", "J-e180"], "t101": ["J-alt"], "t102": ["J-alt"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    ex = CandExporter()
    for e, panels in PANELS.items():
        xs = [pd.read_parquet(Path(a.cands) / e / f"scores_s{s}.parquet") for s in a.seeds.split(",")]
        base = xs[0][["qid", "pidx"]]
        for x in xs[1:]:
            assert (x["qid"].to_numpy() == base["qid"].to_numpy()).all() and (x["pidx"].to_numpy() == base["pidx"].to_numpy()).all()
        sc = np.mean([x["s"].to_numpy() for x in xs], axis=0)
        c = ex.export(base, sc, panels)
        od = Path(a.out) / e
        od.mkdir(parents=True, exist_ok=True)
        c.to_parquet(od / "cands_bag.parquet", index=False)
        print(e, f"{c['qid'].nunique():,} 分子", flush=True)


if __name__ == "__main__":
    main()
