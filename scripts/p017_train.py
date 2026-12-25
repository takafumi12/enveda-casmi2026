#!/usr/bin/env python3
"""PROP-017 R1 の PubChem 専用 ranker を学習 fold 0-3 の表だけで学習する (seed 0-4、T-alt も J も見ない)。
gate を飛ばしたので (通過確率 0.59 < 0.8)、T-alt の R1 の値は出さない。設定は scripts/p017_r1.py の train_ranker と同じ。
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p017_train.py --m 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p017_feat import pc_features  # noqa: E402
from p017_r1 import EV, MD, SEEDS, train_ranker  # noqa: E402

D = ROOT / "data/processed/p017/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    a = ap.parse_args()
    feats = json.load(open(EV / "features.json"))["frozen"]["pc"]
    tr = pc_features(pd.read_parquet(D / "train_pc.parquet"))
    tr = tr[tr["r2"] <= a.m]
    assert tr["is_truth"].any(), "学習 fold の表に正解が無い"
    MD.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        bst = train_ranker(tr, feats, s, a.threads)
        bst.save_model(str(MD / f"r1_m{a.m}_s{s}.txt"))
        imp = dict(zip(feats, bst.feature_importance("gain").round(1)))
        print(f"seed {s}: 木 {bst.num_trees()} / gain {imp}", flush=True)
    print(f"学習 分子 {tr['qid'].nunique():,} / 正解を含む分子 {tr.groupby('qid')['is_truth'].any().sum():,} / 行 {len(tr):,}")


if __name__ == "__main__":
    main()
