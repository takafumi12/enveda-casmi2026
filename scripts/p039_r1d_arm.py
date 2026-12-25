#!/usr/bin/env python3
"""PROP-039 受け手 C1 の J 用の順位表: F100+R1 (PROP-020 judge_f100r1) と同じ固定枠に、R1d (R1 + D の特徴、scripts/p039_r1d.py) の
score 平均の順で PubChem 5 本を差し込む。A' 側 = F100×2 の 5 本平均 (base_f100_ap_bag)。差し込みは p017_build_arm.build_one をそのまま使う。
入力: data/processed/p039/r1d_j/{jt0,jt101,jt102}_pc.parquet (p020/r1data の表 + d2 列、scripts/p039_r1d.py build)
出力: data/processed/p039/judge_r1d/s_all/<抽出>/cands_s0.parquet・pubchem_keys_union.parquet (採点はしない)
  P017_OUT=data/processed/p020/r1data P017_BASE=data/processed/p020/base_f100_ap_bag scripts/run_limited.sh --cores 8 \
      .venv/bin/python scripts/p039_r1d_arm.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
assert os.environ.get("P017_OUT") and os.environ.get("P017_BASE"), "P017_OUT・P017_BASE (F100+R1 の表と A' 側の順位表) が要る"
from p017_build_arm import EXS, build_one  # noqa: E402
from p017_feat import pc_features  # noqa: E402
from casmi.pubchem_rank import D2_FEATS, d2_features  # noqa: E402

P = ROOT / "data/processed"
OUT = P / "p039/judge_r1d"


def main():
    import lightgbm as lgb

    meta = json.load(open(P / "p039/r1d/r1d_m50_meta.json"))
    feats = meta["features"]
    assert feats[-3:] == D2_FEATS
    models = [lgb.Booster(model_file=str(P / f"p039/r1d/r1d_m50_s{s}.txt")) for s in range(5)]
    keys = set()
    for p in ("p016/judge/pubchem_keys.parquet", "p017/judge/pubchem_keys.parquet", "p020/judge_f100r1/pubchem_keys.parquet"):
        keys |= set(pd.read_parquet(P / p)["key"])
    for ex, dn in EXS.items():
        pc = d2_features(pc_features(pd.read_parquet(P / "p039/r1d_j" / f"{dn}_pc.parquet")))
        pc = pc[pc["r2"] <= 50].copy()
        sc = np.mean([m.predict(pc[feats].to_numpy(np.float32), num_threads=4) for m in models], 0)
        o = pc.assign(sc=sc).sort_values(["qid", "sc", "r2"], ascending=[True, False, True])
        arm = build_one(ex, o.groupby("qid")["key"].apply(list).to_dict())
        d = OUT / "s_all" / ex
        d.mkdir(parents=True, exist_ok=True)
        arm.to_parquet(d / "cands_s0.parquet", index=False)
        keys |= set(arm.loc[arm["source"] == "pubchem", "key"])
        print(ex, f"分子 {arm['qid'].nunique():,} / PubChem 行 {int((arm['source'] == 'pubchem').sum()):,}", flush=True)
    pd.DataFrame({"key": sorted(keys)}).to_parquet(OUT / "pubchem_keys_union.parquet", index=False)
    print("DONE p039 r1d arm")


if __name__ == "__main__":
    main()
