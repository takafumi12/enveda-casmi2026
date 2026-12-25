#!/usr/bin/env python3
"""PROP-017 本判定の R1 の順位表: R0 (PROP-016 の arm = p016/judge/arm) と同じ固定枠 (K=3・間隔 2・5 本) に、PubChem の上位 m 本を
PubChem 専用 ranker の score 順に並べた 5 本を差し込む。差し込み規則は scripts/p016_build_arm.py と同じ (A' が尽きたら PubChem が前に詰まる)。

ranker = 学習 fold 0-3 で学習した seed 0-4 (scripts/p017_r1.py と同じ設定、data/processed/p017/ranker/r1_m{m}_s{seed}.txt)。
  --seed all → 5 本の score 平均 (判定 arm)、--seed k → 1 本 (床の測定用)。
出力: <out>/<seed名>/<抽出>/cands_s0.parquet (qid / key / pos / source)、<out>/pubchem_keys.parquet (R0 と R1 の差し込み key ∪ p016 の key)
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p017_build_arm.py --m 50 --out data/processed/p017/judge
"""
from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p016_gate0 import MAX_RANK, slots  # noqa: E402
from p017_feat import pc_features  # noqa: E402

P = ROOT / "data/processed"
D = Path(os.environ.get("P017_OUT", P / "p017/data"))
BASE = Path(os.environ.get("P017_BASE", P / "p016/judge/base"))  # PROP-020 F100+R1: A' 側の順位表を F100×2 の 5 本平均に
EV = ROOT / "experiments/evidence/p017-g0"
EXS = {"t0": "jt0", "t101": "jt101", "t102": "jt102"}


def build_one(ex: str, order: dict, K=3, s=2, n=5) -> pd.DataFrame:
    b = pd.read_parquet(BASE / ex / "cands_s0.parquet")
    sl = slots(K, s, n)
    rows = []
    for u, d in b.groupby("qid", sort=True):
        ak = d.loc[d["pos"] > 0].sort_values("pos")
        akeys, asrc = ak["key"].tolist(), dict(zip(ak["key"], ak["source"]))
        bk = [k for k in order.get(u, []) if k not in asrc][:n]
        nb = min(n, len(bk))
        out, ai, bi = [], 0, 0
        for pos in range(1, MAX_RANK + 1):
            if pos in sl and bi < nb:
                out.append((bk[bi], "pubchem")); bi += 1
            elif ai < len(akeys):
                out.append((akeys[ai], asrc[akeys[ai]])); ai += 1
            elif bi < nb:
                out.append((bk[bi], "pubchem")); bi += 1
        out += [(k, asrc[k]) for k in akeys[ai:]]
        out += [(k, "pubchem") for k in bk[bi:nb]]
        if not out:
            rows.append({"qid": u, "key": None, "pos": 0, "source": "train_folds"})
        for i, (k, sname) in enumerate(out):
            rows.append({"qid": u, "key": k, "pos": i + 1, "source": sname})
    arm = pd.DataFrame(rows)
    assert not arm[arm["pos"] > 0].duplicated(["qid", "key"]).any(), "arm の候補に重複"
    return arm


def main():
    import lightgbm as lgb

    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--seeds", default="all,0,1,2,3,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--identity", action="store_true", help="ranker の代わりに r2 の順 (= R0 と一致するはず)")
    a = ap.parse_args()
    feats = json.load(open(EV / "features.json"))["frozen"]["pc"]
    models = [lgb.Booster(model_file=str(P / f"p017/ranker/r1_m{a.m}_s{s}.txt")) for s in range(5)]
    out = Path(a.out)
    keys = set(pd.read_parquet(P / "p016/judge/pubchem_keys.parquet")["key"]) | (
        set(pd.read_parquet(P / "p017/judge/pubchem_keys.parquet")["key"]) if os.environ.get("P017_OUT") else set())
    names = ["identity"] if a.identity else a.seeds.split(",")
    for ex, dn in EXS.items():
        pc = pc_features(pd.read_parquet(D / f"{dn}_pc.parquet"))
        pc = pc[pc["r2"] <= a.m].copy()
        X = pc[feats].to_numpy(np.float32)
        sc = {str(s): m.predict(X, num_threads=4) for s, m in enumerate(models)}
        sc["all"] = np.mean([sc[str(s)] for s in range(5)], 0)
        for nm in names:
            if nm == "identity":
                o = pc.sort_values(["qid", "r2"])
            else:
                o = pc.assign(sc=sc[nm]).sort_values(["qid", "sc", "r2"], ascending=[True, False, True])
            order = o.groupby("qid")["key"].apply(list).to_dict()
            arm = build_one(ex, order)
            d = out / f"s_{nm}" / ex
            d.mkdir(parents=True, exist_ok=True)
            arm.to_parquet(d / "cands_s0.parquet", index=False)
            keys |= set(arm.loc[arm["source"] == "pubchem", "key"])
            print(ex, nm, f"分子 {arm['qid'].nunique():,} / PubChem 行 {int((arm['source'] == 'pubchem').sum()):,}", flush=True)
    pd.DataFrame({"key": sorted(keys)}).to_parquet(out / "pubchem_keys.parquet", index=False)


if __name__ == "__main__":
    main()
