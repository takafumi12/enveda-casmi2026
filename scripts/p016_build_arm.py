#!/usr/bin/env python3
"""PROP-016 本判定の順位表: 基準線 (A' 決定的 run1 の seed 0-4 の score 平均) と arm (上限つき固定枠) を抽出ごとに書き出す。

arm = 基準線の上位 K 件はそのまま、位置 K+1, K+1+s, … (n 本) に PubChem の候補 (PROP-010 の 2 段の表、FPNet の r2 順、
A' の候補と metric key で重複除去済み) を置き、残りの位置に基準線の K+1 位以降を詰める (scripts/p016_gate0.py の merge と同じ規則。
基準線の候補が足りない分子では PubChem の候補が前に詰まる = 端の分子)。25 位より後ろも基準線の残りを順に付ける。
出力: <out>/{base,arm}/<抽出>/cands_s0.parquet (qid / key / pos / source)、<out>/edge.json (端の分子の数)
  .venv/bin/python scripts/p016_build_arm.py --K 3 --s 2 --n 5 --out data/processed/p016/judge
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p016_gate0 import MAX_RANK, slots  # noqa: E402

P = ROOT / "data/processed"
PC = {"t0": P / "p010/pc/t0_k1x2000_fix.parquet", "t101": P / "p010/pc/t101_k1x2000.parquet", "t102": P / "p010/pc/t102_k1x2000.parquet"}
SETS = {"t0": ["J-alt", "J-np", "J-c1"], "t101": ["J-alt"], "t102": ["J-alt"]}


def base_table(ex: str, qids: set) -> pd.DataFrame:
    cs = [pd.read_parquet(P / "p016/base_j" / ex / f"cands_s{s}.parquet") for s in range(5)]
    allc = pd.concat(cs)
    allc = allc[allc["qid"].isin(qids)]
    real = allc[allc["pos"] > 0]
    assert (real.groupby(["qid", "key"]).size() == 5).all(), "seed 間で候補が揃っていない"
    m = real.groupby(["qid", "key"], sort=False).agg(s=("s", "mean"), source=("source", "first")).reset_index()
    m = m.sort_values(["qid", "s", "key"], ascending=[True, False, True])
    m["pos"] = m.groupby("qid").cumcount() + 1
    empty = sorted(qids - set(m["qid"]))
    ph = pd.DataFrame({"qid": empty, "key": None, "pos": 0, "source": "train_folds"})
    return pd.concat([m[["qid", "key", "pos", "source"]], ph], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--s", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = pd.read_parquet(P / "p002/queries.parquet")
    sl = slots(a.K, a.s, a.n)
    edge = {}
    for ex, sets in SETS.items():
        qids = set(q.loc[q["set"].isin(sets), "qid"])
        b = base_table(ex, qids)
        pc = pd.read_parquet(PC[ex], columns=["qid", "key", "r2"])
        pc = pc[pc["qid"].isin(qids)].sort_values(["qid", "r2"])
        blist = pc.groupby("qid")["key"].apply(list).to_dict()
        rows, n_edge = [], 0
        for u, d in b.groupby("qid", sort=True):
            ak = d.loc[d["pos"] > 0].sort_values("pos")
            akeys, asrc = ak["key"].tolist(), dict(zip(ak["key"], ak["source"]))
            bk = [k for k in blist.get(u, []) if k not in asrc][:a.n]
            nb = min(a.n, len(bk))
            n_edge += int(len(akeys) < a.K + len(sl) or len(bk) < len(sl))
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
        for name, t in (("base", b), ("arm", arm)):
            d = Path(a.out) / name / ex
            d.mkdir(parents=True, exist_ok=True)
            t.to_parquet(d / "cands_s0.parquet", index=False)
        edge[ex] = n_edge
        print(ex, f"分子 {arm['qid'].nunique():,} / PubChem 行 {int((arm['source'] == 'pubchem').sum()):,} / 端の分子 {n_edge}", flush=True)
    json.dump({"K": a.K, "s": a.s, "n": a.n, "slots": sl, "edge": edge}, open(Path(a.out) / "edge.json", "w"), indent=1)


if __name__ == "__main__":
    main()
