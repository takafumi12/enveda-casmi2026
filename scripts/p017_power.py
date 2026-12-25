#!/usr/bin/env python3
"""PROP-017 R1 の gate 0 の通過確率 (テンプレの規則: < 0.8 なら gate を飛ばして本判定へ)。

分子ごとの差の形の代理 = T-alt の U2-list − R0 (固定枠のまま PubChem 内が完全な場合の上限と R0 の差、分子ごと)。
δ = R1 の天井 +0.026 (計算) × 取り返し率 {0.2, 0.3, 0.4} (仮定) を scripts/gate_power.py の power() に渡す。
規則 = R1 − R0 ≥ 2 × tie (0.0072) かつ CI 下端 > 0。
出力: experiments/evidence/p017-g0/power.json、u2_minus_r0.parquet
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p017_power.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from gate_power import power  # noqa: E402
from p016_gate0 import merge_rank, rr  # noqa: E402

D = ROOT / "data/processed/p017/data"
EV = ROOT / "experiments/evidence/p017-g0"


def main():
    tq = pd.read_parquet(D / "talt_q.parquet")
    ids = sorted(tq.index)
    ta = pd.read_parquet(D / "talt_a.parquet").sort_values(["qid", "pos"])
    alist = ta.groupby("qid")["key"].apply(list).to_dict()
    tp = pd.read_parquet(D / "talt_pc.parquet").sort_values(["qid", "r2"])
    tk = {u: set() for u in ids}
    for d in (ta, tp):
        for u, k in zip(d.loc[d["is_truth"], "qid"], d.loc[d["is_truth"], "key"]):
            tk[u].add(k)
    bl = tp.groupby("qid")["key"].apply(list).to_dict()
    perf = {u: ([k for k in b if k in tk[u]][:1] + [k for k in b if k not in tk[u]]) for u, b in bl.items()}
    r0 = rr(np.array([merge_rank(alist.get(u, []), bl.get(u, []), tk[u], 3, 2, 5) for u in ids]))
    u2 = rr(np.array([merge_rank(alist.get(u, []), perf.get(u, []), tk[u], 3, 2, 5) for u in ids]))
    d = u2 - r0
    pd.DataFrame({"qid": ids, "d": d}).to_parquet(EV / "u2_minus_r0.parquet", index=False)
    ceil = float(d.mean())
    res = {"ceiling_u2_list_minus_r0": round(ceil, 4), "rule": "Δ ≥ 0.0072 かつ CI 下端 > 0", "by_recovery": {}}
    for f in (0.2, 0.3, 0.4):
        p = power(d, ceil * f, min_diff=0.0072)
        res["by_recovery"][f] = {"delta": round(ceil * f, 4), "pass_prob": p["pass_prob"], "se": round(p["se"], 4)}
    res["false_pass_delta0"] = power(d, 0.0, min_diff=0.0072)["pass_prob"]
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / "power.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
