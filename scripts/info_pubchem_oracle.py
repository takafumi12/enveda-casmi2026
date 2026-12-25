#!/usr/bin/env python3
"""検査 c (info、PROP なし): PubChem 差し込みの上限を T-alt (fold 4 の J-alt 型 1,500 分子) で算術で出す。J は見ない。

基準線 = A' 決定的 run1 の 5 本平均 (PROP-016 gate 0 と同じ順位表 p016/base_talt)、PubChem の候補 = PROP-010 の 2 段の表 (K1 = 2,000、
A' と key 重複除去済み、上位 100 本、FPNet の r2 順)。各 arm の rr を分子ごとに出し、基準線との paired 差 (bootstrap CI)。
  arm      : PROP-016 の固定枠 (K=3・間隔 2・5 本、位置 4,6,8,10,12) — gate 0 の再現
  U1-n5    : 分子ごとに最良の混ぜ方 (A' と PubChem の各々の順序は保ったまま、正解が最も上に来る混ぜ方)、PubChem は上位 5 本まで
             → rr = max(1/r_A', 1/q) (q ≤ 5 = PubChem 内の正解の順位)
  U1-n100  : 同じ、PubChem は上位 100 本まで (q ≤ 25 が効く)
  U2-list  : 固定枠のまま、PubChem 内の並べ方が完全 (上位 100 本の表に正解があれば PubChem 内 1 位 = 位置 4)
  U2-window: 同じ、窓に正解があれば (前段 K1 で落ちた分も含め) PubChem 内 1 位 (= truth_pc の pubchem_only 全部)
  U12-list / U12-window: 並べ方が完全 + 最良の混ぜ方 (= PubChem の正解は 1 位)
出力: experiments/evidence/info-pubchem-oracle/oracle.json
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/info_pubchem_oracle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p016_gate0 import base_lists, boot, merge_rank, rr, truth_rank  # noqa: E402

from casmi.pool import truth_keyset  # noqa: E402

P = ROOT / "data/processed"
OUT = ROOT / "experiments/evidence/info-pubchem-oracle"
K, S, N = 3, 2, 5


def main():
    rng = np.random.default_rng(0)
    tq = pd.read_parquet(P / "p010/talt/queries.parquet").set_index("qid")
    ttk = {u: truth_keyset(x) for u, x in tq["truth_smiles"].items()}
    ids = sorted(ttk)
    tp = pd.read_parquet(P / "p010/talt_pc/truth_pc.parquet").set_index("qid")
    tcov = tp["base_cov"].reindex(ids).astype(bool).to_numpy()
    po = tp["cls"].reindex(ids).eq("pubchem_only").to_numpy()
    TL = base_lists(P / "p016/base_talt", "t0")
    tr = np.where(tcov, truth_rank(TL, ttk).to_numpy(), 0)
    alist = TL.sort_values(["qid", "pos"]).groupby("qid")["key"].apply(list).to_dict()
    pc = pd.read_parquet(P / "p010/pc/talt_t0_k1cmp_v2.parquet", columns=["qid", "k1", "key", "r2"])
    pc = pc[pc["k1"] == 2000].sort_values(["qid", "r2"])
    blist = pc.groupby("qid")["key"].apply(list).to_dict()
    q = np.array([next((i + 1 for i, k in enumerate(blist.get(u, [])) if k in ttk[u]), 0) for u in ids])
    assert not ((q > 0) & tcov).any(), "被覆内の分子の正解が PubChem の表にある (A' と重複除去されていない)"
    assert ((q > 0) <= po).all(), "pubchem_only でない分子の正解が PubChem の表にある"
    in_list = q > 0
    base = rr(tr)

    def fixed_with(bl_of):
        return rr(np.array([merge_rank(alist.get(u, []), bl_of(u), ttk[u], K, S, N) for u in ids]))

    def perfect(u):  # PubChem 内の並べ方が完全: 正解 (どこかにあれば) を先頭へ
        b = blist.get(u, [])
        t = [k for k in b if k in ttk[u]]
        return t[:1] + [k for k in b if k not in ttk[u]] if t else b

    def perfect_window(u):  # 窓に正解があれば (表に無くても) 先頭へ
        b = perfect(u)
        if po[ids.index(u)] and not any(k in ttk[u] for k in b):
            return [next(iter(ttk[u]))] + b
        return b

    qq = q.astype(float)
    arms = {
        "arm": fixed_with(lambda u: blist.get(u, [])),
        "U1-n5": np.maximum(base, np.where((q >= 1) & (q <= N), 1.0 / np.maximum(qq, 1), 0.0)),
        "U1-n100": np.maximum(base, rr(q)),
        "U2-list": fixed_with(perfect),
        "U2-window": fixed_with(perfect_window),
        "U12-list": np.maximum(base, in_list.astype(float)),
        "U12-window": np.maximum(base, po.astype(float)),
    }
    res = {"panel": "T-alt", "n_mol": len(ids), "base_mrr": float(base.mean()), "shape": {"K": K, "s": S, "n": N},
           "n_covered": int(tcov.sum()), "n_pubchem_only": int(po.sum()), "n_truth_in_list100": int(in_list.sum()),
           "truth_q_in_list": {"le1": int((q == 1).sum()), "le5": int(((q >= 1) & (q <= 5)).sum()),
                               "le25": int(((q >= 1) & (q <= 25)).sum()), "le100": int(in_list.sum())},
           "arms": {}}
    for name, x in arms.items():
        d = x - base
        res["arms"][name] = {"mrr": round(float(x.mean()), 4), "delta": round(float(d.mean()), 4),
                             "delta_ci": [round(v, 4) for v in boot(d, rng)],
                             "gain": round(float(d[~tcov].sum() / len(d)), 4), "dilution": round(float(d[tcov].sum() / len(d)), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "oracle.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
