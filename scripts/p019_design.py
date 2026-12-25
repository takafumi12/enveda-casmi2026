#!/usr/bin/env python3
"""PROP-019 起案用の算術: 「PubChem だけ」の提出 (A' の候補と key が重なる PubChem 候補を除いた PubChem 上位 25 本だけを出す) の
LB = r_pc × m_pc (m_pc = PubChem だけの分子での mean rr(q)、被覆内・どこにも無い分子は構成上 0)。
T-alt と J-alt (t0) で m_pc と E[rr² | PubChem だけ] を出し、r_pc と n_public ごとの LB の SE と r_pc の区間幅を出す。
出力: experiments/evidence/p019-design/design.json
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p019_design.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.pool import truth_keyset  # noqa: E402

P = ROOT / "data/processed"
OUT = ROOT / "experiments/evidence/p019-design"
SRC = {"T-alt": (P / "p010/talt/queries.parquet", P / "p010/talt_pc/truth_pc.parquet", P / "p010/pc/talt_t0_k1cmp_v2.parquet"),
       "J-alt": (P / "p002/queries.parquet", P / "p010/truth_pc_v2/truth_pc.parquet", P / "p010/pc/t0_k1x2000_fix.parquet")}


def main():
    res = {"panels": {}}
    for pnl, (qf, tf, pf) in SRC.items():
        q = pd.read_parquet(qf).set_index("qid")
        tp = pd.read_parquet(tf).set_index("qid")
        tp = tp[tp["set"] == pnl] if "set" in tp and pnl == "J-alt" else tp
        po = tp.index[tp["cls"] == "pubchem_only"]
        pc = pd.read_parquet(pf)
        if "k1" in pc:
            pc = pc[pc["k1"] == 2000]
        pc = pc[pc["qid"].isin(po)].sort_values(["qid", "r2"])
        lst = pc.groupby("qid")["key"].apply(list).to_dict()
        rr = []
        for u in po:
            tk = truth_keyset(q.loc[u, "truth_smiles"])
            r = next((i + 1 for i, k in enumerate(lst.get(u, [])[:25]) if k in tk), 0)
            rr.append(1.0 / r if r else 0.0)
        rr = np.array(rr)
        n_all = int(len(tp))
        res["panels"][pnl] = {"n_mol": n_all, "n_pubchem_only": int(len(po)), "r_pc": round(len(po) / n_all, 4),
                              "m_pc": round(float(rr.mean()), 4), "e_rr2": round(float((rr ** 2).mean()), 4),
                              "lb_pc_expected": round(float(rr.sum() / n_all), 4),
                              "frac_q1": round(float((rr == 1).mean()), 4), "frac_in_top25": round(float((rr > 0).mean()), 4)}
    m = res["panels"]["T-alt"]["m_pc"]
    e2 = res["panels"]["T-alt"]["e_rr2"]
    grid = {}
    for r in (0.03, 0.07, 0.10, 0.15, 0.22):
        for n in (100, 130, 200, 400):
            mu = r * m
            se = np.sqrt((r * e2 - mu ** 2) / n)
            grid[f"r{r}_n{n}"] = {"lb_pc": round(mu, 4), "se": round(float(se), 4), "r_halfwidth95": round(float(1.96 * se / m), 3)}
    res["grid_talt_m"] = grid
    res["threshold"] = {"r_pc": 0.15, "lb_pc_at_talt_m": round(0.15 * m, 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "design.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
