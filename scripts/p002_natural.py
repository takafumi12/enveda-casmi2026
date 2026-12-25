#!/usr/bin/env python3
"""PROP-002 追加分析: 自然被覆モード (LB 0.254 との乖離の説明)。

panel は J 構造を pool に強制挿入している (§2.2)。test では「学習 fold ∪ COCONUT」に無い正解は pool 外 = 0 点になる。
- 自然被覆モード: 正解が学習 fold ∪ COCONUT に自然に入っていない分子は rr = 0、入っている分子は A v2 seed 0-2 の rr のまま。
  入っている分子の候補集合には強制挿入 (j_group ≥ 0 の行) が混ざっていないことを確認する (混ざっていれば順位が変わりうる)
- 内訳: 自然被覆外のうち PubChem (診断 tier) にある = PubChem 候補を足せば届く分 / どこにも無い = class 3 相当
- 楽観上限: PubChem にある分子を、被覆内の mrr_given_c (自然被覆内の平均 rr) で取れたとした MRR
出力: experiments/evidence/p002-natural/natural_coverage.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P002 = ROOT / "data/processed/p002"
CEIL = ROOT / "experiments/evidence/p002-ceiling/ceiling_molecules.parquet"
PANELS = ["J-np", "J-alt", "J-e180", "J-c1"]
RNG = np.random.default_rng(20261008)


def boot(x):
    m = x[RNG.integers(0, len(x), (2000, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    ceil = pd.read_parquet(CEIL)
    ceil.index = ceil["panel"] + ":" + ceil["molecule_id"]
    cand = pd.read_parquet(P002 / "cand.parquet", columns=["qid", "pidx"])
    jg = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "j_group"])
    cand["forced"] = jg["j_group"].to_numpy()[cand["pidx"].to_numpy()] >= 0
    forced_q = set(cand.loc[cand["forced"], "qid"])
    res = {}
    for p in PANELS:
        all_q = q.index[q["set"] == p]
        nat = ceil["in_natural"].reindex(all_q).astype(bool).to_numpy()
        pc = ceil["in_pubchem"].reindex(all_q).astype(bool).to_numpy()
        rr = []
        for s in (0, 1, 2):
            r = pd.read_parquet(P002 / "ranker" / f"ranks_s{s}.parquet")["rank_full"].reindex(all_q).fillna(0).to_numpy()
            rr.append(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0.0))
        rr = np.array(rr)                      # [seed, mol]
        forced_in_covered = int(sum(1 for u, n in zip(all_q, nat) if n and u in forced_q))
        nat_rr = rr * nat[None, :]
        given_c = rr[:, nat].mean(1)           # 自然被覆内の平均 rr (seed 別)
        opt = nat_rr + (~nat & pc)[None, :] * given_c[:, None]
        res[p] = {
            "n_mol": int(len(all_q)),
            "forced_mrr25_seeds": [float(x) for x in rr.mean(1)],
            "natural_coverage": float(nat.mean()),
            "natural_out_pubchem": float((~nat & pc).mean()),
            "natural_out_nowhere": float((~nat & ~pc).mean()),
            "natural_mrr25_seeds": [float(x) for x in nat_rr.mean(1)],
            "natural_mrr25_ci_seed0": boot(nat_rr[0]),
            "mrr_given_natural_seeds": [float(x) for x in given_c],
            "optimistic_with_pubchem_seeds": [float(x) for x in opt.mean(1)],
            "covered_molecules_with_forced_candidates": forced_in_covered,
        }
    out = ROOT / "experiments/evidence/p002-natural"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "natural_coverage.json", "w"), ensure_ascii=False, indent=1)
    for p, v in res.items():
        print(p, json.dumps({k: (round(x, 4) if isinstance(x, float) else [round(y, 4) for y in x] if isinstance(x, list) else x)
                             for k, x in v.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
