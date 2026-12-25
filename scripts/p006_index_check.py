#!/usr/bin/env python3
"""PROP-006 §2.1 #3: 自前の PubChem 索引と公開 pubchem-tier の突合 (同じ規則で作ったかの検査 — R7 の「規則が正しいか」とは別)。

- 行数・質量の範囲・50 Da 刻みの件数比
- 正解の membership: PROP-002 の pubchem_membership (pubchem-tier、正解質量の窓) と自前索引 (pc_in_truth_mass) の一致表
出力: --out/index_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.pubchem import IDX_DIR  # noqa: E402

WORK = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default=str(ROOT / "data/external/pubchem-tier"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = Path(os.environ.get("P006_IDX", IDX_DIR))
    mine = np.load(idx / "mass.npy", mmap_mode="r")
    tier = np.load(Path(a.tier) / "pc_mass.npy", mmap_mode="r")
    bins = np.arange(150, 1301, 50)
    hm, _ = np.histogram(mine, bins)
    ht, _ = np.histogram(tier, bins)
    res = {"n_mine": int(len(mine)), "n_tier": int(len(tier)), "ratio": len(mine) / len(tier),
           "mass_range_mine": [float(mine[0]), float(mine[-1])], "mass_range_tier": [float(tier[0]), float(tier[-1])],
           "hist": [{"lo": int(lo), "mine": int(x), "tier": int(y), "ratio": float(x / max(y, 1))}
                    for lo, x, y in zip(bins[:-1], hm, ht)],
           "meta_mine": json.load(open(idx / "meta.json"))}
    tp = pd.read_parquet(WORK / "truth_pc.parquet")
    cm = pd.read_parquet(ROOT / "data/processed/p002/pubchem_membership.parquet")
    # PROP-002 の cache は正解の代表 key (sorted の先頭) で引く
    tp["truth_key"] = [sorted(k)[0] for k in tp["truth_keys"]]
    m = tp.merge(cm[["truth_key", "in_pubchem"]], on="truth_key", how="inner")
    m = m.drop_duplicates("truth_key")
    ct = pd.crosstab(m["in_pubchem"].astype(bool), m["pc_in_truth_mass"].astype(bool))
    res["membership_vs_tier"] = {"n_structures": int(len(m)),
                                 "table (行 = tier, 列 = 自前)": {str(i): {str(j): int(ct.loc[i, j]) if (i in ct.index and j in ct.columns) else 0
                                                                       for j in (False, True)} for i in (False, True)},
                                 "agree": float((m["in_pubchem"].astype(bool) == m["pc_in_truth_mass"]).mean())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "index_check.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "hist"}, ensure_ascii=False, indent=1))
    print(pd.DataFrame(res["hist"]).to_string())


if __name__ == "__main__":
    main()
