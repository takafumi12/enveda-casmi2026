#!/usr/bin/env python3
"""PROP-025 gate 1 の後処理 (考察レビュー R-2 R5・R6): J-alt の分子を「正解の metric key が FPNet の decoy pool に残っている
(j_group = -1 で J の key を持つ 1,138 構造) / いない」に分けた H − C' (last) と、val_bce の H vs C' の比較。
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p025_g1_jkey.py
出力: experiments/evidence/p025-g1/jkey_split.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.evalv2 import boot_ci  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

E = ROOT / "experiments/evidence/p025-g1"
pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "j_group"])
in_pool = set(pool.loc[pool["j_group"] == -1, "key"])
q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
m = pd.read_parquet(E / "per_molecule.parquet")
rng = np.random.default_rng(0)
res = {"n_pool_keys_j_group_m1": len(in_pool)}
for s in ["J-alt", "J-np", "J-c1"]:
    d = m[m["set"] == s].set_index("qid")
    flag = pd.Series([bool(truth_keyset(q.at[u, "truth_smiles"]) & in_pool) for u in d.index], index=d.index)
    out = {}
    for lab, mask in (("truth_in_decoy_pool", flag), ("not_in_pool", ~flag)):
        for c in ("C7_last", "C17_last"):
            x = (d.loc[mask, "H7_last"] - d.loc[mask, c]).to_numpy()
            out.setdefault(lab, {"n": int(mask.sum())})[f"H7-{c}"] = {"d": round(float(x.mean()), 4) if len(x) else None,
                                                                        "ci95": [round(v, 4) for v in boot_ci(x, rng)] if len(x) > 1 else None}
    res[s] = out
# val_bce: H と C' (同 view) の差を step ごとに
G = ROOT / "data/processed/p025/g1/fpnet"
for v in ["single", "merged"]:
    h = {x["step"]: x["val_bce"] for x in json.load(open(G / f"fp_{v}_h0_g1H7.json"))["hist"]}
    c = {x["step"]: x["val_bce"] for x in json.load(open(G / f"fp_{v}_h0_g1C7.json"))["hist"]}
    c17 = {x["step"]: x["val_bce"] for x in json.load(open(G / f"fp_{v}_h0_g1C17.json"))["hist"]}
    st = sorted(set(h) & set(c))
    res[f"val_bce_{v}"] = {"H7-C7_mean_after_20k": round(float(np.mean([h[k] - c[k] for k in st if k >= 20000])), 5),
                           "C17-C7_mean_after_20k": round(float(np.mean([c17[k] - c[k] for k in st if k >= 20000])), 5),
                           "last": {"H7": round(h[st[-1]], 4), "C7": round(c[st[-1]], 4), "C17": round(c17[st[-1]], 4)}}
json.dump(res, open(E / "jkey_split.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
