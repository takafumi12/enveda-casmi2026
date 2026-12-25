#!/usr/bin/env python3
"""PROP-020 の検出力の計算用: FPNet を学習し直したときの分子ごとの差の形 (A'' − A'、J-alt 自然被覆、抽出 t0、seed 0-4 の rr 平均)。

gate_power.py --mol-parquet の入力にする (FPNet の学習し直しで動く分子ごとの差の分散は、A' − A より小さい)。
出力: experiments/evidence/p020-design/floor_mol_jalt.parquet (qid / d)
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_floor_mol.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_panels import baseline_sources  # noqa: E402

from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates  # noqa: E402

P = ROOT / "data/processed"
q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
srcs, j_keys = baseline_sources()
declared = {x.name for x in srcs}
cover = coverage_keys(srcs, j_keys, "J-alt")[0]
rr = {}
for tag, root in (("a1", P / "p008/own_cands/t0"), ("a2", P / "p008/own_b_cands/t0")):
    cols = []
    for s in range(5):
        c = pd.read_parquet(root / f"cands_s{s}.parquet")
        cols.append(natural_table(q, ranks_from_candidates(c, q, "J-alt", cover, declared), cover, "J-alt")["rr"])
    rr[tag] = pd.concat(cols, axis=1).mean(axis=1)
d = (rr["a2"] - rr["a1"]).rename("d").reset_index()
out = ROOT / "experiments/evidence/p020-design"
out.mkdir(parents=True, exist_ok=True)
d.to_parquet(out / "floor_mol_jalt.parquet", index=False)
print(len(d), round(float(d["d"].mean()), 4), round(float(d["d"].std()), 4))
