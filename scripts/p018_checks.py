#!/usr/bin/env python3
"""PROP-018 R-3 の追加検査: (B4) k500 再検索の上位 100 行と既存の analog.parquet の一致、(B2) 差し替え型・足し算型の差を
query spectrum 本数 (1 / ≥ 2) で分ける (分子で先に集約する部分が効くのは ≥ 2 だけ)。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p018_checks.py --out experiments/evidence/p018-g0/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.evalv2 import boot_ci  # noqa: E402

TALT = ROOT / "data/processed/p010/talt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    res = {}
    k100 = pd.read_parquet(TALT / "analog.parquet")
    k500 = pd.read_parquet(ROOT / "data/processed/p018/talt_k500/analog.parquet")
    for d in (k100, k500):
        d["sim"] = np.maximum(d["cos"], d["cos_nl"])
    m = k100.merge(k500, on=["qid", "row", "ref_row"], suffixes=("_100", "_500"), how="left")
    res["k100_rows_present_in_k500"] = float(m["sim_500"].notna().mean())
    res["k100_vs_k500_same_pair_sim_absdiff_max"] = float((m["sim_100"] - m["sim_500"]).abs().max())
    top = k500.sort_values(["qid", "row", "sim"], ascending=[True, True, False]).groupby(["qid", "row"]).head(100)
    s100, s500 = set(zip(k100["qid"], k100["row"], k100["ref_row"])), set(zip(top["qid"], top["row"], top["ref_row"]))
    res["top100_set_overlap"] = len(s100 & s500) / len(s100)
    # 食い違う行は境界の同点か: k100 にあって k500 上位 100 に無い行の sim が、その spectrum の k500 上位 100 の最小 sim と等しいか
    mn = top.groupby(["qid", "row"])["sim"].min()
    miss = k100[[(q, r, f) not in s500 for q, r, f in zip(k100["qid"], k100["row"], k100["ref_row"])]]
    mm = miss.join(mn.rename("min500"), on=["qid", "row"])
    res["mismatch_rows"] = int(len(miss))
    res["mismatch_rows_tied_at_boundary"] = float(np.isclose(mm["sim"], mm["min500"], atol=1e-7).mean()) if len(mm) else None
    # B2: spectrum 本数別
    d = pd.read_parquet(out / "g01_per_molecule.parquet").set_index("qid")
    ns = pd.read_parquet(TALT / "queries.parquet").set_index("qid")["n_spectra"].reindex(d.index)
    for col in ["search", "search_rep", "trans", "trans_rep"]:
        res[f"by_n_spectra_{col}"] = {lab: {"n": int(m_.sum()), "d": float(d.loc[m_, col].mean()), "ci": boot_ci(d.loc[m_, col].to_numpy(), rng)}
                                      for lab, m_ in {"1": ns == 1, ">=2": ns >= 2}.items()}
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    json.dump(res, open(out / "r3_checks.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
