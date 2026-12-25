#!/usr/bin/env python3
"""PROP-009: strata_v1 の層の表を抽出ごとに作る (t0 で 3 分位の境界を決め、t101 / t102 にも同じ境界を使う)。
出力: data/processed/strata/strata_v1_{t0,t101,t102}.parquet / strata_v1_edges.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.strata import build_strata_v1  # noqa: E402

OUT = ROOT / "data/processed/strata"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s0, edges = build_strata_v1(ROOT, "t0")
    s0.to_parquet(OUT / "strata_v1_t0.parquet")
    for t in ("t101", "t102"):
        s, _ = build_strata_v1(ROOT, t, edges=json.loads(json.dumps(edges)))
        s.to_parquet(OUT / f"strata_v1_{t}.parquet")
        same = (s[["n_spectra"]] == s0.loc[s.index, ["n_spectra"]]).mean().iloc[0]
        print(t, len(s), f"n_spectra の層が t0 と同じ分子 {same:.3f}")
    json.dump(edges, open(OUT / "strata_v1_edges.json", "w"), indent=1)
    print("edges", edges)


if __name__ == "__main__":
    main()
