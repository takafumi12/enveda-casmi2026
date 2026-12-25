#!/usr/bin/env python3
"""PROP-009 #2 (廃止 — R-2 R4): A v2 の層別 MRR の初版。今は eval_panels.py --strata-id で作る。

分子ごとの rr = ranker seed 0-2 × 抽出 seed の自然被覆 rr の平均 (J-alt は 3 抽出、J-np / J-c1 は t0 のみ — 再抽出していない)。
層は strata_v1 (data/processed/strata/strata_v1.parquet、t0 の抽出で固定)。採点は共通採点と同じ関数 (casmi.evalv2)。
出力: experiments/strata/p009-strata-a.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from casmi.strata import AXES, STRATA_VERSION, report  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402

CANDS = ROOT / "data/processed/p005_cands"
EXTRACTIONS = {"J-alt": ["t0", "t101", "t102"], "J-np": ["t0"], "J-c1": ["t0"]}
SEEDS = [0, 1, 2]


def arm_rr(q, cand_paths: dict, panel: str, cover, declared) -> pd.Series:
    """{(抽出, seed): 候補表} → 分子ごとの自然被覆 rr の平均。"""
    rrs, cov = [], None
    for path in cand_paths.values():
        c = pd.read_parquet(path)
        r = ranks_from_candidates(c, q, panel, cover, declared)
        t = natural_table(q, r, cover, panel)
        rrs.append(t["rr"])
        cov = t["covered"]
    return pd.concat(rrs, axis=1).mean(axis=1), cov


def main():
    # R-2 R4: 廃止。旧 strata_v1.parquet (t0 で固定した層、R-1 B1 の欠陥版) を読んで p009-strata-a.json を上書きしてしまうので停止する。
    # A v2 の層別は eval_panels.py --strata-id p002-a-ranker-v2 (experiments/evidence/p009-retro/retro_chain.sh) で作る
    raise SystemExit("p009_strata_a.py は廃止 (PROP-009 R-2 R4)。experiments/evidence/p009-retro/retro_chain.sh を使う")
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    strata = pd.read_parquet(ROOT / "data/processed/strata/strata_v1.parquet")
    srcs, jk = baseline_sources()
    declared = {s.name for s in srcs}
    out = {"id": "p009-strata-a", "arm": "A v2 (PROP-002)", "strata_version": STRATA_VERSION, "mode": "natural",
           "aggregation": "分子ごとに ranker seed 0-2 × 抽出 seed の rr を平均", "panels": {}}
    for p, exs in EXTRACTIONS.items():
        cover, _ = coverage_keys(srcs, jk, p)
        paths = {(e, s): CANDS / e / f"cands_s{s}.parquet" for e in exs for s in SEEDS}
        rr, covered = arm_rr(q, paths, p, cover, declared)
        st = strata.loc[rr.index, list(AXES)]
        rep = report(rr, st, seed=0, covered=covered)
        rep["extractions"], rep["seeds"] = exs, SEEDS
        out["panels"][p] = rep
        print(p, "n", rep["n_mol"], "MRR", round(rep["mrr"], 4))
    d = ROOT / "experiments/strata"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / "p009-strata-a.json", "w"), ensure_ascii=False, indent=1)
    # 表 (markdown、文書への転記用)
    for p, rep in out["panels"].items():
        print(f"\n### {p} (n = {rep['n_mol']}, MRR {rep['mrr']:.3f})")
        print("| 軸 | 層 | n_mol | MRR [95% CI] | 被覆率 | mrr_given_c [95% CI] |\n|---|---|---|---|---|---|")
        for ax, a in rep["axes"].items():
            for r in a["levels"]:
                if r["n_mol"] == 0:
                    continue
                ref = " (参考)" if r["reference_only"] else ""
                gc = (f"{r['mrr_given_c']:.3f} [{r['mrr_given_c_ci'][0]:.3f}, {r['mrr_given_c_ci'][1]:.3f}]" if 'mrr_given_c' in r else '—')
                print(f"| {a['label']} | {r['level']} | {r['n_mol']} | {r['mrr']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]{ref} | {r['coverage']:.2f} | {gc} |")


if __name__ == "__main__":
    main()
