#!/usr/bin/env python3
"""strata json → markdown の層別表 (分析文書への転記用。手で数字を写さない)。
**↓** = 「層 − 補集合」の差 (窓 / 主ライブラリを揃えた mrr_given_c) の 95% CI 上端 < 0、かつ被覆内の分子 ≥ 30 (R-2 R3)。

  .venv/bin/python scripts/p009_strata_tables.py experiments/strata/p002-a-ranker-v2.json
「J-np 構成比」= test に最も近い J-np (全て timsTOF) の分子がその層に占める割合。J-alt の弱い層を test での重みと並べて読む (R-2 B1)。
"""
from __future__ import annotations

import json
import sys


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def main(path):
    d = json.load(open(path, encoding="utf-8"))
    jnp = d["panels"].get("J-np")
    share = {}
    if jnp:
        for ax, a in jnp["axes"].items():
            if "3 分位" in a["label"]:  # 境界が panel ごとに違うので J-alt の層と対応しない
                continue
            for r in a["levels"]:
                share[(ax, r["level"])] = r["n_mol"] / jnp["n_mol"]
    for p, rep in d["panels"].items():
        reach = rep["axes"]["reachability"]["levels"]
        inn = next(r for r in reach if r["level"] == "候補に自然に入る")
        print(f"\n### {p} (分子 {rep['n_mol']}、unit {rep['n_units']}、MRR {rep['mrr']:.3f}、被覆内の mrr_given_c {f3(inn.get('mrr_given_c'))})")
        print("| 軸 | 層 | 分子 (unit) | MRR [95% CI] | 被覆率 | mrr_given_c [95% CI] (被覆内の分子) | 窓を揃えた [CI] | 窓: 層 − 他 [CI] | 主 lib を揃えた | lib: 層 − 他 [CI] | J-np 構成比 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")

        def diff_cell(r, key):
            if r.get(key) is None or r[key] != r[key] or not r.get(key + "_ci"):
                return "—"
            lo, hi = r[key + "_ci"]
            weak = " **↓**" if hi < 0 and not r.get("given_c_reference_only") else ""
            return f"{r[key]:+.3f} [{lo:+.3f}, {hi:+.3f}]{weak}"

        def adj_cell(r, key):
            v = r.get(key)
            if v is None or v != v:
                return "—"
            ci = r.get(key + "_ci")
            return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")

        for ax, a in rep["axes"].items():
            for r in a["levels"]:
                if not r["n_units"]:
                    continue
                ref = " (参考)" if r["reference_only"] else ""
                sh = f"{share[(ax, r['level'])]:.2f}" if (ax, r["level"]) in share else "—"
                if r.get("mrr_given_c") is not None and r["mrr_given_c"] == r["mrr_given_c"]:
                    gref = " (参考)" if r.get("given_c_reference_only") else ""
                    gc = (f"{r['mrr_given_c']:.3f} [{r['mrr_given_c_ci'][0]:.3f}, {r['mrr_given_c_ci'][1]:.3f}] "
                          f"({r.get('given_c_n_mol', '—')}){gref}")
                else:
                    gc = "—"
                print(f"| {a['label']} | {r['level']} | {r['n_mol']} ({r['n_units']}){ref} | {r['mrr']:.3f} "
                      f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['coverage']:.2f} | {gc} | {adj_cell(r, 'given_c_win_adj')} | "
                      f"{diff_cell(r, 'win_adj_minus_rest')} | {adj_cell(r, 'given_c_lib_adj')} | {diff_cell(r, 'lib_adj_minus_rest')} | {sh} |")


if __name__ == "__main__":
    main(sys.argv[1])
