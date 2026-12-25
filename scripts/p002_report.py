#!/usr/bin/env python3
"""PROP-002 の evidence json → markdown 表 (doc への転記ミスを防ぐ)。

  .venv/bin/python scripts/p002_report.py ceiling experiments/evidence/p002-ceiling/ceiling.json
"""
from __future__ import annotations

import json
import sys


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def ceiling(path):
    d = json.load(open(path))
    P = list(d["panels"])
    rows = [
        ("n_mol", lambda v: str(v["n_mol"])),
        ("recall_c (pool_v1、§2.2 で J を挿入)", lambda v: f3(v["recall_c"])),
        ("窓内に正解 (±10 ppm)", lambda v: f3(v["recall_window"])),
        ("窓外率 (pool にあるうち)", lambda v: f3(v["out_of_window_given_pool"])),
        ("窓内候補数 p10 / 中央 / p90 / max",
         lambda v: f"{v['n_window']['10%']:.0f} / {v['n_window']['50%']:.0f} / {v['n_window']['90%']:.0f} / {v['n_window']['max']:.0f}"),
        ("窓内候補 ≤25 の分子", lambda v: f3(v["frac_window_le25"])),
        ("cap 落ち (|Δppm| 順) 25 / 80 / 200",
         lambda v: f"{v['cap_loss']['25']:.3f} / {v['cap_loss']['80']:.3f} / {v['cap_loss']['200']:.3f}"),
        ("同式率の帰無 [95% CI]",
         lambda v: f"{v['null_same_formula_mean']:.3f} [{v['null_same_formula_ci'][0]:.3f}, {v['null_same_formula_ci'][1]:.3f}]"),
        ("自然被覆 (学習 fold ∪ COCONUT)", lambda v: f3(v["natural_recall"])),
        ("　うち COCONUT", lambda v: f3(v["natural_in_coconut"])),
        ("PubChem に正解 (診断)", lambda v: f3(v.get("pubchem_member"))),
        ("自然被覆外のうち PubChem (n)",
         lambda v: f"{f3(v.get('pubchem_member_given_natural_out'))} ({v.get('n_natural_out')})"),
        ("PubChem 窓内件数 中央", lambda v: f"{v['pubchem_window']['50%']:.0f}" if "pubchem_window" in v else "—"),
    ]
    print("| 指標 | " + " | ".join(P) + " |")
    print("|---|" + "---|" * len(P))
    for name, fn in rows:
        print(f"| {name} | " + " | ".join(fn(d["panels"][p]) for p in P) + " |")


if __name__ == "__main__":
    {"ceiling": ceiling}[sys.argv[1]](sys.argv[2])
