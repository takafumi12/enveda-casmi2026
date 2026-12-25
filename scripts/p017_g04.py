#!/usr/bin/env python3
"""PROP-017 G0-4 (先に実施、ラベルは見ない): 較正と ranker の入力の分布を T-alt と J-alt (t0) で比べ、特徴を凍結する。

閾値 (事前登録): KS > 0.1 または |中央値のずれ| > IQR(T-alt) × 0.25 → 候補ごとの入力は「分子内の百分位順位」に置き換え、
分子ごとの入力 (1 位と 2 位の差・候補数・窓の行数) は外す。
出力: experiments/evidence/p017-g0/g04_shift.json (入力ごとの KS・ずれ・判定) と features.json (凍結した特徴の一覧)
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p017_g04.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p017_feat import a_features, pc_features  # noqa: E402

D = ROOT / "data/processed/p017/data"
OUT = ROOT / "experiments/evidence/p017-g0"
KS_T, MED_T = 0.1, 0.25


def ks(x, y):
    x, y = np.sort(x), np.sort(y)
    g = np.concatenate([x, y])
    return float(np.max(np.abs(np.searchsorted(x, g, side="right") / len(x) - np.searchsorted(y, g, side="right") / len(y))))


def main():
    qj = pd.read_parquet(D / "jt0_q.parquet")
    ja = qj.index[qj["set"] == "J-alt"]
    A = {"T-alt": a_features(pd.read_parquet(D / "talt_a.parquet")),
         "J-alt": a_features(pd.read_parquet(D / "jt0_a.parquet").query("qid in @ja"))}
    C = {"T-alt": pc_features(pd.read_parquet(D / "talt_pc.parquet")),
         "J-alt": pc_features(pd.read_parquet(D / "jt0_pc.parquet").query("qid in @ja"))}
    res = {}
    for side, tabs, cols, mcols in (("a", A, ["a_soft", "a_gap", "a_lrank"], ["a_margin", "a_logn"]),
                                    ("pc", C, ["s2", "gap2", "s1", "gap1", "lr2", "lr1", "mf", "sim5", "sim1"], ["logwin"])):
        for c in cols + mcols:
            t, j = tabs["T-alt"], tabs["J-alt"]
            if c in mcols:
                t, j = t.groupby("qid")[c].first(), j.groupby("qid")[c].first()
            else:
                t, j = t[c], j[c]
            t, j = t.to_numpy(float), j.to_numpy(float)
            iqr = np.subtract(*np.quantile(t, [.75, .25]))
            med = float(np.median(j) - np.median(t))
            k = ks(t, j)
            bad = bool(k > KS_T or abs(med) > MED_T * max(iqr, 1e-12))
            res[c] = {"side": side, "level": "分子" if c in mcols else "候補", "ks": round(k, 4), "median_shift": round(med, 4),
                      "iqr_talt": round(float(iqr), 4), "shift": bad,
                      "action": ("外す" if c in mcols else "分子内の百分位順位に置き換え") if bad else "そのまま",
                      "q_talt": [round(float(x), 4) for x in np.quantile(t, [.1, .5, .9])],
                      "q_jalt": [round(float(x), 4) for x in np.quantile(j, [.1, .5, .9])]}
    feats = {"a": [], "pc": []}
    for c, r in res.items():
        if not r["shift"]:
            feats[r["side"]].append(c)
        elif r["level"] == "候補":
            feats[r["side"]].append(c + "_pct")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "g04_shift.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"frozen": feats, "rule": f"KS > {KS_T} または |中央値のずれ| > IQR × {MED_T}"}, open(OUT / "features.json", "w"),
              ensure_ascii=False, indent=1)
    print(pd.DataFrame(res).T[["side", "level", "ks", "median_shift", "iqr_talt", "shift", "action"]].to_string())
    print("凍結:", feats)


if __name__ == "__main__":
    main()
