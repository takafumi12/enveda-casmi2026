"""PROP-017: A' 側と PubChem 側の候補ごとの特徴 (較正・ranker の入力)。gate 0・判定・提出で同じ関数を使う。

A' 側 (入力 = qid / key / s / pos):
  a_soft  分子内の softmax(s)        a_gap  s − 分子内の最大 s      a_lrank  log(pos)
  a_margin (分子) 1 位と 2 位の s の差    a_logn (分子) log(候補数)
PubChem 側 (入力 = qid / r2 / s2 / s1 / r1 / logwin / mf / sim5 / sim1):
  s2・s1 (FPNet の対数尤度)、gap2・gap1 (表の最大との差)、lr2・lr1 (log 順位)、mf、sim5・sim1、logwin (分子)
*_pct = 分子内の百分位順位 (大きいほど上位、G0-4 で尺度のずれた入力の置き換え先)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def _pct(df: pd.DataFrame, c: str) -> pd.Series:
    return df.groupby("qid")[c].rank(pct=True, method="average")


def a_features(a: pd.DataFrame) -> pd.DataFrame:
    a = a.sort_values(["qid", "pos"]).reset_index(drop=True)
    g = a.groupby("qid")["s"]
    smax = g.transform("max")
    e = np.exp(a["s"] - smax)
    a["a_soft"] = e / e.groupby(a["qid"]).transform("sum")
    a["a_gap"] = a["s"] - smax
    a["a_lrank"] = np.log(a["pos"].astype(float))
    s2nd = g.transform(lambda x: x.iloc[1] if len(x) > 1 else x.iloc[0] - 10.0)
    a["a_margin"] = smax - s2nd
    a["a_logn"] = np.log(g.transform("size").astype(float))
    for c in ("a_soft", "a_gap"):
        a[c + "_pct"] = _pct(a, c)
    a["a_lrank_pct"] = 1 - _pct(a, "a_lrank") + 1e-9
    return a


from casmi.pubchem_rank import pc_features  # noqa: E402,F401  (提出 NB と同じ関数)
