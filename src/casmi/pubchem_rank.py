"""PROP-017 R1: PubChem 専用 ranker の特徴と並べ替え。gate 0・判定 (scripts/p017_*) と提出 NB (casmi.a_infer) で同じ関数を使う。

PubChem 側の特徴 (入力 = 候補ごとの qid / r2 / s2 / s1 / r1 / logwin / mf / sim5 / sim1):
  s2・s1 (後段 A' / 前段 A の FPNet の対数尤度)、gap2・gap1 (表の最大との差)、lr2・lr1 (log 順位)、mf (MetFrag mf_mean)、
  sim5・sim1 (ECFP4 Tanimoto の、A' の候補のうち A' の FPNet の対数尤度の上位 5 件との最大 / 1 位との値)、logwin (log1p 窓の行数)
  *_pct = 分子内の百分位順位 (G0-4 で尺度がずれた s2 の置き換え先)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pct(df: pd.DataFrame, c: str) -> pd.Series:
    return df.groupby("qid")[c].rank(pct=True, method="average")


def pc_features(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["qid", "r2"]).reset_index(drop=True)
    p["gap2"] = p["s2"] - p.groupby("qid")["s2"].transform("max")
    p["gap1"] = p["s1"] - p.groupby("qid")["s1"].transform("max")
    p["lr2"] = np.log(p["r2"].astype(float))
    p["lr1"] = np.log(p["r1"].astype(float))
    for c in ("s2", "gap2", "s1", "gap1", "mf", "sim5", "sim1"):
        p[c + "_pct"] = _pct(p, c)
    for c in ("lr2", "lr1"):
        p[c + "_pct"] = 1 - _pct(p, c) + 1e-9
    return p


def tanimoto_packed(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """ECFP4 (uint64 × 32 語) の Tanimoto [len(A), len(B)]。"""
    inter = np.bitwise_count(A[:, None, :] & B[None, :, :]).sum(2)
    ca, cb = np.bitwise_count(A).sum(1), np.bitwise_count(B).sum(1)
    return inter / np.maximum(ca[:, None] + cb[None, :] - inter, 1)


def a_fpnet_top(LP: np.ndarray, bits6930_packed: np.ndarray, k: int = 5) -> np.ndarray:
    """A' の候補 (6,930 bit FP、packbits) の A' の FPNet の対数尤度 (spectrum 平均) の上位 k 件の添字 (同点は元の順)。"""
    from casmi.fp import loglik

    if len(bits6930_packed) == 0:
        return np.zeros(0, np.int64)
    bits = np.unpackbits(bits6930_packed, axis=1)[:, :LP.shape[1]].astype(bool)
    s = np.stack([loglik(LP[j], bits) for j in range(len(LP))], 1).mean(1)
    return np.argsort(-s, kind="stable")[:k]


def sim_features(pc_ecfp: np.ndarray, a_top_ecfp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(a_top_ecfp) == 0 or len(pc_ecfp) == 0:
        return np.zeros(len(pc_ecfp)), np.zeros(len(pc_ecfp))
    t = tanimoto_packed(pc_ecfp, a_top_ecfp)
    return t.max(1), t[:, 0]


def rank_pubchem(cands: pd.DataFrame, boosters: list, feats: list, m: int | None = None) -> pd.DataFrame:
    """cands (1 分子、列 qid / smiles / key / r2 / s2 / s1 / r1 / logwin / mf / sim5 / sim1) を ranker の score 平均の降順 (同点は r2) に並べる。

    特徴は cands 全体 (学習・判定と同じく後段の上位 100 本) で作ってから、r2 ≤ m の行だけを並べる (百分位・表の最大との差が
    リストの長さに依存するので、学習・判定と同じ「100 本で特徴 → m 本に絞る」の順を守る)。mf・sim5・sim1 は r2 ≤ m の行だけ使う。"""
    if len(cands) == 0:
        return cands
    f = pc_features(cands)
    if m is not None:
        f = f[f["r2"] <= m].reset_index(drop=True)
    X = f[feats].to_numpy(np.float32)
    sc = np.mean([b.predict(X, num_threads=1) for b in boosters], 0)
    return f.assign(sc=sc).sort_values(["sc", "r2"], ascending=[False, True]).reset_index(drop=True)


D2_FEATS = ["d2_pct", "dgap2", "d2_s2_pct"]


def d2_features(p: pd.DataFrame) -> pd.DataFrame:
    """PROP-039 (受け手 C1): R1 に足す D (DreaMS) の特徴。p に d2 (D の対数尤度の spectrum 平均、D の無い分子は NaN) と s2 がある前提。
    d2_pct = 分子内の百分位、dgap2 = d2 − 分子内の最大、d2_s2_pct = d2_pct − s2_pct。学習 (scripts/p039_r1d.py) と提出経路 (a_infer) で共通。"""
    g = p.groupby("qid")
    p = p.copy()
    p["d2_pct"] = g["d2"].rank(pct=True, method="average")
    p["dgap2"] = p["d2"] - g["d2"].transform("max")
    p["d2_s2_pct"] = p["d2_pct"] - g["s2"].rank(pct=True, method="average")
    return p
