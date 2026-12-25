"""ranker の特徴 (PROP-002 A の 4 チャネル)。panel 評価 (scripts/p002_features.py) と提出 NB で同じ関数を使う。

**由来 (train か COCONUT か J か) を示す特徴は入れない** (§2.2)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.fp import N_BITS, loglik, tanimoto_matrix

N_TOP_W, N_TOP_T = 20, 10
MAIN = ["lib_max", "ana_p3_max", "ana_wmean_max", "fp_ll_mean", "mf_mean"]


def unit_features(cand_u, rows, lib_q, ana_q, L, fp, fp_model=None):
    """1 unit (分子 or spectrum) の特徴。

    cand_u: 候補 (pidx / dppm / mf_mean / mf_max / mf_npeak_max)、rows: unit 内 spectrum の id (lib_q / ana_q の `row` と同じ空間)、
    lib_q: (row, pidx, lib_cos, lib_cos_same_adduct, n_ref)、ana_q: (row, a_pidx, sim)、L: [len(rows), N_BITS] の FPNet logits、
    fp: pool の packed ECFP4。
    fp_model: FPNet の bit 空間が ECFP4 2048 でないとき (PROP-008 P1 = 公開 FPNet の 6,930 bit) の pool FP
    (np.packbits の big-endian、[n_pool, ceil(n_bits/8)])。None なら fp (ECFP4) を使う (A 既定)。
    """
    pids = cand_u["pidx"].to_numpy()
    nc, ns = len(pids), len(rows)
    f = {}
    # library
    if lib_q is not None:
        lq = lib_q[lib_q["row"].isin(rows)]
        agg = lq.groupby("pidx").agg(lib_max=("lib_cos", "max"), lib_sum=("lib_cos", "sum"),
                                     lib_same_max=("lib_cos_same_adduct", "max"), lib_nref=("n_ref", "max"))
        agg = agg.reindex(pids)
        f["lib_max"] = agg["lib_max"].fillna(0).to_numpy()
        f["lib_mean"] = agg["lib_sum"].fillna(0).to_numpy() / ns
        f["lib_same_max"] = agg["lib_same_max"].fillna(0).to_numpy()
        f["lib_nref"] = agg["lib_nref"].fillna(0).to_numpy()
    else:
        for k in ["lib_max", "lib_mean", "lib_same_max", "lib_nref"]:
            f[k] = np.zeros(nc)
    # analog
    C = fp[pids]
    p1, p3, wm, tm = (np.zeros((nc, ns)) for _ in range(4))
    for j, r in enumerate(rows):
        a = ana_q[ana_q["row"] == r] if ana_q is not None else None
        if a is None or len(a) == 0:
            continue
        a = a.sort_values("sim", ascending=False)
        s = a["sim"].to_numpy()
        T = tanimoto_matrix(C, fp[a["a_pidx"].to_numpy(np.int64)])
        p1[:, j] = (T * s).max(1)
        p3[:, j] = (T * s ** 3).max(1)
        w = s[:N_TOP_W] ** 3
        wm[:, j] = (T[:, :N_TOP_W] * w).sum(1) / max(w.sum(), 1e-9)
        tm[:, j] = T[:, :N_TOP_T].max(1)
    f["ana_p1_max"], f["ana_p3_max"] = p1.max(1), p3.max(1)
    f["ana_p3_mean"], f["ana_wmean_max"] = p3.mean(1), wm.max(1)
    f["ana_wmean_mean"], f["ana_tmax"] = wm.mean(1), tm.max(1)
    # FPNet
    if fp_model is None:
        bits = np.unpackbits(C.view(np.uint8), axis=1, bitorder="little")[:, :N_BITS]
    else:
        bits = np.unpackbits(fp_model[pids], axis=1)[:, :L.shape[1]]
    ll = np.stack([loglik(L[j], bits) for j in range(ns)], 1)
    f["fp_ll_mean"], f["fp_ll_max"] = ll.mean(1), ll.max(1)
    # MetFrag
    f["mf_mean"] = cand_u["mf_mean"].to_numpy()
    f["mf_max"] = cand_u["mf_max"].to_numpy()
    f["mf_npeak"] = cand_u["mf_npeak_max"].to_numpy()
    f["dppm"] = cand_u["dppm"].to_numpy()
    f["n_cand"] = np.full(nc, nc)
    df = pd.DataFrame(f)
    for k in MAIN:
        v = df[k].fillna(df[k].min() if df[k].notna().any() else 0)
        df[k + "_rk"] = v.rank(ascending=False, method="min")
        df[k + "_gap"] = v - v.max()
    return df




DFP = ["dfp_ll_mean", "dfp_ll_max", "dfp_ll_mean_rk", "dfp_ll_mean_gap"]


def dreams_fp_features(LD: np.ndarray, bits: np.ndarray) -> dict:
    """PROP-039: D (DreaMS) の logits [unit 内 spectrum, n_bits] (D を付けない行は NaN) → fp_ll 系 4 列 (scripts/p039_dfeat.py と同じ式)。
    D を付けた spectrum だけで平均・最大。付く spectrum が無い unit は全部 NaN。bits = 候補の bit [n_cand, n_bits]。"""
    ok = ~np.isnan(LD[:, 0])
    nc = len(bits)
    if not ok.any():
        return {k: np.full(nc, np.nan) for k in DFP}
    ll = np.stack([loglik(LD[j], bits) for j in np.nonzero(ok)[0]], 1)
    v = pd.Series(ll.mean(1))
    return {"dfp_ll_mean": v.to_numpy(), "dfp_ll_max": ll.max(1),
            "dfp_ll_mean_rk": v.rank(ascending=False, method="min").to_numpy(), "dfp_ll_mean_gap": (v - v.max()).to_numpy()}
