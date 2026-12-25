"""PROP-053: spectrum の質で FPNet の z を重み付けする共通部品 (φ・重みの族・S_τ・層・merged を部分集合から作る pair の forward)。

定義は PROP-053 §2.1 と p053-prereg に固定したもの。提出 NB には同じ式を文字列で写す (係数は NB に直書き)。
  - φ は spectrum の生の peak・注記だけから作る (engine の前処理に依らない)
  - 重み w は分子の中で規格化 (Σw = 1)。S_τ = 極性ごとに、規格化前の重みで w_j >= 0.45·max_{同じ極性} w − 1e-9
  - 族: W0 (全部 1) / WA (A-pos: MH があれば posnon = 0) / WR1 (MH があれば posnon = λ_型) /
        WR2 ((n_j / max_{同じ極性} n)^γ) / WL (exp(θ·φ_j))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MH = "[M+H]+"
TAU = 0.45
KNOWN = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+", "[M-2H2O+H]+",
         "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"}
ACLS = ["MH", "Na", "NH4", "H2O", "K", "negH", "negO"]          # adduct の 7 区分 (WL の one-hot の順)
PHI_CONT = ["lnp", "nrel", "ent", "pfrac", "bpr", "lce", "ceu"]  # 連続量 (標準化する) + CE 不明の旗
PHI_NAMES = PHI_CONT + [f"a_{c}" for c in ACLS] + ["posnon_mh"]  # 計 15


def adduct_class(a: str) -> str:
    if a == MH:
        return "MH"
    if a == "[M+Na]+":
        return "Na"
    if a == "[M+NH4]+":
        return "NH4"
    if a in ("[M-H2O+H]+", "[M-2H2O+H]+"):
        return "H2O"
    if a == "[M+K]+":
        return "K"
    if a == "[M-H]-":
        return "negH"
    if a.endswith("-"):
        return "negO"
    raise ValueError(f"未知の adduct: {a}")


def is_pos(a: str) -> bool:
    return not str(a).endswith("-")


def ce_parse(v) -> float:
    """collision_energy_ev (list・scalar・None) → 有限値の平均。欠測は NaN。"""
    if v is None:
        return float("nan")
    try:
        a = np.atleast_1d(np.asarray(v, float))
    except (TypeError, ValueError):
        return float("nan")
    a = a[np.isfinite(a)]
    return float(np.abs(a).mean()) if len(a) else float("nan")


def row_phi(mz, it, prec: float, ce) -> dict:
    """spectrum 1 本の生の量。n = 相対 1% 以上かつ precursor + 2 Da 以下の peak 数 (上限 128、pp_v1 と同じ切り方)。
    ent = その peak の強度の正規化エントロピー、pfrac = precursor ±0.01 Da の強度の割合、bpr = 基準ピークの m/z ÷ precursor。"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    c = ce_parse(ce)
    out = dict(n_peaks=0, ent=0.0, pfrac=0.0, bpr=0.0, ce=c)
    if len(mz) == 0 or not np.isfinite(it).any() or np.nanmax(it) <= 0:
        return out
    k = (mz <= prec + 2.0) & (it >= 0.01 * np.nanmax(it))
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return out
    if len(mz) > 128:
        o = np.argsort(-it)[:128]
        mz, it = mz[o], it[o]
    p = it / it.sum()
    n = len(mz)
    out["n_peaks"] = int(n)
    out["ent"] = float(-(p * np.log(p)).sum() / np.log(n)) if n >= 2 else 0.0
    out["pfrac"] = float(p[np.abs(mz - prec) <= 0.01].sum())
    out["bpr"] = float(mz[np.argmax(it)] / prec) if prec > 0 else 0.0
    return out


def mol_phi(g: pd.DataFrame) -> np.ndarray:
    """分子 1 つの行 (列 adduct・n_peaks・ent・pfrac・bpr・ce) → φ [ns, 15] (連続量は未標準化)。"""
    ad = g["adduct"].astype(str).to_numpy()
    pos = np.array([is_pos(a) for a in ad])
    n = g["n_peaks"].to_numpy(float)
    nrel = np.ones(len(g))
    for pol in (True, False):
        m = pos == pol
        if m.any() and n[m].max() > 0:
            nrel[m] = n[m] / n[m].max()
    ce = g["ce"].to_numpy(float)
    has_mh = (ad == MH).any()
    cls = [adduct_class(a) for a in ad]
    P = np.zeros((len(g), len(PHI_NAMES)), np.float64)
    P[:, 0] = np.log1p(n)
    P[:, 1] = nrel
    P[:, 2] = g["ent"].to_numpy(float)
    P[:, 3] = g["pfrac"].to_numpy(float)
    P[:, 4] = g["bpr"].to_numpy(float)
    P[:, 5] = np.where(np.isfinite(ce), np.log1p(np.nan_to_num(ce)), 0.0)
    P[:, 6] = (~np.isfinite(ce)).astype(float)
    for j, c in enumerate(cls):
        P[j, 7 + ACLS.index(c)] = 1.0
    P[:, 14] = [float(has_mh and c not in ("MH", "negH", "negO")) for c in cls]
    return P


def raw_weights(g: pd.DataFrame, fam: str, prm: dict | None = None, phi_std: dict | None = None) -> np.ndarray:
    """規格化前の重み (S_τ の判定にはこちらを使う)。"""
    prm = prm or {}
    ad = g["adduct"].astype(str).to_numpy()
    ns = len(ad)
    if fam == "W0":
        return np.ones(ns)
    cls = np.array([adduct_class(a) for a in ad])
    has_mh = (cls == "MH").any()
    posnon = np.isin(cls, ["Na", "NH4", "H2O", "K"]) & has_mh
    if fam == "WA":
        return np.where(posnon, 0.0, 1.0)
    if fam == "WR1":
        lam = np.where(np.isin(cls, ["Na", "K"]), prm["l_nak"], prm["l_nh4"])
        return np.where(posnon, lam, 1.0)
    if fam == "WR2":
        n = g["n_peaks"].to_numpy(float)
        pos = np.array([is_pos(a) for a in ad])
        w = np.ones(ns)
        for pol in (True, False):
            m = pos == pol
            if m.any() and n[m].max() > 0:
                w[m] = (n[m] / n[m].max()) ** prm["gamma"]
        return w
    if fam == "WL":
        P = mol_phi(g)
        mu, sd = np.asarray(phi_std["mu"]), np.asarray(phi_std["sd"])
        P[:, :6] = (P[:, :6] - mu) / sd
        s = P @ np.asarray(prm["theta"], float)
        return np.exp(s - s.max())
    raise ValueError(fam)


def stau(g: pd.DataFrame, w_raw: np.ndarray) -> np.ndarray:
    """S_τ の bool mask: 極性ごとに w >= τ·max(同じ極性の w) − 1e-9 (max が 0 の極性は全部残す)。"""
    pos = np.array([is_pos(a) for a in g["adduct"].astype(str)])
    keep = np.zeros(len(g), bool)
    for pol in (True, False):
        m = pos == pol
        if not m.any():
            continue
        mx = w_raw[m].max()
        keep[m] = (w_raw[m] >= TAU * mx - 1e-9) if mx > 0 else True
    return keep


def norm_w(w_raw: np.ndarray) -> np.ndarray:
    s = w_raw.sum()
    return w_raw / s if s > 0 else np.full(len(w_raw), 1.0 / len(w_raw))


def layer(g: pd.DataFrame) -> str:
    """L1 = MH+posnon / L4 = 負イオンを含む 2 本以上 (L1 以外) / L2 = MH なし 2 本以上 (負イオンなし) / L3 = MH だけ 2 本以上 / L5 = 1 本。"""
    if len(g) < 2:
        return "L5"
    cls = [adduct_class(a) for a in g["adduct"].astype(str)]
    has_mh = "MH" in cls
    has_pn = any(c in ("Na", "NH4", "H2O", "K") for c in cls)
    has_neg = any(c in ("negH", "negO") for c in cls)
    if has_mh and has_pn:
        return "L1"
    if has_neg:
        return "L4"
    if not has_mh:
        return "L2"
    return "L3"


def pair_logits_sub(groups, keeps, nets, device="cpu"):
    """pubfp.pair_logits と同じ計算で、merged の 1 本だけを keep の行から作る (single は全行)。
    groups: 分子ごとの spectrum 表 (pair_logits と同じ列)、keeps: 分子ごとの bool 配列。keep が全部 True なら pair_logits と同じ。"""
    from casmi.channels.pubfp import (ADDUCT_IX, N_BITS_PUB, _forward, ce_value, instr_family, merge_peaks,
                                      prep_peaks)
    single, merged = nets
    sp, sm, sa, si, sc, so, owner = [], [], [], [], [], [], []
    mp, mm, ma, mi, mc, mo, mown = [], [], [], [], [], [], []
    n_rows = 0
    offs = []
    for gi, (g, kp) in enumerate(zip(groups, keeps)):
        offs.append(n_rows)
        rows = list(g.itertuples(index=False))
        for j, r in enumerate(rows):
            a, b = prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(a):
                sp.append((a, b))
                sa.append(ADDUCT_IX.get(r.adduct, ADDUCT_IX["<unk>"]))
                si.append(instr_family(r.instrument_type))
                sc.append(ce_value(r.collision_energy_ev))
                sm.append(float(r.precursor_mz))
                so.append(1.0 if r.ionization_mode == "positive" else -1.0)
                owner.append(n_rows + j)
        mrows = [r for r, k in zip(rows, kp) if k]
        assert mrows, "keep が 0 行の分子"
        mzm, itm = merge_peaks([r.ms2_mzs for r in mrows], [r.ms2_normalized_intensities for r in mrows])
        prec = float(np.median([r.precursor_mz for r in mrows]))
        a, b = prep_peaks(mzm, itm, prec)
        if len(a):
            mp.append((a, b))
            mm.append(prec)
            ma.append(ADDUCT_IX.get(mrows[0].adduct, ADDUCT_IX["<unk>"]))
            mi.append(instr_family(mrows[0].instrument_type))
            mc.append(25.0)
            mo.append(float(np.mean([1.0 if r.ionization_mode == "positive" else -1.0 for r in mrows])))
            mown.append(gi)
        n_rows += len(rows)
    offs.append(n_rows)
    nb = N_BITS_PUB
    S = np.full((n_rows, nb), np.nan, np.float32)
    if sp:
        S[np.asarray(owner)] = _forward(single, sp, sm, sa, si, sc, so, device)
    M = np.full((len(groups), nb), np.nan, np.float32)
    if mp:
        M[np.asarray(mown)] = _forward(merged, mp, mm, ma, mi, mc, mo, device)
    out = np.zeros((n_rows, nb), np.float32)
    for gi in range(len(groups)):
        a, b = offs[gi], offs[gi + 1]
        blk = S[a:b]
        ok = ~np.isnan(blk[:, 0])
        if ok.any():
            blk = np.where(ok[:, None], blk, blk[ok].mean(0)[None, :])
        mg = M[gi]
        if ok.any() and not np.isnan(mg[0]):
            out[a:b] = 0.5 * (blk + mg[None, :])
        elif ok.any():
            out[a:b] = blk
        elif not np.isnan(mg[0]):
            out[a:b] = mg[None, :]
    return out
