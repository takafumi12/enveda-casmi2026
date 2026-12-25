"""PROP-129 RELX の列 (§2.3 の 17 列)。numpy と pandas だけに依る (R3 だけ RDKit を関数の中で読む)。H・lane・J・NB で同じ関数を使う。

入力の表 (δ の特徴の表 = `p128/feat/<lane>` の行 = A の集合の候補) の列:
  grp 列 (既定 'qid'。NB・lane では molecule_id) / A_a・A_a_rank / e1__fz・e1__fr_int・e1__fragnet__fn_score / gl・ice (どれも点が大きいほど良い) /
  e1__lib_max・e1__ap (0 は欠け、論点 4) / formula (Rlib・R3) / smiles (R3)
出力: 入力と同じ index の DataFrame (rx__ の列だけ)。欠けは NaN のまま (0 で埋めない)。

族と順位の式 (論点 4、値を見る前に固定): 族の点の列ごとに分子内の順位 (降順・method min・欠けは NaN) → 族の中の列の順位の小さい方 →
  その値で付け直した順位 (method min)。1 列の族も同じ式。主の族 F0 = {fp: e1__fz, frag: e1__fr_int・e1__fragnet__fn_score, fwd: gl・ice}、
  全族 F = F0 ∪ {lib: e1__lib_max, ap: e1__ap}。
抜け具合 (R5 の案 A): 点の列 x の分子の 1 位の行だけ x(1 位) − x(2 位)、同点の 1 位は全部 0、他の行は NaN。有限の値が 2 本未満なら全行 NaN。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VERSION = '129.0'

FAM0 = {'fp': ['e1__fz'], 'frag': ['e1__fr_int', 'e1__fragnet__fn_score'], 'fwd': ['gl', 'ice']}
FAM_LIB = {'lib': ['e1__lib_max'], 'ap': ['e1__ap']}
ZERO_MISSING = ('e1__lib_max', 'e1__ap')          # 照合・類縁の 0 は欠け
LEAD = {'A': 'A_a', 'fz': 'e1__fz', 'fr': 'e1__fr_int', 'fn': 'e1__fragnet__fn_score', 'gl': 'gl', 'ice': 'ice'}

R_MAIN = ['rx__n_top1', 'rx__frac_top1', 'rx__med_rank', 'rx__fam_spread'] + [f'rx__ld_{k}' for k in LEAD]   # 主 10 列
R_LIB = ['rx__n_top1_all', 'rx__ld_lib', 'rx__lone_star', 'rx__lib_grp_rank']                              # 記述 4 列
R_3 = ['rx__tan_lead', 'rx__n_near', 'rx__A_grp_rank']                                                     # 記述 3 列
R_ALL = R_MAIN + R_LIB + R_3
NEAR_TC = 0.8


def _score(F: pd.DataFrame, c: str) -> pd.Series:
    v = F[c].astype('float64')
    if c in ZERO_MISSING:
        v = v.where(v > 0)
    return v


def _rank_desc(v: pd.Series, keys) -> pd.Series:
    """分子 (keys) の中の降順の順位 (method min)、欠けは NaN"""
    return v.groupby(keys, sort=False).rank(ascending=False, method='min', na_option='keep')


def fam_ranks(F: pd.DataFrame, grp: str = 'qid', fams: dict | None = None) -> pd.DataFrame:
    """族ごとの分子内の順位 (論点 4 の式)。列 = 族の名前"""
    fams = FAM0 if fams is None else fams
    keys = F[grp]
    R = pd.DataFrame(index=F.index)
    for fam, cs in fams.items():
        rr = [_rank_desc(_score(F, c), keys).values for c in cs]
        m = np.fmin.reduce(rr) if len(rr) > 1 else rr[0]
        R[fam] = _rank_desc(-pd.Series(m, index=F.index), keys)     # 小さい順位ほど良い → 符号を反転して降順の順位
    return R


def lead(F: pd.DataFrame, c: str, grp: str = 'qid', zero_missing: bool = False) -> pd.Series:
    """抜け具合: 分子の 1 位の行だけ x(1 位) − x(2 位)。同点の 1 位は全部 0、他の行は NaN、有限の値が 2 本未満の分子は全行 NaN"""
    v = F[c].astype('float64')
    if zero_missing:
        v = v.where(v > 0)
    v = v.where(np.isfinite(v))
    keys = F[grp]
    g = v.groupby(keys, sort=False)
    m1 = g.transform('max')
    n = g.transform('count')
    top = v.eq(m1) & v.notna()
    ntop = top.groupby(keys, sort=False).transform('sum')
    m2 = v.where(~top).groupby(keys, sort=False).transform('max')       # 1 位より小さい値の最大
    ld = np.where(ntop >= 2, 0.0, m1 - m2)
    out = pd.Series(np.where(top & (n >= 2), ld, np.nan), index=F.index, dtype='float64')
    return out


def relx(F: pd.DataFrame, grp: str = 'qid', parts=('main', 'lib')) -> pd.DataFrame:
    """RELX の列。parts: 'main' (主 10)・'lib' (Rlib 4)・'r3' (R3 3、RDKit・smiles が要る)"""
    assert grp in F.columns, grp
    assert len(F) > 0, '候補 0 件'
    keys = F[grp]
    out = pd.DataFrame(index=F.index)
    R0 = fam_ranks(F, grp, FAM0)
    nval = R0.notna().sum(axis=1)
    nt = (R0 == 1).sum(axis=1).astype('float64')
    if 'main' in parts:
        out['rx__n_top1'] = nt.where(nval > 0)
        out['rx__frac_top1'] = (nt / nval.where(nval > 0))
        out['rx__med_rank'] = R0.median(axis=1, skipna=True).where(nval > 0)
        out['rx__fam_spread'] = (R0.max(axis=1) - R0.min(axis=1)).where(nval > 0)
        for k, c in LEAD.items():
            out[f'rx__ld_{k}'] = lead(F, c, grp)
    if 'lib' in parts:
        RL = fam_ranks(F, grp, FAM_LIB)
        Rall = pd.concat([R0, RL], axis=1)
        nval_all = Rall.notna().sum(axis=1)
        nta = (Rall == 1).sum(axis=1).astype('float64')
        out['rx__n_top1_all'] = nta.where(nval_all > 0)
        out['rx__ld_lib'] = lead(F, 'e1__lib_max', grp, zero_missing=True)
        star = (RL == 1).any(axis=1)
        best0 = R0.min(axis=1).fillna(np.inf)                   # F0 が全部欠け = 他の証拠が推さない (> 3 と同じ扱い)
        ls = ((nta == 1) & star & (best0 > 3)).astype('float64')
        out['rx__lone_star'] = ls.where(nval_all > 0)
        out['rx__lib_grp_rank'] = _rank_desc(_score(F, 'e1__lib_max'), [keys, F['formula']])
    if 'r3' in parts:
        out = out.join(relx_r3(F, grp))
    return out


def relx_r3(F: pd.DataFrame, grp: str = 'qid') -> pd.DataFrame:
    """R3 (記述の腕): A の 1 位 (A_a_rank = 1、同点は表の先) との Tanimoto・自分と Tc ≥ 0.8 の他の候補の数・同じ分子式の群の中の A_a の順位。
    Morgan r2 2048、stereo 除去。SMILES が読めない行は NaN"""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache = {}

    def fp(s):
        if s in cache:
            return cache[s]
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if m is not None:
            Chem.RemoveStereochemistry(m)
            r = gen.GetFingerprint(m)
        else:
            r = None
        cache[s] = r
        return r
    tl = np.full(len(F), np.nan)
    nn = np.full(len(F), np.nan)
    pos = {ix: i for i, ix in enumerate(F.index)}
    for _, g in F.groupby(grp, sort=False):
        fps = [fp(s) for s in g['smiles']]
        ok = [i for i, f in enumerate(fps) if f is not None]
        if not ok:
            continue
        lead_i = [i for i, a in enumerate(g['A_a_rank'].values) if a == 1 and fps[i] is not None]
        okf = [fps[i] for i in ok]
        for j, i in enumerate(ok):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], okf))
            nn[pos[g.index[i]]] = float((sims >= NEAR_TC).sum() - 1)
        if lead_i:
            sims = DataStructs.BulkTanimotoSimilarity(fps[lead_i[0]], okf)
            for i, s in zip(ok, sims):
                tl[pos[g.index[i]]] = s
    out = pd.DataFrame(index=F.index)
    out['rx__tan_lead'] = tl
    out['rx__n_near'] = nn
    out['rx__A_grp_rank'] = _rank_desc(F['A_a'].astype('float64'), [F[grp], F['formula']])
    return out


def check_cols(X: pd.DataFrame, cols, where: str = '') -> dict:
    """列の全欠け・全ゼロを落とす (null-result-indistinguishable-from-wiring-bug)。欠けの割合を返す"""
    miss = {}
    for c in cols:
        v = X[c]
        assert v.notna().any(), f'{where}: {c} が全部欠け'
        assert (v.fillna(0) != 0).any(), f'{where}: {c} が全部 0'
        miss[c] = float(v.isna().mean())
    return miss
