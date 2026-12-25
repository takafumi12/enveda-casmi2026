"""e1 の 1 位の守り (PROP-126 §6.2 → PROP-127 論点 4、p127-rule の guard)。numpy と pandas だけに依る (NB に同梱する)。

列の約束 (呼ぶ側で用意する):
  m      分子の id (str)
  s      並べの点 (まとめた C では s̄ = 8 seed の確率の平均)
  r      守りの差の点 (まとめた C では r̄ = 8 seed の raw の平均)
  a      同点の順 (A_a_rank、昇順)
  k      重複除去の key (metric key、無い行は '#'+key を呼ぶ側で入れる)
  e1top  e1_rank == 1 の旗
  smiles 提出の SMILES (無い行は除く。drop_nosmiles=False で残す = p126_s0 の作り)
他の列はそのまま運ぶ。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ranked_table(D: pd.DataFrame, drop_nosmiles: bool = True) -> pd.DataFrame:
    """切る前の並べた表: (smiles の無い行を除く) → 分子ごとに s の降順・同点 a の昇順の安定ソート → (m, k) の重複除去 (先を残す) → pos 1.."""
    X = D
    if drop_nosmiles:
        ok = X['smiles'].notna() & (X['smiles'].astype(str) != '')
        X = X[ok.values]
    X = X.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
    X = X.reset_index(drop=True)
    X['pos'] = X.groupby('m', sort=False).cumcount() + 1
    return X


def _info(R: pd.DataFrame) -> pd.DataFrame:
    """分子ごとの w (pos 1) と e (e1top の行で pos 最小) の位置・r・gap"""
    w = R[R['pos'] == 1].set_index('m')
    E = R[R['e1top'].astype(bool).values].groupby('m', sort=False).head(1).set_index('m')
    out = pd.DataFrame(index=w.index)
    out['w_r'] = w['r']
    out['e_pos'] = E['pos'].reindex(out.index).fillna(0).astype(int)
    out['e_r'] = E['r'].reindex(out.index)
    out['e_row'] = E['_row'].reindex(out.index) if '_row' in E.columns else np.nan
    out['gap'] = out.w_r - out.e_r
    return out


def gap_tol(w_r, e_r):
    """θ の境の許容 (p127-rule の G5): 8 × (ULP(r̄(w)) + ULP(r̄(e))) (float64)"""
    w_r = np.asarray(w_r, float); e_r = np.asarray(e_r, float)
    return 8.0 * (np.spacing(np.abs(w_r)) + np.spacing(np.abs(e_r)))


def guard(R: pd.DataFrame, theta) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R = ranked_table の出力。θ = 0 は守りなし (定義)。θ > 0: e が在り pos(e) ≥ 2 かつ gap = r(w) − r(e) < θ なら e を 1 位へ (他の順は保つ)。
    戻り値 (並べ直した表 (pos 振り直し)、分子ごとの情報 (fire・gap・e_pos))"""
    th = float(theta)
    info = _info(R)
    if th <= 0:
        fire = pd.Series(False, index=info.index)
    else:
        fire = (info.e_pos >= 2) & (info.gap < th)
    info['fire'] = fire.values
    fm = set(info.index[info.fire])
    if not fm:
        return R.copy(), info
    X = R.copy()
    isf = X['m'].isin(fm).values
    epos = X['m'].map(info.e_pos).values
    is_e = isf & (X['pos'].values == epos)
    # 新しい順: e は 0、他は pos (e より上は 1 つ下がる = 相対の順は保つ)
    newkey = np.where(is_e, 0, X['pos'].values)
    X['_nk'] = newkey
    X = X.sort_values(['m', '_nk'], kind='stable').drop(columns='_nk').reset_index(drop=True)
    X['pos'] = X.groupby('m', sort=False).cumcount() + 1
    # G3 型の検査: 発火した分子の 1 位 = e の行、本数と (m, k) の集合は同じ
    assert len(X) == len(R)
    top = X[X['pos'] == 1].set_index('m')
    assert bool(top.loc[sorted(fm), 'e1top'].astype(bool).all()), '発火した分子の 1 位が e1 の 1 位でない'
    return X, info


def cut(R: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """25 本に切る (fill_short は呼ぶ側で守りの後に)"""
    return R[R['pos'] <= n].reset_index(drop=True)
