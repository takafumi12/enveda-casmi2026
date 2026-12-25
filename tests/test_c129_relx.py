"""PROP-129 段 0 K1: RELX の列 (src/c129/relx.py) を手で作った 2 分子の表で値の一致を確かめる。data/ は読まない。"""
import numpy as np
import pandas as pd
import pytest

from c129 import relx, R_MAIN, R_LIB, R_3

N = np.nan


def table():
    a = dict(qid=['a'] * 4, A_a=[0.5, 0.3, 0.1, 0.05], A_a_rank=[1, 2, 3, 4], e1__fz=[3.0, 4.0, 1.0, 2.0],
             e1__fr_int=[0.8, 0.8, 0.5, 0.2], e1__fragnet__fn_score=[-1.0, -0.5, -2.0, -3.0], gl=[0.2, 0.4, N, 0.1],
             ice=[0.3, 0.1, N, 0.2], e1__lib_max=[0.0, 0.9, 0.5, 0.0], e1__ap=[0.1, 0.0, 0.0, 0.2], formula=['F1', 'F1', 'F2', 'F2'],
             smiles=['C[C@H](N)C(=O)O', 'C[C@@H](N)C(=O)O', 'c1ccccc1O', 'CCCCCCO'])
    b = dict(qid=['b'] * 5, A_a=[0.4, 0.3, 0.2, 0.1, 0.0], A_a_rank=[1, 2, 3, 4, 5], e1__fz=[5.0, 4.0, 3.0, 2.0, 1.0],
             e1__fr_int=[0.9, 0.7, 0.5, 0.3, 0.1], e1__fragnet__fn_score=[N] * 5, gl=[N] * 5, ice=[N] * 5,
             e1__lib_max=[0.0, 0.0, 0.0, 0.0, 0.7], e1__ap=[0.0] * 5, formula=['F3'] * 5,
             smiles=['CCO', 'CCCO', 'CCCCO', 'c1ccncc1', 'not_a_smiles'])
    F = pd.concat([pd.DataFrame(a), pd.DataFrame(b)], ignore_index=True)
    for c in ('A_a', 'e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score', 'e1__lib_max', 'e1__ap'):
        F[c] = F[c].astype('float32')
    return F


EXP = {
    'rx__n_top1': [2, 3, 0, 0, 2, 0, 0, 0, 0],
    'rx__frac_top1': [2 / 3, 1, 0, 0, 1, 0, 0, 0, 0],
    'rx__med_rank': [1, 1, 3.5, 3, 1, 2, 3, 4, 5],
    'rx__fam_spread': [1, 0, 1, 1, 0, 0, 0, 0, 0],
    'rx__ld_A': [0.2, N, N, N, 0.1, N, N, N, N],
    'rx__ld_fz': [N, 1.0, N, N, 1.0, N, N, N, N],
    'rx__ld_fr': [0.0, 0.0, N, N, 0.2, N, N, N, N],          # 同点の 1 位は全部 0
    'rx__ld_fn': [N, 0.5, N, N, N, N, N, N, N],              # b は有限 0 本 → 全行 NaN
    'rx__ld_gl': [N, 0.2, N, N, N, N, N, N, N],
    'rx__ld_ice': [0.1, N, N, N, N, N, N, N, N],
    'rx__n_top1_all': [2, 4, 0, 1, 2, 0, 0, 0, 1],
    'rx__ld_lib': [N, 0.4, N, N, N, N, N, N, N],             # b は lib の有限 (> 0) が 1 本 → NaN
    'rx__lone_star': [0, 0, 0, 0, 0, 0, 0, 0, 1],            # a の row3 は ap だけ 1 位だが F0 の最良 3 (> 3 でない)
    'rx__lib_grp_rank': [N, 1, 1, N, N, N, N, N, 1],
}


@pytest.mark.parametrize('col', R_MAIN + R_LIB)
def test_hand_values(col):
    out = relx(table(), 'qid')
    np.testing.assert_allclose(out[col].values.astype(float), np.array(EXP[col], dtype=float), rtol=0, atol=1e-6, equal_nan=True, err_msg=col)


def test_columns_and_index():
    F = table()
    out = relx(F, 'qid')
    assert list(out.columns) == R_MAIN + R_LIB and out.index.equals(F.index)


def test_order_invariant():
    """行の並びを変えても同じ値 (分子の中の順に依らない)"""
    F = table()
    P = F.sample(frac=1.0, random_state=3)
    a = relx(F, 'qid')
    b = relx(P, 'qid').loc[F.index]
    pd.testing.assert_frame_equal(a, b)


def test_r3():
    pytest.importorskip('rdkit')
    out = relx(table(), 'qid', parts=('r3',))
    assert list(out.columns) == R_3
    assert out.loc[0, 'rx__tan_lead'] == 1.0 and out.loc[1, 'rx__tan_lead'] == 1.0     # stereo 除去で同じ FP
    assert out.loc[0, 'rx__n_near'] == 1 and out.loc[1, 'rx__n_near'] == 1 and out.loc[2, 'rx__n_near'] == 0
    assert np.isnan(out.loc[8, 'rx__tan_lead']) and np.isnan(out.loc[8, 'rx__n_near'])   # 読めない SMILES
    np.testing.assert_array_equal(out['rx__A_grp_rank'].values, [1, 2, 1, 2, 1, 2, 3, 4, 5])
