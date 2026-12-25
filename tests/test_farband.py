"""PROP-138 段 1: 遠い帯の器 (src/casmi/farband.py) を作り物の腕で確かめる。近さの表 (data/processed/p138/farband_ev1.parquet) が無ければ飛ばす。
判定の器との一致 (T1)・next-moves の再現 (T4)・judge の出力の byte 一致 (T5) は scripts/p138/s1.py (p138-s1) が実データで確かめる。"""
import os

import numpy as np
import pandas as pd
import pytest

from casmi import farband as FB

pytestmark = pytest.mark.skipif(not os.path.exists(FB.TC_PATH), reason='近さの表が無い (scripts/p138/build_tc_table.py)')


def frame(seed=0):
    T = FB.load_tc().reset_index()
    rng = np.random.default_rng(seed)
    b = rng.uniform(0, 1, len(T)) * (rng.uniform(size=len(T)) < 0.8)
    return T[['molecule_id', 'layer', 'cl', 'tc_up']].assign(b=b)


def test_load_tc_asserts(tmp_path):
    T = FB.load_tc()
    assert len(T) == FB.N_EV1 and T.tc_up.between(0, 1).all()
    with pytest.raises(AssertionError):
        FB.load_tc(['E_does_not_exist'])
    with pytest.raises(AssertionError):
        FB.load_tc(path=str(tmp_path / 'none.parquet'))
    bad = FB.load_tc().reset_index()
    bad.loc[0, 'tc_up'] = np.nan
    p = tmp_path / 'bad.parquet'; bad.to_parquet(p)
    with pytest.raises(AssertionError):
        FB.load_tc(path=str(p))


def test_band_edges():
    tc = np.array([0.0, 0.3999, 0.40, 0.55, 0.6999, 0.70, 0.85, 1.0])
    assert list(FB.band_of(tc)) == ['<0.40', '<0.40', '0.40-0.55', '0.55-0.70', '0.55-0.70', '0.70-0.85', '>=0.85', '>=0.85']
    assert list(FB.band_of(tc, right=True)) == ['<0.40', '<0.40', '<0.40', '0.40-0.55', '0.55-0.70', '0.55-0.70', '0.70-0.85', '>=0.85']


def test_identity_and_all_far():
    X = frame()
    X['a'] = X.b
    R = FB.band_contrast(X, 'a', 'b', tc=X.tc_up.values)
    assert R['D_far']['pt'] == 0 and R['A']['pt'] == 0 and R['reading']['far'] == '—'
    X['a'] = np.clip(X.b + 0.1, 0, 1)
    R = FB.band_contrast(X, 'a', 'b', cut=1.01, tc=X.tc_up.values)       # 全分子を遠い帯に → D_far = A、A + 0.2·C1 = D_EV1 (T1)
    assert abs(R['D_far']['pt'] - R['A']['pt']) < 1e-12
    assert abs(R['A']['pt'] + 0.2 * R['cells']['C1']['all']['pt'] - R['D_EV1']['pt']) < 1e-12
    assert abs(R['D_far']['lo'] - R['A']['lo']) < 1e-12 and abs(R['F_minus_A']['hi']) < 1e-12


def test_reading_gain_and_loss():
    X = frame(1)
    far2 = (X.tc_up < FB.CUT) & X.layer.isin(['C2a', 'C2b'])
    X['a'] = X.b + 0.03 * far2                                               # 遠い帯の C2 だけに得 → D_EV1 は小さい、D_far は大きい
    R = FB.band_contrast(X, 'a', 'b', tc=X.tc_up.values, d_ev1_verdict='tie')
    assert R['D_far']['pt'] > FB.LINE_FAR and R['D_far']['lo_s'] > 0 and R['reading']['far'] == '遠い帯で得'
    assert R['reading']['specific'].startswith('遠い帯に偏る')
    X['a'] = X.b + 0.05 * (~far2) - 0.05 * far2                             # 近い帯で得・遠い帯で損
    R = FB.band_contrast(X, 'a', 'b', tc=X.tc_up.values, d_ev1_verdict='positive')
    assert R['D_far']['hi_s'] < 0 and R['reading']['far'] == '遠い帯で損'
    R = FB.band_contrast(X, 'a', 'b', tc=X.tc_up.values, d_ev1_verdict='tie')
    assert R['reading']['far'] == '—'


def test_small_far_cell_asserts():
    X = frame()
    X['a'] = X.b
    tc = np.where(X.layer == 'C2b', 0.99, X.tc_up)
    tc[np.where(X.layer == 'C2b')[0][:5]] = 0.1                              # C2b の遠い帯 5 分子 → 読まない
    with pytest.raises(AssertionError):
        FB.band_contrast(X, 'a', 'b', tc=tc)


def test_seed_tau():
    X = frame(2)
    rng = np.random.default_rng(3)
    PA = np.clip(X.b.values[None] + rng.normal(0, 0.02, (8, len(X))), 0, 1); PB = np.clip(X.b.values[None] + rng.normal(0, 0.02, (8, len(X))), 0, 1)
    X['a'] = PA.mean(0); X['bb'] = PB.mean(0)
    R = FB.band_contrast(X, 'a', 'bb', tc=X.tc_up.values, seeds=(PA, PB))
    assert R['tau']['src'] == 'seed' and R['tau']['D_far'] > 0
    assert R['D_far']['hi_s'] - R['D_far']['lo_s'] > 2 * 1.96 * R['D_far']['se'] - 1e-12


def test_specificity_whole_c2():
    """C2 全体で一様に損・C1 で得 (D − C 型) → 「遠い帯で損」だが遠い帯に特有でないと添える (考察レビュー B1)"""
    X = frame(4)
    c2 = X.layer.isin(['C2a', 'C2b']).values
    X['a'] = X.b + 0.2 * (~c2) - 0.04 * c2
    R = FB.band_contrast(X, 'a', 'b', tc=X.tc_up.values, d_ev1_verdict='positive')
    assert R['reading']['far'] == '遠い帯で損'
    assert R['reading']['specific'] == 'C2 全体でも同じ向き、遠い帯に偏らない'
    assert '偏らない' in FB.summary_line(R)
