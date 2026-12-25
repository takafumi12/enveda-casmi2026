"""ZPOPW (知名度の重み直しの併記、src/casmi/zpopw.py、評価プロトコル §4.0.4) の器を確かめる。
重みの表 (data/processed/zpopw/ev1_w.parquet) か遠い帯の表が無ければ飛ばす。
既存の LB の対で重みなしの読みが判定の evidence と一致することは scripts/zpopw/lb_pairs.py (zpopw-weights) が実データで確かめる。"""
import os

import numpy as np
import pandas as pd
import pytest

from casmi import farband as FB
from casmi import zpopw as ZP
from casmi.judge import BootV114

pytestmark = pytest.mark.skipif(not (os.path.exists(ZP.W_PATH) and os.path.exists(FB.TC_PATH)),
                                reason='重みの表か遠い帯の表が無い (scripts/zpopw/build_weights.py)')


def frame(seed=0):
    T = FB.load_tc().reset_index()
    rng = np.random.default_rng(seed)
    b = rng.uniform(0, 1, len(T)) * (rng.uniform(size=len(T)) < 0.8)
    a = np.clip(b + rng.normal(0, 0.1, len(T)) * (rng.uniform(size=len(T)) < 0.3), 0, 1)
    return T[['molecule_id', 'layer', 'cl']].assign(a=a, b=b)


def test_weights_table_sha_and_shape(tmp_path):
    T = ZP.load_w()
    assert len(T) == ZP.N_EV1 and ZP.table_sha(T.reset_index()) == ZP.SHA_W
    assert (T.w[T.layer == 'C1'] == 1).all() and (T.w[T.kind == 'no_tpop'] == 1).all()
    for c in ('C2a', 'C2b'):                                     # 重み直した分子の重みは層の中で平均 1 (和 = 分子の数)
        w = T.w[(T.layer == c) & (T.kind == 'reweighted')]
        assert abs(w.mean() - 1) < 1e-9
    bad = T.reset_index().copy()
    bad.loc[bad.layer == 'C2a', 'w'] = bad.loc[bad.layer == 'C2a', 'w'].values[::-1]   # 別の表 → sha で落ちる
    p = tmp_path / 'bad.parquet'; bad.to_parquet(p)
    with pytest.raises(AssertionError, match='sha'):
        ZP.load_w(path=str(p))
    with pytest.raises(AssertionError):
        ZP.load_w(['E_does_not_exist'])


def test_identity_all_ones_matches_unweighted_judge():
    """全部 w = 1 なら D_EV1^w = D_EV1 で、点・bootstrap の SE とも判定の器 (BootV114 の層ごとの平均の重み和) と全桁一致"""
    X = frame()
    R = ZP.contrast(X, 'a', 'b', w=np.ones(len(X)), sha=None)
    d = (X.a - X.b).values; lay = X.layer.values
    reps = {}
    for c in ZP.LAY:
        mk = lay == c
        reps[c] = BootV114(X.cl.values[mk].astype(str), ZP.NB, ZP.BSEED).mean(d[mk])
        assert R['cells'][c]['raw']['pt'] == R['cells'][c]['w']['pt']
        assert abs(R['cells'][c]['raw']['pt'] - d[mk].mean()) < 1e-15
        assert np.isclose(R['cells'][c]['raw']['se'], reps[c].std(), rtol=0, atol=1e-15)
    Db = sum(ZP.W[c] * reps[c] for c in ZP.W)
    pt = sum(ZP.W[c] * d[lay == c].mean() for c in ZP.W)
    assert abs(R['D_EV1']['pt'] - pt) < 1e-15 and R['D_EV1w']['pt'] == R['D_EV1']['pt']
    assert np.isclose(R['D_EV1']['se'], Db.std(), rtol=0, atol=1e-15) and R['D_EV1w']['se'] == R['D_EV1']['se']
    assert R['Dw_minus_D']['pt'] == 0 and R['Dw_minus_D']['lo'] == 0 and R['Dw_minus_D']['hi'] == 0


def test_weighted_point_and_extra_from():
    X = frame(1)
    T = ZP.load_w(X.molecule_id)
    R = ZP.contrast(X, 'a', 'b')                                 # 既定 = 固定の表 (sha を確かめる)
    d = (X.a - X.b).values; lay = X.layer.values
    for c in ('C2a', 'C2b'):
        mk = lay == c
        assert abs(R['cells'][c]['w']['pt'] - np.average(d[mk], weights=T.w.values[mk])) < 1e-12
        assert R['cells'][c]['ess'] < mk.sum()
    assert R['cells']['C1']['w']['pt'] == R['cells']['C1']['raw']['pt']
    assert R['tau']['D'] == ZP.TAU_D_EV1
    ex = {'D_EV1x': dict(se=0.003, s=0.005), 'C2a': dict(se=0.01, s=0.0125)}
    R2 = ZP.read(X.molecule_id, lay, X.a.values, X.b.values, extra_from=ex)
    assert abs(R2['tau']['D'] - 0.004) < 1e-12 and abs(R2['tau']['C2a'] - 0.0075) < 1e-12 and R2['tau']['C2b'] is None
    assert abs(R2['D_EV1w']['s'] - np.hypot(R2['D_EV1w']['se'], 0.004)) < 1e-12
    assert abs(R2['D_EV1w']['pt'] - R['D_EV1w']['pt']) < 1e-15


def test_band_index_right_closed():
    p = np.array([0.69, 1.0, 1.0001, 4.0, 6.5, 6.51, 11.0, 20.0])
    assert list(ZP.band_index(p)) == list(pd.cut(p, ZP.BINS, labels=False))
    with pytest.raises(AssertionError):
        ZP.band_index([np.nan])
