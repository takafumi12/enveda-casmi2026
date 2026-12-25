"""PROP-137 §2.4 の封印の例外 (交差 cross_only・全学習 final_train) と重みの sha の台帳。負の検査 9 つ + 正の確かめ"""
import shutil

import pandas as pd
import pytest

import casmi.roles as R

_S = pd.DataFrame(dict(
    key=['NP1', 'NP2', 'NP3', 'NP4', 'DSIB', 'DEV', 'FIN', 'FAR'],
    smiles_orig=['c1ccccc1CCO', 'CC(C)CCCC(C)C', 'OC(=O)c1ccccc1O', 'C1CCNCC1', 'c1ccccc1CCN',
                 'c1ccc2ccccc2c1O', 'CCCCCCCCO', 'CC(=O)Nc1ccc(O)cc1'],
    cluster=['n1', 'n2', 'n3', 'n4', 'n1', 'c2', 'c1', 'c3'],
    role=['dev'] * 6 + ['final', 'sim'],
))
NP = frozenset(['NP1', 'NP2', 'NP3', 'NP4'])
CX = R.CrossSplit('p137-npx-r1', 0, frozenset(['NP1', 'NP2']), frozenset(['NP3', 'NP4']))
FT = R.FinalTrain(NP)
REG = {}


@pytest.fixture(autouse=True)
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(R, '_all_structs', lambda: _S)
    monkeypatch.setattr(R, 'np_keys', lambda: NP)
    REG.clear()
    REG.update(cross_splits={'p137-npx-r1/0': CX.sha()}, final_trains={'final': FT.sha()}, weights={})
    monkeypatch.setattr(R, '_registry', lambda: REG)
    monkeypatch.setattr(R, 'WEIGHTS_ADDED', tmp_path / 'added.jsonl')
    R._sealed_fps.cache_clear()
    yield
    R._sealed_fps.cache_clear()


def _w(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return p


def test_cross_passes_and_returns_near():
    r = R.assert_sealed_queries_x(['NP1', 'NP2', 'FAR'], 't', cross=CX)
    assert r['near'] == ['DSIB'] and r['n_np_passed'] == 2 and r['exception'] == 'cross_only'
    with pytest.raises(R.SealedError):           # 例外なしでは np も落ちる
        R.assert_sealed_queries(['NP1'], 't')


# ---- 交差 4
def test_neg1_no_split_id_or_unregistered():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(['NP1'], 't', cross=R.CrossSplit('', 0, CX.train_np, CX.score_np))
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(['NP1'], 't', cross=R.CrossSplit('p137-npx-r9', 0, CX.train_np, CX.score_np))


def test_neg2_score_side_key_in_training():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(['NP1', 'NP3'], 't', cross=CX)


def test_neg3_non_np_ev1_key():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(['NP1', 'DEV'], 't', cross=CX)
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(['NP1', 'FIN'], 't', cross=CX)


def test_neg4_cross_only_weight_not_exportable(tmp_path):
    p = _w(tmp_path, 'C_crossonly_r1h0.txt', 'tree cross')
    R.register_weight(p, 'cross_only', learned=CX.train_np, near={'DSIB'})
    with pytest.raises(R.SealedError):
        R.assert_exportable(p)
    q = tmp_path / 'renamed.txt'
    shutil.copy(p, q)                              # 名前と添え書きを外しても sha で cross_only
    with pytest.raises(R.SealedError):
        R.assert_exportable(q)


# ---- 全学習 3
def test_neg5_unregistered_final():
    REG['final_trains'] = {}
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(list(NP), 't', final=FT)


def test_neg6_final_with_non_np_key():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(list(NP), 't', final=R.FinalTrain(NP | {'DEV'}))


def test_neg7_final_train_scores_np(tmp_path):
    r = R.assert_sealed_queries_x(list(NP) + ['FAR'], 't', final=FT)
    assert r['near'] == ['DSIB']
    p = _w(tmp_path, 'C_finaltrain.txt', 'tree final')
    R.register_weight(p, 'final_train', learned=NP, near=set(r['near']))
    assert R.assert_exportable(p) == 'final_train'
    assert R.assert_scorable(p, ['DEV'], learned=NP, near=set(r['near'])) == 'final_train'
    for bad in (['NP3'], ['DSIB']):
        with pytest.raises(R.SealedError):
            R.assert_scorable(p, bad, learned=NP, near=set(r['near']))


# ---- sha の写し 1
def test_neg8_copied_final_without_sidecar(tmp_path):
    p = _w(tmp_path, 'C_finaltrain.txt', 'tree final')
    R.register_weight(p, 'final_train', learned=NP, near={'DSIB'})
    q = tmp_path / 'old_C.txt'
    shutil.copy(p, q)                              # 添え書きなし・別名
    with pytest.raises(R.SealedError):
        R.assert_scorable(q, ['NP1'], learned=NP, near={'DSIB'})
    with pytest.raises(R.SealedError):
        R.assert_scorable(q, ['NP1'])               # 集合を渡さなくても落ちる
    _w(tmp_path, 'edited.txt', 'tree final edited')
    with pytest.raises(R.SealedError):            # 中身を替えた写しは台帳に無い
        R.assert_scorable(tmp_path / 'edited.txt', ['DEV'])


# ---- OOF 1
def test_neg9_oof_es_only_rows():
    df = pd.DataFrame(dict(key=['NP1', 'DEV'], p=[0.1, 0.2], oof_es_only=[True, False]))
    with pytest.raises(R.SealedError):
        R.reject_oof_es_only(df)
    R.reject_oof_es_only(df[~df.oof_es_only])


# ---- 他の決まり
def test_cross_and_final_together():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_x(['NP1'], 't', cross=CX, final=FT)


def test_score_side_near_breaks_split():
    s2 = _S.copy()
    s2.loc[s2.key == 'NP3', 'cluster'] = 'n1'      # 採点側の np が学習側と同じ塊 = K-split の破れ
    R._sealed_fps.cache_clear()
    import casmi.roles as RR
    RR._all_structs = lambda: s2
    try:
        with pytest.raises(R.SealedError):
            R.assert_sealed_queries_x(['NP1', 'NP2'], 't', cross=CX)
    finally:
        RR._all_structs = lambda: _S


def test_legacy_and_unknown(tmp_path):
    p = _w(tmp_path, 'A_prime.txt', 'tree legacy')
    REG['weights'] = {R.file_sha(p): dict(kind='legacy_ok', name='A_prime.txt')}
    assert R.assert_exportable(p) == 'legacy_ok' and R.assert_scorable(p, ['NP1']) == 'legacy_ok'
    with pytest.raises(R.SealedError):
        R.assert_exportable(_w(tmp_path, 'unknown.txt', 'tree ?'))
    q = _w(tmp_path, 'A_crossonly_x.txt', 'tree legacy')   # 名前の印が sha の扱いと違う
    with pytest.raises(R.SealedError):
        R.assert_exportable(q)
