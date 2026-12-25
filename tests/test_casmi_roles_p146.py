"""PROP-146 §2.4 の封印の例外 (491 の k 割りの交差 CrossSplitK・全学習 FinalTrainU・146 の重みの台帳) の正と負の検査。
137 の経路の回帰 (割り 10 本・全学習・NP_full@R の重み) は実データの台帳で scripts/p146/k5_split.py の §6 が確かめる (evidence p146-s0/k5_split.json の p137_regression)"""
import json
import shutil

import pandas as pd
import pytest

import casmi.roles as R

_S = pd.DataFrame(dict(
    key=['NP1', 'NP2', 'U1', 'U2', 'DSIB', 'DEV', 'FIN', 'FAR'],
    smiles_orig=['c1ccccc1CCO', 'CC(C)CCCC(C)C', 'OC(=O)c1ccccc1O', 'C1CCNCC1', 'c1ccccc1CCN',
                 'c1ccc2ccccc2c1O', 'CCCCCCCCO', 'CC(=O)Nc1ccc(O)cc1'],
    cluster=['n1', 'n2', 'u1', 'u2', 'n1', 'c2', 'c1', 'c3'],
    role=['dev'] * 6 + ['final', 'sim'],
))
NP = frozenset(['NP1', 'NP2'])
UN = frozenset(['U1', 'U2'])
UNI = NP | UN
CK = R.CrossSplitK('p146-u5-r1', 2, 0, frozenset(['NP1', 'U1']), frozenset(['NP2', 'U2']), UNI)
FU = R.FinalTrainU(UNI, UNI)
REG = {}


@pytest.fixture(autouse=True)
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(R, '_all_structs', lambda: _S)
    monkeypatch.setattr(R, 'np_keys', lambda: NP)
    monkeypatch.setattr(R, 'unused_keys', lambda: UN)
    monkeypatch.setattr(R, 'learnable_keys_p146', lambda: UNI)
    REG.clear()
    REG.update(cross_splits={'p146-u5-r1/f0': CK.sha()}, final_trains={'final': FU.sha()})
    monkeypatch.setattr(R, '_registry_p146', lambda: REG)
    monkeypatch.setattr(R, '_registry', lambda: dict(weights={}))
    monkeypatch.setattr(R, 'WEIGHTS_ADDED', tmp_path / 'added137.jsonl')
    monkeypatch.setattr(R, 'WEIGHTS_ADDED_P146', tmp_path / 'added146.jsonl')
    R._sealed_fps.cache_clear()
    yield
    R._sealed_fps.cache_clear()


def _w(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return p


# ---- 正
def test_pos_cross_passes_np_and_unused():
    r = R.assert_sealed_queries_k(['NP1', 'U1', 'FAR'], 't', cross=CK)
    assert r['near'] == ['DSIB'] and r['n_np_passed'] == 1 and r['n_unused_passed'] == 1 and r['exception'] == 'cross_only_k'
    with pytest.raises(R.SealedError):           # 例外なしでは未使用も落ちる
        R.assert_sealed_queries(['U1'], 't')
    with pytest.raises(R.SealedError):           # 137 の例外 (np だけ) では未使用を通さない
        R.assert_sealed_queries_x(['U1'], 't', cross=R.CrossSplit('p137-npx-r1', 0, frozenset(['NP1']), frozenset(['NP2'])))


def test_pos_final_passes():
    r = R.assert_sealed_queries_k(list(UNI) + ['FAR'], 't', final=FU)
    assert r['near'] == ['DSIB'] and r['n_learn_passed'] == 4 and r['exception'] == 'final_train_u'


def test_sha_differs_from_137_form():
    c137 = R.CrossSplit('p146-u5-r1', 0, CK.train_keys, CK.score_keys)
    assert CK.sha() != c137.sha() and FU.sha() != R.FinalTrain(UNI).sha()


# ---- 負: 交差
def test_neg_unregistered_or_bad_id():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_k(['NP1'], 't', cross=R.CrossSplitK('p146-u5-r9', 2, 0, CK.train_keys, CK.score_keys, UNI))
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_k(['NP1'], 't', cross=R.CrossSplitK('', 2, 0, CK.train_keys, CK.score_keys, UNI))
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_k(['NP1'], 't', cross=R.CrossSplitK('p146-u5-r1', 2, 2, CK.train_keys, CK.score_keys, UNI))


def test_neg_score_key_in_training():
    for k in ('NP2', 'U2'):
        with pytest.raises(R.SealedError):
            R.assert_sealed_queries_k(['NP1', k], 't', cross=CK)


def test_neg_not_partition_of_universe():
    with pytest.raises(R.SealedError):           # U2 が抜けている
        R.assert_sealed_queries_k(['NP1'], 't', cross=R.CrossSplitK('p146-u5-r1', 2, 0, CK.train_keys, frozenset(['NP2']), UNI))
    with pytest.raises(R.SealedError):           # 交わりがある
        R.assert_sealed_queries_k(['NP1'], 't', cross=R.CrossSplitK('p146-u5-r1', 2, 0, CK.train_keys | {'NP2'}, CK.score_keys, UNI))


def test_neg_universe_mismatch():
    with pytest.raises(R.SealedError):           # universe が 491 (ここでは UNI) と違う = 137 の 241 だけの universe など
        R.assert_sealed_queries_k(['NP1'], 't', cross=R.CrossSplitK('p146-u5-r1', 2, 0, frozenset(['NP1']), frozenset(['NP2']), NP))


def test_neg_non_universe_ev1_or_fc1_key():
    for k in ('DEV', 'FIN'):
        with pytest.raises(R.SealedError):
            R.assert_sealed_queries_k(['NP1', k], 't', cross=CK)


def test_neg_score_side_near_train():
    s2 = _S.copy()
    s2.loc[s2.key == 'U2', 'cluster'] = 'u1'      # 採点側の未使用が学習側と同じ塊 = 割りの破れ
    import casmi.roles as RR
    old = RR._all_structs
    RR._all_structs = lambda: s2
    try:
        with pytest.raises(R.SealedError):
            R.assert_sealed_queries_k(['NP1', 'U1'], 't', cross=CK)
    finally:
        RR._all_structs = old


def test_neg_cross_and_final_together():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_k(['NP1'], 't', cross=CK, final=FU)


# ---- 負: 全学習
def test_neg_final_unregistered_or_outside():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_k(list(UNI), 't', final=R.FinalTrainU(UNI | {'DEV'}, UNI))
    REG['final_trains'] = {}
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries_k(list(UNI), 't', final=FU)


# ---- 重みの台帳
def test_weights_cross_not_exportable_final_cannot_score_universe(tmp_path):
    p = _w(tmp_path, 'C_crossonly_f0.txt', 'tree k cross')
    R.register_weight_p146(p, 'cross_only', learned=CK.train_keys, near={'DSIB'})
    with pytest.raises(R.SealedError):
        R.assert_exportable(p)
    with pytest.raises(R.SealedError):           # 学んだ側・near を採点しようとした
        R.assert_scorable(p, ['U1'], learned=CK.train_keys, near={'DSIB'})
    assert R.assert_scorable(p, ['U2', 'NP2'], learned=CK.train_keys, near={'DSIB'}) == 'cross_only'
    f = _w(tmp_path, 'C_finaltrain.txt', 'tree k final')
    R.register_weight_p146(f, 'final_train', learned=UNI, near={'DSIB'})
    assert R.assert_exportable(f) == 'final_train'
    assert R.assert_scorable(f, ['DEV'], learned=UNI, near={'DSIB'}) == 'final_train'
    for bad in (['U2'], ['NP1'], ['DSIB']):
        with pytest.raises(R.SealedError):
            R.assert_scorable(f, bad, learned=UNI, near={'DSIB'})
    row = json.loads((tmp_path / 'added146.jsonl').read_text().splitlines()[-1])
    assert row['universe'] == 'p146-491'


def test_weights_same_sha_two_kinds(tmp_path):
    p = _w(tmp_path, 'C_x.txt', 'tree same')
    R.register_weight(p, 'cross_only', learned=NP, near=set())          # 137 の追記に cross_only
    with pytest.raises(R.SealedError):
        R.register_weight_p146(p, 'final_train', learned=UNI, near=set())
    (tmp_path / 'added146.jsonl').write_text(json.dumps(dict(sha=R.file_sha(p), kind='final_train', universe='p146-491')) + '\n')
    with pytest.raises(R.SealedError):           # 2 つの台帳に別の扱いで居る
        R.weight_kind(p)


def test_weights_refused_pre_rule(tmp_path, monkeypatch):
    REG['_pre_rule'] = True
    p = _w(tmp_path, 'C_crossonly_pre.txt', 'tree pre')
    with pytest.raises(R.SealedError):
        R.register_weight_p146(p, 'cross_only', learned=CK.train_keys, near=set())


def test_weights_137_final_unchanged(tmp_path):
    """137 の final_train の行 (universe なし) は今までどおり np の 241 だけで照らす (未使用は採点できる)"""
    f = _w(tmp_path, 'NP_full_finaltrain.txt', 'tree 137 final')
    R.register_weight(f, 'final_train', learned=NP, near={'DSIB'})
    assert R.assert_scorable(f, ['U1', 'U2', 'DEV'], learned=NP, near={'DSIB'}) == 'final_train'
    with pytest.raises(R.SealedError):
        R.assert_scorable(f, ['NP1'], learned=NP, near={'DSIB'})


# ---- 台帳と ledger の照合 (_registry_p146 の本物を、台帳・ledger を tmp に向けて)
def test_registry_ledger_check(tmp_path, monkeypatch):
    monkeypatch.undo()                            # 本物の _registry_p146 を使う
    monkeypatch.setattr(R, 'learnable_keys_p146', lambda: UNI)
    reg = tmp_path / 'p146_seal_registry.json'
    reg.write_text(json.dumps(dict(universe_sha=R._sha_keys(UNI), cross_splits={}, final_trains={})))
    monkeypatch.setattr(R, 'SEAL_REG_P146', reg)
    led = tmp_path / 'ledger.jsonl'
    monkeypatch.setattr(R, '_ledger_row', lambda rid: next((json.loads(l) for l in led.read_text().splitlines()
                                                             if json.loads(l).get('id') == rid), None) if led.exists() else None)
    monkeypatch.delenv('CASMI_P146_PRE_RULE', raising=False)
    with pytest.raises(R.SealedError):           # ledger に p146-rule が無い
        R._registry_p146()
    monkeypatch.setenv('CASMI_P146_PRE_RULE', '1')
    assert R._registry_p146()['_pre_rule'] is True
    led.write_text(json.dumps(dict(id='p146-rule', seal_registry_sha='0' * 64)) + '\n')
    with pytest.raises(R.SealedError):           # 登録後は PRE_RULE を拒む
        R._registry_p146()
    monkeypatch.delenv('CASMI_P146_PRE_RULE')
    with pytest.raises(R.SealedError):           # sha の食い違い
        R._registry_p146()
    led.write_text(json.dumps(dict(id='p146-rule', seal_registry_sha=R.file_sha(reg))) + '\n')
    assert '_pre_rule' not in R._registry_p146()
    reg.write_text(json.dumps(dict(universe_sha=R._sha_keys(NP), cross_splits={}, final_trains={})))
    with pytest.raises(R.SealedError):           # universe の sha が違う
        R._registry_p146()
