"""封印の器 (PROP-134 考察レビュー S4): 学習の問いの集合を FC1・EV1 に塊の単位 (key・塊・Tc ≥ 0.85) で守る"""
import pandas as pd
import pytest

import casmi.roles as R

# 合成の台帳: final 1 つ (塊 c1)・dev 1 つ (塊 c2)・sim 2 つ (c1 の兄弟 1 つ・離れた 1 つ)・upstream 1 つ (塊なし)
_S = pd.DataFrame(dict(
    key=['FIN', 'DEV', 'SIBF', 'FAR', 'UP'],
    smiles_orig=['CCCCCCCCO', 'c1ccc2ccccc2c1O', 'CCCCCCCCN', 'CC(=O)Nc1ccc(O)cc1', 'OCC(O)CO'],
    cluster=['c1', 'c2', 'c1', 'c3', None],
    role=['final', 'dev', 'sim', 'sim', 'upstream'],
))


@pytest.fixture(autouse=True)
def fake_roles(monkeypatch):
    monkeypatch.setattr(R, '_all_structs', lambda: _S)
    R._sealed_fps.cache_clear()
    yield
    R._sealed_fps.cache_clear()


def test_key_hit():
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries(['FAR', 'FIN'], 't')
    with pytest.raises(R.SealedError):
        R.assert_sealed_queries(['DEV'], 't')            # 既定で EV1 (dev) も守る
    R.assert_no_final(['DEV', 'FAR'], 't')               # FC1 だけの器は dev を通す


def test_cluster_sibling():
    with pytest.raises(R.SealedError, match='塊'):
        R.assert_no_final(['SIBF'], 't')


def test_tc_neighbor_outside_ledger():
    # 台帳に居ない key は SMILES が要る。FIN と Tc ≥ 0.85 の近傍は止める
    with pytest.raises(R.SealedError, match='SMILES'):
        R.assert_sealed_queries(['NEW'], 't')
    with pytest.raises(R.SealedError, match='Tc'):
        R.assert_sealed_queries(['NEW'], 't', smiles={'NEW': 'CCCCCCCCO'})
    r = R.assert_sealed_queries(['FAR', 'UP', 'NEW2'], 't', smiles={'NEW2': 'c1ccncc1'})
    assert r['n_tc_checked'] == 3 and r['n_in_roles'] == 2
