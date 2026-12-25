"""PROP-002 の部品 (質量窓・fingerprint・MetFrag-lite・bin cosine・前処理) の単体テスト。"""
import numpy as np
import pandas as pd
import pytest

from casmi.channels.metfrag import explained, fragment_masses, ion_masses
from casmi.channels.spectral import build_matrix, query_dense
from casmi.fp import ecfp4_bits, pack, tanimoto, tanimoto_matrix
from casmi.pool import ADDUCT_SHIFT, MassIndex, merge_pools, neutral_mass, truth_keyset
from casmi.spectra import preprocess


def test_neutral_mass_unknown_adduct_is_nan():
    m = neutral_mass(np.array([181.0707, 181.0707]), ["[M+H]+", "[M+foo]+"])
    assert m[0] == pytest.approx(181.0707 - ADDUCT_SHIFT["[M+H]+"])
    assert np.isnan(m[1])


def test_mass_window_union_and_ppm():
    pool = merge_pools(pd.DataFrame({"key": list("abcd"), "smiles": list("CCOC"), "formula": "x",
                                     "mass": [100.0, 100.0009, 100.002, 200.0], "group_id": -1}))
    idx = MassIndex(pool)
    w = idx.window(np.array([100.0]), ppm=10)  # ±0.001 Da
    assert set(pool.loc[w, "key"]) == {"a", "b"}
    w2 = idx.window(np.array([100.0, 200.0]), ppm=10)
    assert set(pool.loc[w2, "key"]) == {"a", "b", "d"}
    assert len(idx.window(np.array([np.nan]))) == 0


def test_merge_pools_first_wins():
    a = pd.DataFrame({"key": ["k"], "smiles": ["C"], "formula": "CH4", "mass": [16.0], "group_id": 1})
    b = pd.DataFrame({"key": ["k"], "smiles": ["C"], "formula": "CH4", "mass": [16.0], "group_id": -1})
    assert merge_pools(a, b)["group_id"].tolist() == [1]


def test_truth_keyset_multi():
    ks = truth_keyset("CCO,OCC")
    assert len(ks) == 1
    assert len(truth_keyset("CCO,CCN")) == 2


def test_tanimoto_identity_and_disjoint():
    a = pack(ecfp4_bits("c1ccccc1O"))
    b = pack(ecfp4_bits("CCCCCCCC"))
    B = np.stack([a, b])
    t = tanimoto(a, B)
    assert t[0] == pytest.approx(1.0) and t[1] < 0.2
    M = tanimoto_matrix(B, B)
    assert np.allclose(np.diag(M), 1.0) and M[0, 1] == pytest.approx(t[1])


def test_metfrag_fragments_contain_whole_and_simple_cut():
    f = fragment_masses("CCO")  # 全体 46.04, CH3 15.02, CH2OH 31.02, C2H5 29.04, OH 17.00
    assert any(abs(f - 46.0419) < 1e-3)
    assert any(abs(f - 15.0235) < 1e-3) and any(abs(f - 31.0184) < 1e-3)
    ions = ion_masses(f, positive=True)
    v, n = explained(np.array([31.0184 + 1.00728, 70.0]), np.array([1.0, 1.0]), 47.049, ions)
    assert n == 1 and v == pytest.approx(0.5)


def test_metfrag_ring_pair_cut():
    # シクロヘキサン: 環結合 2 本の切断でのみ断片ができる (C1-C5 等)
    f = fragment_masses("C1CCCCC1")
    assert any(abs(f - 14.01565) < 1e-3)  # CH2


def test_bin_cosine_self_is_one_and_2grid_tolerates_boundary():
    from casmi.channels.spectral import OFFSETS, cosine_2grid

    mz = np.array([100.0, 150.0, 200.0, 120.0, 130.0], np.float32)
    it = np.array([1.0, 2.0, 3.0, 1.0, 1.0], np.float32)
    off = np.array([0, 3, 5])
    prec = np.array([250.0, 140.0])
    Rs = {o: build_matrix(mz, it, off, prec, nl=False, offset=o) for o in OFFSETS}
    s = cosine_2grid(Rs, [mz[:3]], [it[:3]], [250.0], nl=False).ravel()
    assert s[0] == pytest.approx(1.0, abs=1e-5) and s[1] == pytest.approx(0.0)
    # bin 境界 (100.005) をまたぐ 0.2 mDa のずれ: 格子 0 では割れるが格子 0.5 で一致する
    R1 = {o: build_matrix(np.array([100.0049], np.float32), np.array([1.0], np.float32), np.array([0, 1]),
                          np.array([250.0]), nl=False, offset=o) for o in OFFSETS}
    q = cosine_2grid(R1, [np.array([100.0051], np.float32)], [np.array([1.0], np.float32)], [250.0], nl=False)
    assert q.ravel()[0] == pytest.approx(1.0, abs=1e-5)
    # 同一の bin 化をされない別 spectrum とは 1.0 の同点にならない
    assert (s <= 1.0 + 1e-6).all()


def test_preprocess_rules():
    mz = np.array([50.0, 100.0, 300.0, 305.0])
    it = np.array([0.005, 1.0, 0.5, 0.9])
    m, i = preprocess(mz, it, precursor_mz=302.0)
    assert m.tolist() == [100.0, 300.0]  # 1% 未満と precursor + 2 Da 超を除去
    assert i[0] == pytest.approx(1.0) and i[1] == pytest.approx(np.sqrt(0.5))


def test_coconut_charged_form_does_not_shadow_neutral():
    """回帰 (PROP-002 天井表): flavylium 陽イオンと中性 myricetin は同じ metric_key。中性を残し、質量は中性換算。"""
    import importlib.util
    from pathlib import Path

    from casmi.pool import dedupe_prefer_neutral

    spec = importlib.util.spec_from_file_location(
        "build_coconut", Path(__file__).resolve().parent.parent / "scripts" / "build_coconut.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    cation = bc._one("O=C1c2c(O)cc(O)cc2[O+]=C(c2cc(O)c(O)c(O)c2)C1O")
    neutral = bc._one("O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12")
    assert cation[0] == neutral[0]                     # 同じ key
    assert cation[4] == 1 and neutral[4] == 0
    assert cation[3] == pytest.approx(neutral[3], abs=1e-3)  # 中性換算で質量が揃う
    df = pd.DataFrame([cation, neutral], columns=["key", "smiles", "formula", "mass", "charge"])
    kept = dedupe_prefer_neutral(df)
    assert len(kept) == 1 and kept["charge"].iloc[0] == 0


def test_fpnet_loglik_prefers_matching_bits():
    from casmi.fp import loglik

    logits = np.array([5.0, -5.0, 5.0, -5.0], np.float32)
    bits = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 0]], bool)
    ll = loglik(logits, bits)
    assert ll[0] > ll[2] > ll[1]
    p = 1 / (1 + np.exp(-logits))
    ref = np.log(np.where(bits[0], p, 1 - p)).sum()
    assert ll[0] == pytest.approx(ref, rel=1e-5)


def test_bin_cosine_no_saturated_ties_regression():
    """回帰 (PROP-002 identity control): 旧実装 (query だけ隣 bin に広げ、広げる前のノルムで割って 1 で clip) は
    bin 境界付近の peak で cos > 1 → clip で、別の参照と 1.0 の同点を作っていた。自分と同じ参照だけが 1 になること。"""
    from casmi.channels.spectral import OFFSETS, cosine_2grid

    q_mz = np.array([100.0049, 200.0049], np.float32)
    ref_mz = np.array([100.0049, 200.0049,            # 自分と同一
                       100.0049, 200.0049, 300.0], np.float32)  # 余分な peak を持つ別 spectrum
    ref_it = np.ones(5, np.float32)
    Rs = {o: build_matrix(ref_mz, ref_it, np.array([0, 2, 5]), np.array([400.0, 400.0]), nl=False, offset=o)
          for o in OFFSETS}
    s = cosine_2grid(Rs, [q_mz], [np.ones(2, np.float32)], [400.0], nl=False).ravel()
    assert s[0] == pytest.approx(1.0, abs=1e-5)
    assert s[1] < 0.9


def test_verify_assets_detects_mismatch(tmp_path):
    """提出 NB の資産照合 (R-2 I2): sha256 不一致・欠落で止まる。"""
    import hashlib

    from casmi.a_infer import verify_assets

    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    man = {"sha256": {"a.bin": hashlib.sha256(b"abc").hexdigest()}}
    assert verify_assets(tmp_path, man) == 1
    f.write_bytes(b"abd")
    with pytest.raises(AssertionError, match="不一致"):
        verify_assets(tmp_path, man)
    with pytest.raises(AssertionError, match="欠落"):
        verify_assets(tmp_path, {"sha256": {"b.bin": "0"}})
