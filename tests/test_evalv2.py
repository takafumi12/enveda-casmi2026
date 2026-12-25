"""評価プロトコル v2 (casmi.evalv2) の単体テスト。"""
import numpy as np
import pandas as pd
import pytest

from casmi.evalv2 import (Source, aggregate_over_extractions, coverage_keys, loss_decomposition, natural_table,
                          paired, panel_metrics, ranks_from_candidates, truth_rank_from_candidates)
from casmi.metric import metric_key

SMI = ["CCO", "CCN", "CCC", "c1ccccc1O"]
KEYS = [metric_key(s) for s in SMI]
OTHER = metric_key("CCCCCC")


def _queries():
    return pd.DataFrame({"set": ["J-alt"] * 4, "truth_smiles": SMI}, index=[f"J-alt:m{i}" for i in range(4)])


def _cands(src_truth="db", forced_for=()):
    rows = []
    for i, k in enumerate(KEYS):
        qid = f"J-alt:m{i}"
        rows.append((qid, OTHER, 1, "db"))
        rows.append((qid, k, 2, "forced" if qid in forced_for else src_truth))
    return pd.DataFrame(rows, columns=["qid", "key", "pos", "source"])


def test_spectral_derived_sources_drop_j_structures():
    j = {KEYS[0], KEYS[1]}
    srcs = [Source("lib", "spectral_derived", frozenset(KEYS)), Source("db", "structure_db", frozenset([KEYS[1]]))]
    cover, removed = coverage_keys(srcs, j)
    assert removed == {"lib": 2}
    assert KEYS[0] not in cover          # spectral 由来の J 構造は被覆にしない
    assert KEYS[1] in cover              # 構造 DB 由来なら J 構造でも被覆
    with pytest.raises(AssertionError):
        coverage_keys(srcs, set())       # J の key が空なら規則が空振り → 停止


def test_class1_reference_only_for_jc1():
    j = {KEYS[0]}
    srcs = [Source("db", "structure_db", frozenset([KEYS[2]])), Source("ref", "class1_reference", frozenset([KEYS[0]]))]
    assert KEYS[0] not in coverage_keys(srcs, j, "J-alt")[0]
    assert KEYS[0] in coverage_keys(srcs, j, "J-c1")[0]


def test_forced_rows_in_covered_molecules_stop():
    """R-2 B5: 被覆内の分子に強制挿入行があれば止まる。被覆外の分子の強制挿入は許す (0 点になるだけ)。"""
    q = _queries()
    cover = frozenset(KEYS[:2])
    r = ranks_from_candidates(_cands(), q, "J-alt", cover, {"db"})
    assert r.tolist() == [2, 2, 2, 2]
    ranks_from_candidates(_cands(forced_for={"J-alt:m3"}), q, "J-alt", cover, {"db"})  # m3 は被覆外 → 可
    with pytest.raises(AssertionError, match="強制挿入"):
        ranks_from_candidates(_cands(forced_for={"J-alt:m0"}), q, "J-alt", cover, {"db"})
    with pytest.raises(AssertionError, match="宣言していない"):
        ranks_from_candidates(_cands(src_truth="pubchem"), q, "J-alt", cover, {"db"})


def test_missing_molecules_stop_not_zero():
    """R-2 R9: 候補表・順位表から抜けた分子を黙って 0 点にしない。"""
    q = _queries()
    c = _cands()
    with pytest.raises(AssertionError, match="候補表に無い"):
        ranks_from_candidates(c[c["qid"] != "J-alt:m1"], q, "J-alt", frozenset(KEYS), {"db"})
    with pytest.raises(AssertionError, match="順位表に無い"):
        natural_table(q, pd.Series([1, 1, 1], index=q.index[:3]), frozenset(KEYS), "J-alt")


def test_uncovered_molecules_score_zero_even_if_ranked():
    q = _queries()
    ranks = pd.Series([1, 2, 1, 0], index=q.index)
    cover = frozenset([KEYS[0], KEYS[1]])
    t = natural_table(q, ranks, cover, "J-alt")
    assert t["rr"].tolist() == [1.0, 0.5, 0.0, 0.0]   # m2 は rank 1 でも被覆外なので 0
    d = loss_decomposition(t)
    assert d["n_by_stage"]["L1"] == 2 and d["identity_gap"] < 1e-12
    assert d["share"]["L1"] == pytest.approx(0.5)


def test_paired_gain_dilution_fixed_and_extraction_mean():
    q = _queries()
    a = pd.Series([1, 1, 3, 0], index=q.index)
    b = pd.Series([2, 1, 1, 1], index=q.index)
    ca = frozenset(KEYS[:2])
    cb = frozenset(KEYS[:3])               # B は候補源を足して m2 を新たに被覆
    r = paired(q, a, b, ca, cb)
    assert r["n_newly_covered"] == 1
    assert r["gain"] == pytest.approx(1.0 / 4)        # m2: 0 → 1
    assert r["dilution"] == pytest.approx(-0.5 / 4)   # m0: 1 → 0.5
    assert r["diff"] == pytest.approx(r["gain"] + r["dilution"])
    assert r["fixed_mrr_given_c_diff"] == pytest.approx(-0.25)  # 固定被覆 (m0, m1) の上の差
    r2 = paired(q, a, a, ca, ca)
    agg = aggregate_over_extractions({"t0": r, "t1": r2}, np.random.default_rng(0))
    assert agg["diff"] == pytest.approx(r["diff"] / 2)


def test_panel_metrics_fixed_cover_and_truth_rank_from_candidates():
    q = _queries()
    cands = pd.DataFrame({"qid": ["J-alt:m0", "J-alt:m0", "J-alt:m1"], "key": [KEYS[3], KEYS[0], KEYS[1]], "pos": [1, 2, 1]})
    r = truth_rank_from_candidates(cands, q)
    assert r.tolist() == [2, 1, 0, 0]
    m = panel_metrics(q, r, frozenset(KEYS), frozenset(KEYS[:2]), "J-alt")
    assert m["n_fixed_cover"] == 2
    assert m["mrr_given_c_fixed"] == pytest.approx(0.75)
    assert m["natural_mrr25"] == pytest.approx(1.5 / 4)
