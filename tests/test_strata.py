"""層の定義 strata_v1 (casmi.strata) の単体テスト。"""
import numpy as np
import pandas as pd
import pytest

from casmi.strata import (adduct_level, ce_level, compound_class, mass_level, n_peaks_level, n_spectra_level,
                          polarity_level, report, report_paired)


def test_level_functions():
    assert adduct_level(["[M+H]+", "[M+Na]+", "[M+H]+"]) == "[M+H]+"
    assert adduct_level(["[M+K]+"]) == "その他正"
    assert adduct_level(["[M+Cl]-", "[M+Cl]-", "[M-H]-"]) == "その他負"
    assert polarity_level(["positive", "negative"]) == "両方"
    assert polarity_level(["negative"]) == "負のみ"
    assert ce_level([np.array([20.0, 40.0, 60.0])]) == "多 CE 合成あり"
    assert ce_level([None, np.array([20.0])]) == "低 (≤25 eV)"
    assert ce_level([np.array([60.0])]) == "高 (≥50 eV)"
    assert ce_level([None, None]) == "不明"
    assert n_spectra_level(1) == "1" and n_spectra_level(3) == "2-3" and n_spectra_level(4) == "≥4"
    assert mass_level(299.9) == "<300" and mass_level(800) == "≥800"
    assert n_peaks_level(10) == "10-30"


def test_compound_class_priority():
    rutin_like = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"  # 配糖体かつフラボノイド → 配糖体
    assert compound_class(rutin_like) == "配糖体"
    assert compound_class("O=c1cc(-c2ccccc2)oc2ccccc12") == "フラボノイド"
    assert compound_class("CN1CCCC1c1cccnc1") == "アルカロイド様"
    assert compound_class("CC(C)C1CCC(C)CC1O") == "テルペノイド様"  # menthol
    assert compound_class("c1ccccc1") == "その他"


def _units(n=120, seed=0):
    rng = np.random.default_rng(seed)
    qid = np.repeat([f"m{i}" for i in range(n // 2)], 2)           # 分子 × 2 抽出
    return pd.DataFrame({"qid": qid, "rr": rng.random(n), "covered": rng.random(n) < 0.6,
                         "n_spectra": rng.choice(["1", "2-3", "≥4"], n), "n_window": rng.choice(["少", "中", "多"], n)})


def test_report_partition_gate_and_window_adjust():
    u = _units()
    rep = report(u)
    assert rep["n_units"] == 120 and rep["n_mol"] == 60
    lv = [r for r in rep["axes"]["n_spectra"]["levels"] if r["n_units"]]
    assert sum(r["n_units"] for r in lv) == 120
    assert sum(r["n_units"] * r["mrr"] for r in lv) / 120 == pytest.approx(u["rr"].mean(), abs=1e-12)
    for r in lv:
        m = (u["n_spectra"] == r["level"]) & u["covered"]
        assert r["mrr_given_c"] == pytest.approx(u.loc[m, "rr"].mean())
        if "given_c_win_adj_ci" in r:
            assert r["given_c_win_adj_ci"][0] <= r["given_c_win_adj"] <= r["given_c_win_adj_ci"][1] + 1e-9
    assert all(r["reference_only"] == (r["n_mol"] < 30) for r in lv)
    assert "given_c_win_adj" not in rep["axes"]["n_window"]["levels"][0]   # 窓の軸自体は調整しない
    with pytest.raises(AssertionError, match="定義外"):
        report(u.assign(n_spectra="foo"))
    pr = report_paired(u.assign(d=u["rr"] - 0.5))
    assert pr["diff"] == pytest.approx(u["rr"].mean() - 0.5)


def test_window_adjusted_removes_window_confounding():
    """層 A は窓の大きい unit ばかり (rr 低)、層 B は窓の小さい unit ばかり (rr 高) だが、窓の中では A = B。
    窓を揃えた値は A ≈ B になる (R-1 B2 の交絡を除けること)。"""
    from casmi.strata import window_adjusted

    win = np.array(["多"] * 90 + ["少"] * 10 + ["多"] * 10 + ["少"] * 90)
    rr = np.where(win == "多", 0.2, 0.8)
    ref = {"多": 0.5, "少": 0.5}
    a, b = window_adjusted(rr[:100], win[:100], ref), window_adjusted(rr[100:], win[100:], ref)
    assert rr[:100].mean() < 0.3 < 0.7 < rr[100:].mean()
    assert a == pytest.approx(b)


def test_non_diagnostic_axes_do_not_look_at_truth():
    """R-1 R1 (故障注入): 正解 (truth_smiles・group_id) を分子間で入れ替えても、診断用でない軸の割り当ては変わらない。"""
    from pathlib import Path

    from casmi.strata import DIAGNOSTIC_AXES, build_strata_v1

    root = Path(__file__).resolve().parent.parent
    if not (root / "data/processed/p002/query_spectra.parquet").exists():
        pytest.skip("データが無い環境")
    q = pd.read_parquet(root / "data/processed/p002/queries.parquet").set_index("qid")
    sub = q[q["set"] == "J-np"]
    perm = np.random.default_rng(0).permutation(len(sub))
    shuffled = q.copy()
    shuffled.loc[sub.index, ["truth_smiles", "group_id"]] = sub[["truth_smiles", "group_id"]].to_numpy()[perm]
    a, e = build_strata_v1(root, "t0")
    b, _ = build_strata_v1(root, "t0", edges=e, queries=shuffled)
    idx = sub.index
    non_diag = [c for c in a.columns if c not in DIAGNOSTIC_AXES | {"panel", "extraction"}]
    assert (a.loc[idx, non_diag] == b.loc[idx, non_diag]).all().all()
    assert (a.loc[idx, "compound_class"] != b.loc[idx, "compound_class"]).any()   # 診断用の軸は正解に追従する (注入が効いている)


def test_given_c_fixed_to_baseline_cover_and_increment_separate():
    """R-1 R2: arm が候補源を増やしても、層別 mrr_given_c はベースラインの被覆集合で計算し、
    新しく被覆された unit は coverage_arm / n_newly_covered の別欄に出る。paired もベースライン被覆上の差を別に出す。"""
    u = pd.DataFrame({"qid": [f"m{i}" for i in range(6)], "n_spectra": ["1"] * 6, "n_window": ["中"] * 6,
                      "rr": [1.0, 0.5, 0.0, 1.0, 0.0, 0.0],
                      "covered": [True, True, False, False, False, False],        # ベースライン
                      "covered_arm": [True, True, True, True, False, False]})     # arm (2 分子が新たに被覆)
    lv = report(u)["axes"]["n_spectra"]["levels"][0]
    assert lv["mrr_given_c"] == pytest.approx(0.75)        # m0, m1 だけ (新しく被覆された m3 の 1.0 は入らない)
    assert lv["coverage"] == pytest.approx(2 / 6) and lv["coverage_arm"] == pytest.approx(4 / 6)
    assert lv["n_newly_covered"] == 2
    with pytest.raises(AssertionError, match="含まない"):
        report(u.assign(covered_arm=[False] * 6))
    pr = report_paired(u.assign(d=[0.5, -0.5, 0.0, 1.0, 0.0, 0.0], d_fixed=[0.5, -0.5] + [np.nan] * 4))
    r = pr["axes"]["n_spectra"]["levels"][0]
    assert r["diff"] == pytest.approx(1.0 / 6) and r["diff_fixed"] == pytest.approx(0.0)


def test_standardized_needs_min_cell_and_layer_minus_rest():
    """R-2 B2: 段の被覆内分子数が下限未満なら NaN (段を落として正規化し直さない)。R3: 層 − 補集合の差と CI が出る。"""
    from casmi.strata import standardized

    lab = np.array(["多"] * 4 + ["少"] * 40)
    x = np.r_[np.full(4, 0.1), np.full(40, 0.9)]
    mol = np.array([f"m{i}" for i in range(44)])
    assert np.isnan(standardized(x, lab, {"多": 0.5, "少": 0.5}, mol))           # 多の段が 4 分子 < 10
    assert standardized(x, lab, {"多": 0.5, "少": 0.5}, mol, min_cell=4) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    n = 400
    u = pd.DataFrame({"qid": [f"m{i}" for i in range(n)], "covered": True,
                      "n_window": rng.choice(["少", "中", "多"], n), "adduct": rng.choice(["[M+H]+", "[M+Na]+"], n)})
    u["rr"] = np.where(u["adduct"] == "[M+Na]+", 0.2, 0.6) + rng.normal(0, 0.05, n)
    r = next(x for x in report(u)["axes"]["adduct"]["levels"] if x["level"] == "[M+Na]+")
    assert r["win_adj_minus_rest"] == pytest.approx(-0.4, abs=0.05)
    assert r["win_adj_minus_rest_ci"][1] < 0 and r["given_c_reference_only"] is False
