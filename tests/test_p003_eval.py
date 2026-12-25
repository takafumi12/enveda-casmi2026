"""PROP-003 模擬組み込み (scripts/p003_eval.py の Panel) の単体テスト。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("p003_eval", Path(__file__).resolve().parents[1] / "scripts/p003_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _toy():
    # 分子 q1: 正解が A の 3 位、q2: 正解が 1 位、q3: 正解が 26 位以下 (並べ替え集合外)
    rows = []
    for qid, tpos in [("q1", 3), ("q2", 1), ("q3", None)]:
        for pos in range(1, 6):
            rows.append({"qid": qid, "pidx": pos, "a_pos": pos, "a_score": 10.0 - pos,
                         "is_truth": pos == tpos, "in_rerank": True})
    ct = pd.DataFrame(rows)
    mol = pd.DataFrame({"qid": ["q1", "q2", "q3"], "rank": [3, 1, 30]})
    return ct, mol


def test_zero_forward_keeps_a_order():
    ct, mol = _toy()
    p = ev.Panel(ct, mol)
    zf = [np.zeros(5)] * 3
    for lam in ev.LAMS:
        assert np.allclose(p.rr(zf, lam), p.rr_a)
    assert np.allclose(p.rr_a, [1 / 3, 1.0, 0.0])


def test_oracle_forward_lifts_truth_and_cannot_rescue_outside():
    ct, mol = _toy()
    p = ev.Panel(ct, mol)
    fwd = {m: {(q, pi): (1.0 if t else 0.0) for q, pi, t in zip(ct["qid"], ct["pidx"], ct["is_truth"])}
           for m in ["ice", "gl"]}
    zf = p.fwd_z(fwd)
    rr = p.rr(zf, 2.0)
    assert rr[0] == 1.0 and rr[1] == 1.0 and rr[2] == 0.0
    assert p.harm(zf, 2.0) == (0, 1)


def test_nan_forward_is_zero_and_anti_signal_harms():
    ct, mol = _toy()
    p = ev.Panel(ct, mol)
    nanf = {m: {} for m in ["ice", "gl"]}
    assert np.allclose(p.rr(p.fwd_z(nanf), 1.0), p.rr_a)
    anti = {m: {(q, pi): (0.0 if t else 1.0) for q, pi, t in zip(ct["qid"], ct["pidx"], ct["is_truth"])}
            for m in ["ice", "gl"]}
    lost, _ = p.harm(p.fwd_z(anti), 2.0)
    assert lost == 1
