"""PROP-004 gate 0 の w* の定義域 (R-2 S4)。"""
import importlib.util
import math
from pathlib import Path

_spec = importlib.util.spec_from_file_location("p004_gate0", Path(__file__).resolve().parent.parent / "scripts/p004_gate0.py")
g0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g0)


def test_wstar_cases():
    assert g0.wstar(0.05, -0.05) == (0.5, "ok")
    w, case = g0.wstar(0.0, -0.1)
    assert math.isnan(w) and case == "undef_c1_nogain"
    assert g0.wstar(0.03, 0.0) == (0.0, "c2_nolos")
    assert abs(g0.wstar(0.04, -0.17)[0] - 0.17 / 0.21) < 1e-12


def test_rr_window():
    import numpy as np
    assert list(g0.rr(np.array([0, 1, 2, 25, 26]))) == [0.0, 1.0, 0.5, 0.04, 0.0]
