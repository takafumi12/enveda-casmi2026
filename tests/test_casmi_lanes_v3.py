"""評価の組 v3 の登録 (PROP-134): 用途の語彙・封印の組の拒否"""
import os

import pytest

from casmi import lanes


def test_eval_sets_v3_uses():
    uses = {k: v['use'] for k, v in lanes.EVAL_SETS_V3.items()}
    assert uses == {'EV1': 'main', 'MM2-A': 'guard', 'MB32': 'guard', 'E180': 'guard', 'FC1': 'sealed', 'diag': 'diag'}
    assert sum(v['use'] == 'main' for v in lanes.EVAL_SETS_V3.values()) == 1


def test_fc1_sealed(monkeypatch):
    monkeypatch.delenv('CASMI_FC1_READ', raising=False)
    with pytest.raises(RuntimeError):
        lanes.eval_set('FC1')
    assert lanes.eval_set('EV1')['upstream'] == 'up1'
