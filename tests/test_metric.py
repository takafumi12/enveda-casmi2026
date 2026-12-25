"""自前 metric と公式 metric (reference/metric/metric.py、vendored) の一致テスト。

PROP-001 G1 の小型版。大規模版 (train 5,000 構造) は scripts/check_metric_parity.py で行う。
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from casmi.metric import (
    dedupe_candidates, metric_key, official_key, rank_of_truth, rdkit_version_ok, score_ranks,
    strip_stereo_smiles, validate_submission,
)

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("official_metric", ROOT / "reference/metric/metric.py")
official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official)


def test_rdkit_pinned():
    assert rdkit_version_ok(), "rdkit は 2026.3.3 に固定 (tautomer 正規化が版で変わる)"


def test_glucose_stereo_irrelevant():
    a = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
    b = "OCC1OC(O)C(O)C(O)C1O"
    assert metric_key(a) == metric_key(b) == "WQZGKKKJIJFFOK"


def test_stereo_changes_official_key_example():
    # discussion 744556 の実例: stereo の有無で公式 key が変わる → 提出前に必ず除去
    w = "C=C1C[C@@H](OC(=O)[C@@]2(C)O[C@H]2C)[C@H]2C(=C)C(=O)O[C@@H]2[C@H]2C(C)=CC(=O)[C@@H]12"
    wo = "C=C1CC(OC(=O)C2(C)OC2C)C2C(=C)C(=O)OC2C2C(C)=CC(=O)C12"
    assert official_key(wo) == metric_key(w)          # 除去すれば answer 側と一致
    assert official_key(strip_stereo_smiles(w)) == official_key(wo)


@pytest.mark.parametrize("cands,truth", [
    (["CCO", "CC(=O)O"], "CCO"),
    (["CC(=O)O", "c1ccccc1"], "c1ccccc1"),
    (["CC(=O)O"], "CCO"),
    (["Oc1ccccn1", "O=c1cccc[nH]1"], "O=c1cccc[nH]1"),   # tautomer 対
])
def test_agrees_with_official(cands, truth):
    sol = pd.DataFrame({"molecule_id": ["m"], "smiles": [strip_stereo_smiles(truth)]})
    sub = pd.DataFrame({"molecule_id": ["m"], "smiles": [";".join(cands)]})
    ours = score_ranks([rank_of_truth(cands, {metric_key(truth)})])["mrr25"]
    assert ours == pytest.approx(official.score(sol, sub, "molecule_id"))


def test_dedupe_merges_tautomers_and_stereo():
    out = dedupe_candidates(["Oc1ccccn1", "O=c1cccc[nH]1", "C[C@H](N)C(=O)O", "CC(N)C(=O)O"])
    assert len(out) == 2 and all("@" not in s for s in out)


def test_validate_submission_flags():
    df = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["C[C@H](N)C(=O)O", "CCO;OCC"]})
    errs = validate_submission(df, ["a", "b", "c"])
    assert any("欠落" in e for e in errs)
    assert any("stereo" in e for e in errs)
    assert any("重複" in e for e in errs)
