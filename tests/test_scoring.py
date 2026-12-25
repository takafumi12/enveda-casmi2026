"""採点ハーネス (casmi.scoring) と公式 metric の小型一致テスト。大規模版は scripts/check_scoring_parity.py (G1)。"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from casmi.metric import metric_key, rank_of_truth, standardize_candidate
from casmi.scoring import SubmissionError, molecule_ranks, summarize

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("official_metric", ROOT / "reference/metric/metric.py")
official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official)

SOL = pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": ["CCO", "c1ccccc1,CC(=O)O", "O=c1cccc[nH]1"]})


def test_harness_matches_official_with_missing_unknown_multi_truth():
    sub = pd.DataFrame({"molecule_id": ["a", "b", "zz"],
                        "smiles": ["CC;C1CC(;CCO", "CC(=O)O;c1ccccc1", "CCO"]})   # c 欠落 / zz 未知 / b は 2 正解
    ranks = molecule_ranks(sub, SOL)
    assert ranks.to_dict() == {"a": 3, "b": 1, "c": 0}
    assert summarize(ranks, ci=False)["mrr25"] == pytest.approx(official.score(SOL, sub, "molecule_id"))


def test_tautomer_guess_matches():
    sub = pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": ["C", "C", "Oc1ccccn1"]})
    assert molecule_ranks(sub, SOL)["c"] == 1


@pytest.mark.parametrize("bad", [
    pd.DataFrame({"molecule_id": ["a"], "smiles": [";".join(["CCO"] * 26)]}),
    pd.DataFrame({"molecule_id": ["a", "a"], "smiles": ["CCO", "CCO"]}),
    pd.DataFrame({"molecule_id": ["a"], "smiles": [" ; "]}),
])
def test_rejects_like_official(bad):
    with pytest.raises(SubmissionError):
        molecule_ranks(bad, SOL)
    with pytest.raises(official.ParticipantVisibleError):
        official.score(SOL, bad, "molecule_id")


def test_rank_of_truth_rejects_26():
    with pytest.raises(ValueError):
        rank_of_truth(["CCO"] * 26, {metric_key("CCO")})


def test_standardize_candidate_salt_and_charge():
    assert metric_key(standardize_candidate("CC(=O)[O-].[Na+]")) == metric_key("CC(=O)O")
    assert standardize_candidate("C[N+](C)(C)CC(=O)[O-]") == "C[N+](C)(C)CC(=O)[O-]"   # 双性イオンは保持
