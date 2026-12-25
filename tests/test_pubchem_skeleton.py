"""casmi.pubchem.skeleton: metric key が等しい分子は同じ骨格になる (key 照合の必要条件として前選別に使う)。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from casmi.pubchem import skeleton  # noqa: E402


def test_stereo_does_not_change_skeleton():
    # 2026-10-20 info-preproc-window: stereo つきと stereo なしで別の文字列を返し、前選別が 43 分子を数え落とした
    # 4 つの重原子に囲まれた立体中心 (ステロイドの環の接合部など) は H を消しても chiral tag が残り、骨格の文字列が変わっていた
    assert skeleton("C[C@](O)(N)CC") == skeleton("CC(O)(N)CC")
    assert skeleton("C[C@@]12CC[C@H](O)C[C@@H]1CC[C@@H]1[C@@H]2CC[C@]2(C)[C@@H](O)CC[C@@H]12") == \
        skeleton("CC12CCC(O)CC1CCC1C2CCC2(C)C(O)CCC12")
    assert skeleton("C[C@H](N)C(=O)O") == skeleton("CC(N)C(=O)O")
    assert skeleton("C/C=C/C(=O)O") == skeleton("CC=CC(=O)O")
    assert skeleton("O[C@@H]1[C@H](O)[C@@H](O)[C@H](O)[C@@H](CO)O1") == skeleton("OC1C(O)C(O)C(O)C(CO)O1")


def test_tautomer_and_charge_share_skeleton():
    assert skeleton("Oc1ccccn1") == skeleton("O=c1cccc[nH]1")
    assert skeleton("CC(=O)[O-]") == skeleton("CC(=O)O")


def test_different_graphs_differ():
    assert skeleton("CCO") != skeleton("COC")
    assert skeleton("not a smiles") is None
