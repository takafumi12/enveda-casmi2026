"""提出 NB に複製した key 関数が src/casmi/metric.py と同じ出力を返すか (review IR2)。

NB の code cell のうち `def official_key` を含む cell だけを実行し、代表的な SMILES で突合する。
"""
import json
from pathlib import Path

import pandas as pd

from casmi import metric

ROOT = Path(__file__).resolve().parent.parent
SMILES = [
    "CCO", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "Oc1ccccn1", "O=c1cccc[nH]1", "C/C=C/C(=O)O",
    "CC(=O)[O-].[Na+]", "C[N+](C)(C)CC(=O)[O-]", "[2H]OC(=O)c1ccccc1", "not_a_smiles", "C1CC(",
    "C=C1C[C@@H](OC(=O)[C@@]2(C)O[C@H]2C)[C@H]2C(=C)C(=O)O[C@@H]2[C@H]2C(C)=CC(=O)[C@@H]12",
]


def _nb_namespace():
    nb = json.loads((ROOT / "notebooks/submit_template.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    src = [c for c in cells if "def official_key" in c]
    assert len(src) == 1, "key 関数の cell が 1 つでない"
    ns: dict = {}
    exec(compile(src[0], "nb_metric_cell", "exec"), ns)
    return ns


def test_nb_key_functions_match_src():
    ns = _nb_namespace()
    for s in SMILES:
        assert ns["strip_stereo_smiles"](s) == metric.strip_stereo_smiles(s), s
        assert ns["official_key"](s) == metric.official_key(s), s
    assert ns["dedupe_candidates"](SMILES) == metric.dedupe_candidates(SMILES)


def test_nb_validate_matches_src_on_errors():
    ns = _nb_namespace()
    df = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["C[C@H](N)C(=O)O", "CCO;OCC;C1CC("]})
    nb_errs, src_errs = ns["validate_submission"](df, ["a", "b", "c"]), metric.validate_submission(df, ["a", "b", "c"])
    assert len(nb_errs) == len(src_errs)
