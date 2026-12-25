"""PROP-046 g-C・g-pc の MB116 の害を、ペプチド (正解に amide ≥ 3、PROP-047 の is_peptide と同じ定義) を除いた層でも読む (記述統計、線は p046-prereg のまま)。
出力: experiments/evidence/p046-gC/peptide_split.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p046_peptide.py
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p047_analyze import is_peptide          # noqa: E402  (PROP-047 の定義をそのまま)
from rdkit import Chem
EV = os.path.join(ROOT, 'experiments/evidence/p046-gC')
pm = pd.read_parquet(os.path.join(EV, 'per_molecule.parquet')).set_index('molecule_id')
tr = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels/mb116/truth.parquet')).set_index('molecule_id')
mb = pm[pm.panel == 'MB116'].copy()
mb['pep'] = [is_peptide(Chem.MolFromSmiles(tr.at[m, 'smiles'])) for m in mb.index]
rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
out = dict(n=len(mb), n_peptide=int(mb.pep.sum()))
for arm in ['C8a', 'C8b', 'pcT0.3', 'pcT0.5', 'pcT0.7', 'pcT0.9', 'pcAll']:
    d = rr(mb[f'r_{arm}'].values) - rr(mb['r_A+p4+q1q2'].values)
    out[arm] = {}
    for name, msk in (('all', np.ones(len(mb), bool)), ('peptide', mb.pep.values), ('non_peptide', ~mb.pep.values)):
        dd = d[msk]
        out[arm][name] = dict(n=int(msk.sum()), dMRR=round(float(dd.mean()), 4), up=int((dd > 0).sum()), down=int((dd < 0).sum()))
json.dump(out, open(os.path.join(EV, 'peptide_split.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
