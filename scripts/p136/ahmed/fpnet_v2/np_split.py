"""Frozen np split for FPNet-v2 selection (lever 2, step 0).

np (250 enveda-np-examples structures) -> np-dev / np-lock, 50/50 by GENERIC Murcko scaffold (RDKit
MurckoScaffold.MakeScaffoldGeneric of GetScaffoldForMol on the train SMILES, canonical SMILES as the group key).
Acyclic molecules (empty scaffold) are singleton groups keyed by their score key.
Deterministic: groups are ordered by md5(group key) and assigned greedily to the currently smaller side
(ties -> dev). Written once to work/analysis/fpnet_v2/np_split.parquet; refuses to overwrite.

python work/analysis/fpnet_v2/np_split.py
"""
import os, sys, hashlib
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'
os.chdir(ROOT)
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

OUT = 'work/analysis/fpnet_v2/np_split.parquet'
if os.path.exists(OUT):
    sys.exit(f'{OUT} exists (frozen) - not overwriting')

sp = pd.read_parquet('work/split.parquet')
st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'smiles', 'key'])
pool = pd.read_parquet('work/pool_meta.parquet', columns=['key'])
k2p = dict(zip(pool.key.values, np.arange(len(pool))))
npf = sp[sp.fold == 'np'][['sid']].merge(st, on='sid', how='left')
assert len(npf) == 250, len(npf)


def generic_scaffold(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        core = MurckoScaffold.GetScaffoldForMol(m)
        if core.GetNumAtoms() == 0:
            return ''
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(gen)
    except Exception:
        return None


scaf = [generic_scaffold(s) for s in npf.smiles.values]
npf['scaffold'] = scaf
npf['group'] = [('scaf:' + s) if s else ('single:' + k) for s, k in zip(npf.scaffold.fillna(''), npf.key.values)]
npf['pid'] = [k2p.get(k, -1) for k in npf.key.values]
assert (npf.pid >= 0).all()
print('np structures', len(npf), 'scaffold failures', int(npf.scaffold.isna().sum()),
      'acyclic', int((npf.scaffold == '').sum()), 'groups', npf.group.nunique())
sizes = npf.group.value_counts()
print('largest generic-scaffold groups:', sizes.head(8).to_dict())
order = sorted(sizes.index, key=lambda gk: hashlib.md5(gk.encode()).hexdigest())
n = {'dev': 0, 'lock': 0}; assign = {}
for gk in order:
    side = 'dev' if n['dev'] <= n['lock'] else 'lock'
    assign[gk] = side; n[side] += int(sizes[gk])
npf['split'] = npf.group.map(assign)
print('split sizes', npf.split.value_counts().to_dict(), 'groups per side', npf.groupby('split').group.nunique().to_dict())
npf[['sid', 'key', 'pid', 'scaffold', 'group', 'split']].to_parquet(OUT, index=False)
print('wrote', OUT)
