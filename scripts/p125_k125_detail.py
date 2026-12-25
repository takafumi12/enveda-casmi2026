"""K2/K5 の細部: 判定の適用分子で GL/ICE が欠けた行、A′ と p120/smi の smiles が違う行の formula・mkey の違い"""
import json, os, pickle, sys
ROOT = '/path/to/enveda'
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
import p114_spec as SP
from p120_glice import lane_saved
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit import Chem
OUT = os.path.dirname(os.path.abspath(__file__))
MK = {}
for f in ('p120/mkey.pkl', 'p122/mkey.pkl', 'p123/mkey.pkl'):
    MK.update(pickle.load(open(os.path.join(SP.PR, f), 'rb')))
MK.update(pickle.load(open(os.path.join(OUT, 'mkey_extra.pkl'), 'rb')))


def fo(s):
    try:
        return CalcMolFormula(Chem.MolFromSmiles(s))
    except Exception:
        return None


for L in ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']:
    W = os.path.join(SP.PR, 'p121/smoke', L, 'kroot/kaggle/working')
    F = pd.read_parquet(SP.rp(f'p120/feat/{L}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'formula', 'gl', 'ice', 'frag', 'gl_z', 'ice_z'])
    F['molecule_id'] = F.molecule_id.astype(str)
    _, _, _, app_gl, app_ice = lane_saved(L)
    m = (F.molecule_id.isin(app_gl) & F.gl.isna()) | (F.molecule_id.isin(app_ice) & F.ice.isna())
    print('==', L, 'judge app missing rows')
    print(F[m][['molecule_id', 'key', 'smiles', 'formula', 'gl', 'ice']].to_string()[:1500])
    A = pd.read_parquet(os.path.join(W, 'p121/A.parquet'), columns=['molecule_id', 'key', 'smiles', 'A_a_inB'])
    A = A[A.A_a_inB]; A['molecule_id'] = A.molecule_id.astype(str)
    J = F.merge(A, on=['molecule_id', 'key'], suffixes=('', '_a'))
    d = J[J.smiles != J.smiles_a].copy()
    d['fa'] = [fo(s) for s in d.smiles_a]
    d['mka'] = [MK.get(s) for s in d.smiles_a]
    x = d[(d.fa != d.formula) | (d.mka != d.mkey)]
    print('-- smiles differ', len(d), '| formula or mkey differ', len(x))
    print(x[['molecule_id', 'key', 'smiles', 'smiles_a', 'formula', 'fa', 'mkey', 'mka']].to_string()[:2500])
    # smiles の違いの型 (stereo の有無だけか)
    st = sum(1 for a, b in zip(d.smiles, d.smiles_a) if isinstance(a, str) and a.replace('@', '').replace('/', '').replace('\\', '') == b.replace('@', '').replace('/', '').replace('\\', ''))
    print('-- differ only by stereo chars (rough)', st, 'of', len(d))
    if L == 'mb32':
        nb_only = A.merge(F[['molecule_id', 'key']], on=['molecule_id', 'key'], how='left', indicator=True)
        print(nb_only[nb_only._merge == 'left_only'].to_string())
