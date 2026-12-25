"""Assemble Kaggle datasets + inference notebook.

python scripts/10_make_kaggle.py --models work/fpnet_a.pt --ranker work/ranker_a.pkl [--generate]
Then:
  cd kaggle/ds_pool   && python -m kaggle datasets create -p . --dir-mode zip   (first time) / datasets version -p . -m "..."
  cd kaggle/ds_models && python -m kaggle datasets create -p . --dir-mode zip
  python -m kaggle kernels push -p kaggle/nb_infer
"""
import os, sys, json, shutil, argparse, glob

USER = 'ahmedberatozer'
POOL_ID = f'{USER}/casmi26-v2-pool'
MODELS_ID = f'{USER}/casmi26-v2-models'
KERNEL_ID = f'{USER}/casmi26-v2-inference'
RDKIT_DS = 'metric/rdkit-2026-3-3-wheel'

POOL_FILES = ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy',
              'train_structs.parquet', 'train_fp_sel.npy']


def _link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_pool_ds(root='kaggle/ds_pool'):
    os.makedirs(root, exist_ok=True)
    for f in POOL_FILES:
        _link(f'work/{f}', f'{root}/{f}')
    json.dump(dict(title='casmi26-v2-pool', id=POOL_ID, licenses=[dict(name='CC0-1.0')]),
              open(f'{root}/dataset-metadata.json', 'w'), indent=1)
    print('pool dataset ->', root)


def make_models_ds(models, rankers, root='kaggle/ds_models', xencs=(), ds_id=MODELS_ID, title='casmi26-v2-models'):
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(f'{root}/code/casmi', exist_ok=True)
    for f in glob.glob('src/casmi/*.py'):
        shutil.copy2(f, f'{root}/code/casmi/')
    for i, m in enumerate(models):
        shutil.copy2(m, f'{root}/fpnet_{i}.pt')
    for i, r in enumerate(rankers):
        shutil.copy2(r, f'{root}/ranker_{i}.pkl')
    for i, x in enumerate(xencs):
        shutil.copy2(x, f'{root}/xenc_{i}.pt')
    json.dump(dict(title=title, id=ds_id, licenses=[dict(name='CC0-1.0')]),
              open(f'{root}/dataset-metadata.json', 'w'), indent=1)
    print('models dataset ->', root, models, rankers)


NB_CELLS = [
r'''# CASMI 2026 v2 inference: retrieval (train U COCONUT) + multi-channel evidence + LightGBM reranker
import os, sys, glob, subprocess, time, shutil
T0 = time.time()
GENERATE = __GENERATE__
RANKER_IDX = __RANKER_IDX__
MODE = '__MODE__'   # ranker | lib | fz | analog
GEN_CFG = __GEN_CFG__
os.makedirs('/kaggle/working/numba_cache', exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = '/kaggle/working/numba_cache'
def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w]
print('rdkit wheel:', whl)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
import rdkit; print('rdkit', rdkit.__version__)
code_dir = os.path.dirname(os.path.dirname(find('casmi/engine.py')))
sys.path.insert(0, code_dir)
COMP = os.path.dirname(find('test.parquet'))
print('comp dir', COMP, 'code', code_dir)
''',
r'''# work dir: pool + fingerprints from the dataset, spectrum cache rebuilt from train.parquet
os.makedirs('work', exist_ok=True)
for f in __POOL_FILES__:
    src = find(f)
    dst = f'work/{f}'
    if not os.path.exists(dst):
        os.symlink(src, dst)
from casmi.build import build_spec_cache
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
print(f'cache built {time.time()-T0:.0f}s')
''',
r'''import numpy as np, pandas as pd, torch
sys.argv = ['x']
sys.path.insert(0, os.path.join(code_dir, 'scripts'))
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi.ranker import RankerBag
from casmi import fpnet, chem
models = sorted(glob.glob('/kaggle/input/**/fpnet_*.pt', recursive=True))
rankers = sorted(glob.glob('/kaggle/input/**/ranker_*.pkl', recursive=True))
print('models', models, 'rankers', rankers, 'cuda', torch.cuda.is_available())
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = Library('work'); P = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
bank = fpnet.ModelBank(models, device=dev)
xencs = sorted(glob.glob('/kaggle/input/**/xenc_*.pt', recursive=True))
xs = None
if xencs:
    from casmi import xenc
    xs = xenc.XScorer(models[0], xencs[0], device=dev)
print('xenc', xencs)
E = Engine(L, P, tfp, EngineCfg(generate=GENERATE, **GEN_CFG), bank, xscorer=xs)
rb = RankerBag.load(rankers[RANKER_IDX]); print('using ranker', rankers[RANKER_IDX])
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
rows, diag = [], []
for gi, (mid, sub) in enumerate(mols):
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    smis = []
    if len(nms):
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        try:
            C, X, info = E.run(spectra, target)
            if len(C.pid):
                if MODE == 'ranker':
                    score = rb.predict(X, FEATURES)
                else:
                    from casmi.engine import COL
                    colname = {'lib': 'lib_max', 'fz': 'fz', 'analog': 'ap'}[MODE]
                    score = X[:, COL[colname]].astype(np.float64) + 1e-6 * X[:, COL['fz']]
                order = np.argsort(-score, kind='stable')
                seen = set()
                for i in order:
                    k = C.key[i]
                    if k in seen: continue
                    seen.add(k); smis.append(C.smiles[i])
                    if len(smis) >= 25: break
                diag.append(dict(molecule_id=mid, n_cand=len(C.pid), lib_max=info['lib_max'], top_sim=info['top_sim'], n_gen=info.get('n_gen', 0)))
        except Exception as e:
            print('ERROR', mid, repr(e))
    if not smis: smis = ['CCO']
    rows.append((mid, ';'.join(smis[:25])))
    if (gi + 1) % 25 == 0 or gi == len(mols) - 1:
        print(f'  {gi+1}/{len(mols)} molecules {time.time()-T0:.0f}s', flush=True)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
d = pd.DataFrame(diag); print(d.describe().to_string())
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()
''',
]


def make_notebook(generate, root='kaggle/nb_infer', gpu=True, ranker_idx=0, kernel='casmi26-v2-inference', models_id=MODELS_ID, mode='ranker',
                  pool_id=POOL_ID, gen_cfg=None):
    os.makedirs(root, exist_ok=True)
    cells = []
    for src in NB_CELLS:
        src = src.replace('__GENERATE__', 'True' if generate else 'False').replace('__POOL_FILES__', repr(POOL_FILES)).replace('__RANKER_IDX__', str(ranker_idx)).replace('__MODE__', mode).replace('__GEN_CFG__', repr(gen_cfg or {}))
        cells.append(dict(cell_type='code', metadata={}, source=src, outputs=[], execution_count=None))
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
              nbformat=4, nbformat_minor=5)
    json.dump(nb, open(f'{root}/{kernel}.ipynb', 'w'), indent=1)
    meta = dict(id=f'{USER}/{kernel}', title=kernel, code_file=f'{kernel}.ipynb', language='python',
                kernel_type='notebook', is_private='true', enable_gpu='true' if gpu else 'false', enable_internet='false',
                dataset_sources=[pool_id, models_id, RDKIT_DS], competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                kernel_sources=[])
    json.dump(meta, open(f'{root}/kernel-metadata.json', 'w'), indent=1)
    print('notebook ->', root)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True); ap.add_argument('--rankers', nargs='+', required=True)
    ap.add_argument('--generate', action='store_true'); ap.add_argument('--no_pool', action='store_true')
    ap.add_argument('--xencs', nargs='*', default=[]); ap.add_argument('--ranker_idx', type=int, default=0)
    ap.add_argument('--no_models', action='store_true')
    ap.add_argument('--kernel', default='casmi26-v2-inference'); ap.add_argument('--models_ds', default='casmi26-v2-models')
    ap.add_argument('--nb_root', default='kaggle/nb_infer'); ap.add_argument('--ds_root', default='kaggle/ds_models')
    ap.add_argument('--mode', default='ranker'); ap.add_argument('--pool_ds', default='casmi26-v2-pool')
    ap.add_argument('--gen_cfg', default='{}')
    a = ap.parse_args()
    if not a.no_pool:
        make_pool_ds()
    if not a.no_models:
        make_models_ds(a.models, a.rankers, root=a.ds_root, xencs=a.xencs, ds_id=f'{USER}/{a.models_ds}', title=a.models_ds)
    make_notebook(a.generate, root=a.nb_root, ranker_idx=a.ranker_idx, kernel=a.kernel, models_id=f'{USER}/{a.models_ds}', mode=a.mode,
                  pool_id=f'{USER}/{a.pool_ds}', gen_cfg=eval(a.gen_cfg))
