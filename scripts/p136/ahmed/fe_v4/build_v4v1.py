"""Build the v4 package ON THE v3.6 BACKBONE (nothing is pushed here).

  kaggle/ds_models_v4b/  dataset ahmedberatozer/casmi26-v4b-models
      code/casmi/           v1 engine code of the 0.358 model (kaggle/ds_models/code) + fpnet6.py + dreams_model.py
      code/fe_v4/           ctxlib, hooks_v1, v1engine, derive6, fragcaps, chemfeat + fams/<selected>.py
      code/fe_v4/res/<fam>/ precomputed tables of the selected families
      fpnet_0.pt            FPNet A (engine bank; == casmi26-v2-models fpnet_0.pt)
      fe_A.pt, fe_B.pt, fe_D.pt   family model views (A, B, DreamsFP D) -- slots 0, 1, 2
      ranker_v4b.pkl        LightGBM bag over the v1 engine's 94 features + '<family>__<feature>'
      MANIFEST.json         sha256 of every file
  kaggle/nb_v4/          kernel ahmedberatozer/casmi26-v4-inference (new version): v3.6 notebook with the v1 engine run
                         through V1FE (hooks + families) and the new ranker; PubChem channel and gated merge unchanged.

  python work/analysis/fe_v4/build_v4v1.py --fams derivation,frag2,analog_struct,model_views --ranker <pkl> [--ds_dir d --link --no_notebook]
"""
import os, sys, json, time, shutil, hashlib, argparse, glob, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4 as B

V1FE_CODE = os.path.join(R, 'work', 'analysis', 'v1fe', 'code', 'casmi')
DS = os.path.join(R, 'kaggle', 'ds_models_v4b')
NBD = os.path.join(R, 'kaggle', 'nb_v4')
DATASET_ID = 'ahmedberatozer/casmi26-v4b-models'
FE_CODE = ['ctxlib.py', 'chemfeat.py', 'hooks_v1.py', 'v1engine.py', 'derive6.py', 'fragcaps.py']
FE_MODELS = [('fe_A.pt', 'work/fpnet_a.pt'), ('fe_B.pt', 'work/fpnet_b.pt'),
             ('fe_D.pt', 'work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt')]

SETUP = r'''# CASMI26 v4 (v4b) = the v3.6 model (v1 engine + FPNet A + moderate generation + gated PubChem channel, LB 0.358)
# + fe_v4 feature families computed on the SAME v1 engine run (derivation evidence / class-3 priors, fragmentation 2.0,
# analog-structure relations, DreamsFP views) + a ranker retrained on the v1-engine simulation sim1x with them.
# Built by work/analysis/fe_v4/build_v4v1.py -- edit there.
import os, sys, glob, re, subprocess, time, json, hashlib, pickle
T0 = time.time()
LIB_TAU, REL_TH = 0.9, 600.0
SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
os.makedirs('/kaggle/working/numba_cache', exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = '/kaggle/working/numba_cache'
def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]
def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w]
print('rdkit wheel:', whl)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
import rdkit; print('rdkit', rdkit.__version__)
V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
V4MOD = os.path.dirname(find('casmi26-v4b-models/**/MANIFEST.json'))
V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))
V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))
POOL_DIR = os.path.dirname(find('pool_meta.parquet'))
PC_DIR = os.path.dirname(find('pc_smiles.npy'))
COMP = os.path.dirname(find('test.parquet'))
MAN = json.load(open(os.path.join(V4MOD, 'MANIFEST.json')))
bad = []
for rel, h in sorted(MAN['files'].items()):
    p = os.path.join(V4CODE, rel[len('code/'):]) if rel.startswith('code/') else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f'dataset files differ from MANIFEST.json: {bad}'
print('V4CODE', V4CODE, '\nV4MOD', V4MOD, '\nV3CODE', V3CODE, '\nPOOL', POOL_DIR, '\nPC', PC_DIR, '\nCOMP', COMP)
print(f"{len(MAN['files'])} files match MANIFEST.json; families {MAN['families']}", f'{time.time()-T0:.0f}s')
'''

WORK = r'''# v1 engine code (the 0.358 model's engine) + fe_v4; pool symlinks; spectrum cache from train.parquet
sys.path.insert(0, V4CODE)
os.makedirs('work', exist_ok=True)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy']:
    src = os.path.join(POOL_DIR, f)
    dst = f'work/{f}'
    if not os.path.exists(dst):
        os.symlink(src, dst)
from casmi.build import build_spec_cache
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
import casmi; print('casmi from', casmi.__file__)
sys.path.insert(1, os.path.join(V4CODE, 'fe_v4'))
print(f'cache built {time.time()-T0:.0f}s')
'''

ENGINE = r'''# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE (recording hooks + families)
import numpy as np, pandas as pd, torch, lightgbm as lgb
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi import fpnet, chem
import v1engine
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = Library('work'); P = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
bank = fpnet.ModelBank([os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)
E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)
if 'derivation' in MAN['families']:
    n_bad = V.mods['derivation'].self_test()
    print('derivation prior self-test mismatches:', n_bad)
    assert n_bad == 0, 'RDKit build differs from the one the derivation priors were built with'
RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))
RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
def rank_score(X, names):
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in RK_FEATS if f not in pos]
    assert not miss, f'ranker features not produced (would be zero-filled): {miss}'
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)
print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')
'''

RUN = r'''# all molecules -> base lists (v3.6 spectra construction and ordering)
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE, n_err = {}, 0
for gi, (mid, sub) in enumerate(mols):
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    smis, keys, lib_max = [], [], 0.0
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
            C, X, F, names, info = V.run(spectra, target)
            lib_max = float(info.get('lib_max', 0.0))
            if len(C.pid):
                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))
                order = np.argsort(-score, kind='stable')
                seen = set()
                for i in order:
                    k = C.key[i]
                    if k in seen: continue
                    seen.add(k); smis.append(C.smiles[i]); keys.append(k)
                    if len(smis) >= 25: break
        except Exception as e:
            print('ERROR', mid, repr(e)); n_err += 1
    BASE[mid] = (smis, keys, lib_max)
    if (gi + 1) % 25 == 0 or gi == len(mols) - 1:
        print(f'  {gi+1}/{len(mols)} molecules {time.time()-T0:.0f}s', flush=True)
print('errors', n_err)
'''

MERGE = r'''# gated PubChem merge (v3.6, unchanged) -> submission.csv
def merge(base, base_keys, pc, pc_keys, slots, n=25):
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out
rows, stats = [], dict(untouched=0, gentle=0, aggressive=0, no_pc=0)
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    if p is None or not p['pc']:
        stats['no_pc'] += 1; final = smis
    elif lib_max >= LIB_TAU:
        stats['untouched'] += 1; final = smis
    else:
        rel = p['pc_fz'][0] - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
        stats['aggressive' if rel > REL_TH else 'gentle'] += 1
        final = merge(smis, keys, p['pc'], p['pc_keys'], slots)
    if not final: final = ['CCO']
    rows.append((mid, ';'.join(final[:25])))
print('merge stats', stats)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
json.dump(dict(secs=round(time.time() - T0), merge=stats, n_errors=n_err, families=MAN['families'],
               gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None), open('run_manifest.json', 'w'), indent=1)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()
'''


def cells():
    return [SETUP, B.pubchem_cell(), WORK, ENGINE, RUN, MERGE]


def put(src, rel, files, link):
    dst = os.path.join(DS, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    (os.link if link else shutil.copy2)(src, dst)
    files[rel.replace(os.sep, '/')] = B.sha256(dst)


def main():
    global DS
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--ds_dir', default=''); ap.add_argument('--link', action='store_true'); ap.add_argument('--no_notebook', action='store_true')
    a = ap.parse_args()
    if a.ds_dir:
        DS = os.path.abspath(a.ds_dir)
    fams = [f for f in a.fams.split(',') if f]
    if os.path.isdir(DS):
        shutil.rmtree(DS)
    os.makedirs(DS)
    files = {}
    for p in sorted(glob.glob(os.path.join(V1FE_CODE, '*.py'))):
        put(p, f'code/casmi/{os.path.basename(p)}', files, False)
    for f in FE_CODE:
        put(os.path.join(HERE, f), f'code/fe_v4/{f}', files, False)
    put(os.path.join(HERE, 'fams', '__init__.py'), 'code/fe_v4/fams/__init__.py', files, False)
    for f in fams:
        put(os.path.join(HERE, 'fams', f'{f}.py'), f'code/fe_v4/fams/{f}.py', files, False)
        rd = os.path.join(HERE, 'res', f)
        for p in sorted(glob.glob(os.path.join(rd, '**', '*'), recursive=True)):
            if os.path.isfile(p) and not p.endswith(('.log', '.tmp')):
                put(p, 'code/fe_v4/res/' + os.path.relpath(p, os.path.join(HERE, 'res')).replace(os.sep, '/'), files, a.link)
    put(os.path.join(R, 'work/fpnet_a.pt'), 'fpnet_0.pt', files, a.link)
    fe_models = []
    for fn, src in FE_MODELS:
        put(os.path.join(R, src), fn, files, a.link); fe_models.append(dict(file=fn, source=src))
    put(os.path.abspath(a.ranker), 'ranker_v4b.pkl', files, False)
    rk = pickle.load(open(os.path.join(DS, 'ranker_v4b.pkl'), 'rb'))
    fam_feats = [f for f in rk['features'] if '__' in f]
    assert all(f.split('__')[0] in fams for f in fam_feats)
    man = dict(dataset=DATASET_ID, created=time.strftime('%Y-%m-%d %H:%M:%S'), engine='v1 (v3.6 backbone)',
               families=fams, family_features=fam_feats, fe_models=fe_models,
               ranker=dict(file='ranker_v4b.pkl', source=a.ranker, n_features=len(rk['features']), rounds=rk['rounds'],
                           n_boosters=len(rk['boosters'])), files=files)
    json.dump(man, open(os.path.join(DS, 'MANIFEST.json'), 'w'), indent=1, default=str)
    lic = open(os.path.join(R, 'work/analysis/research_dreams/dreams_src/LICENSE'), encoding='utf-8').read()
    with open(os.path.join(DS, 'LICENSE-NOTICE.txt'), 'w', encoding='utf-8') as f:
        f.write('fe_D.pt is derived (fine-tuned for spectrum -> fingerprint prediction) from DreaMS (Bushuiev et al., Nature '
                'Biotechnology 2025; weights MIT / CC-BY-4.0, code MIT, re-implemented in code/casmi/dreams_model.py); '
                'redistributed under the same terms with this attribution.\n\n' + lic)
    json.dump(dict(title='casmi26-v4b-models', id=DATASET_ID, licenses=[dict(name='CC-BY-4.0')],
                   description='CASMI 2026 v4b assets: v1 engine code + fe_v4 families/tables, FPNet A/B, DreamsFP D (see '
                               'LICENSE-NOTICE.txt), LightGBM ranker, MANIFEST.json.'),
              open(os.path.join(DS, 'dataset-metadata.json'), 'w'), indent=1)
    if not a.no_notebook:
        cs = cells()
        for c in cs:
            compile(c, 'cell', 'exec')

        def cell(src):
            lines = src.strip('\n').split('\n')
            return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                        source=[l + '\n' for l in lines[:-1]] + [lines[-1]])
        nb = dict(cells=[cell(c) for c in cs], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                  nbformat=4, nbformat_minor=4)
        os.makedirs(NBD, exist_ok=True)
        json.dump(nb, open(os.path.join(NBD, 'casmi26-v4-inference.ipynb'), 'w', encoding='utf-8'), indent=1)
        km = dict(id='ahmedberatozer/casmi26-v4-inference', title='casmi26-v4-inference', code_file='casmi26-v4-inference.ipynb',
                  language='python', kernel_type='notebook', is_private='true', enable_gpu='true', enable_internet='false',
                  dataset_sources=['ahmedberatozer/casmi26-v2-pool', DATASET_ID, 'ahmedberatozer/casmi26-v3-models',
                                   'ahmedberatozer/casmi26-pubchem-tier', 'metric/rdkit-2026-3-3-wheel'],
                  competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], kernel_sources=[])
        json.dump(km, open(os.path.join(NBD, 'kernel-metadata.json'), 'w'), indent=1)
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(DS, '**', '*'), recursive=True) if os.path.isfile(p))
    print(f'[build_v4v1] {DS}: {len(files)} files {size/1e6:.0f} MB, families {fams}, ranker feats {len(rk["features"])} ({len(fam_feats)} family)')


if __name__ == '__main__':
    main()
