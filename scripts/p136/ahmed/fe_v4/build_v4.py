"""Build the CASMI26 v4 Kaggle package (NOTHING is pushed here).

  kaggle/ds_models_v4/   dataset ahmedberatozer/casmi26-v4-models
      code/casmi/*.py            engine v6.3 (work/analysis/engine_v6/code/casmi)
      code/fe_v4/*.py, fams/     v4 inference path (hooks, ctxlib, chemfeat, v4engine) + the selected feature families
      code/fe_v4/res/...         precomputed per-structure tables the families need (full pool by pid, train by sid)
      fpnet_0.pt, fpnet_1.pt     FPNet A, B (the engine bank; the ranker rows were simulated with exactly these)
      dreams_D.pt                DreamsFP D (feature family inputs only; not in the engine bank)   [optional]
      ranker_v4.pkl              RankerBag over base FEATURES + '<family>__<feature>' names
      MANIFEST.json              sha256 of every file, families, ranker provenance
  kaggle/nb_v4/          kernel ahmedberatozer/casmi26-v4-inference
      datasets: casmi26-v2-pool (pool), casmi26-v4-models, casmi26-v3-models (PubChem channel code + A/B, as v3.6),
                casmi26-pubchem-tier, rdkit wheel

  python work/analysis/fe_v4/build_v4.py --fams model_views,isomer --ranker work/analysis/fe_v4/rankers/ranker_v4.pkl \
         [--dreams work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt] [--ds_dir <dir> --link --no_notebook]
"""
import os, sys, json, time, shutil, hashlib, argparse, glob
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
V6CODE = os.path.join(R, 'work', 'analysis', 'engine_v6', 'code', 'casmi')
DS = os.path.join(R, 'kaggle', 'ds_models_v4')
NBD = os.path.join(R, 'kaggle', 'nb_v4')
DATASET_ID = 'ahmedberatozer/casmi26-v4-models'
KERNEL_ID = 'ahmedberatozer/casmi26-v4-inference'
PRESET = 'moderate'
MODELS_AB = ['work/fpnet_a.pt', 'work/fpnet_b.pt']
FE_CODE = ['ctxlib.py', 'chemfeat.py', 'hooks.py', 'v4engine.py', 'fragcaps.py']


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


C_SETUP = r'''# CASMI26 v4 = engine v6.3 (FPNet A+B, moderate class-3 generation) + fe_v4 feature families (+ DreamsFP D views)
# + LightGBM ranker trained on the leak-free simulation sim10_s2 (engine features + family features, by name)
# + the v3.6 gated PubChem-only channel (unchanged). Built by work/analysis/fe_v4/build_v4.py -- edit there.
import os, sys, glob, re, subprocess, time, json, hashlib, random
T0 = time.time()
PRESET = 'moderate'
SEED = 0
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
V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4-models/**/casmi/engine.py')))
V4MOD = os.path.dirname(find('casmi26-v4-models/**/MANIFEST.json'))
V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))
V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))
POOL_DIR = os.path.dirname(find('pool_meta.parquet'))
PC_DIR = os.path.dirname(find('pc_smiles.npy'))
COMP = os.path.dirname(find('test.parquet'))
MAN = json.load(open(os.path.join(V4MOD, 'MANIFEST.json')))
assert MAN.get('preset') == PRESET, (MAN.get('preset'), PRESET)
bad = []
for rel, h in sorted(MAN['files'].items()):     # deployment exactness: every code / table / model file as built
    p = os.path.join(V4CODE, rel[len('code/'):]) if rel.startswith('code/') else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f'dataset files differ from MANIFEST.json: {bad}'
print('V4CODE', V4CODE, '\nV4MOD', V4MOD, '\nV3CODE', V3CODE, '\nV3MOD', V3MOD, '\nPOOL', POOL_DIR, '\nPC', PC_DIR, '\nCOMP', COMP)
print(f"{len(MAN['files'])} files match MANIFEST.json; families {MAN['families']}", f'{time.time()-T0:.0f}s')
'''

C_PUBCHEM_HEAD = '# PubChem-only channel in its own process (S1 code snapshot + FPNet A+B of casmi26-v3-models) -- identical to v3.6\n'
C_PUBCHEM_TAIL = r'''
open('/kaggle/working/probe_core2.py', 'w').write(CORE)
open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)
PC = {}
try:
    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py', V3CODE, V3MOD, POOL_DIR, PC_DIR,
                         os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4'],
                        capture_output=True, text=True, timeout=4 * 3600)
    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])
    PC = json.load(open('/kaggle/working/pc_lists.json'))
except Exception as e:
    print('PUBCHEM CHANNEL FAILED -> base lists only:', repr(e))
print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')
'''

C_WORK = r'''# work dir: pool + fingerprints from the pool dataset; spectrum cache rebuilt from train.parquet with the engine's build.py
sys.path.insert(0, V4CODE); sys.path.insert(0, os.path.join(V4CODE, 'fe_v4'))
os.makedirs('work', exist_ok=True)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy']:
    src = os.path.join(POOL_DIR, f)
    dst = f'work/{f}'
    if not os.path.exists(dst):
        os.symlink(src, dst)
from casmi.build import build_spec_cache
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
import casmi, v4engine; print('casmi from', casmi.__file__, '| v4engine from', v4engine.__file__)
print(f'cache built {time.time()-T0:.0f}s')
'''

C_NBPATH = r'''# [nbpath] per-molecule code path (no Kaggle paths in this cell)
import numpy as np, torch
from casmi.engine import FEATURES, COL, BANNED_FEATURES, ENGINE_VERSION
from casmi.pipeline import build_engine, spectra_from_rows, target_from_rows, predict_list
from casmi.ranker import RankerBag
import v4engine

TOPK = 25
FALLBACK = 'CCO'


def load_ranker_v4(path, fam_names):
    rb = RankerBag.load(path)
    have = set(FEATURES) | set(fam_names)
    missing = [f for f in rb.features if f not in have]
    banned = [f for f in rb.features if f in BANNED_FEATURES or f.split('__')[-1] in BANNED_FEATURES or f.startswith('ids__')]
    if missing or banned:
        raise ValueError(f'ranker does not match the v4 path: missing {missing} banned {banned}')
    return rb


def molecule_predict_v4(V, rb, sub, target=None, **sim):
    """test.parquet rows of ONE molecule -> (<= 25 SMILES, keys, info). Ranker applied by feature name."""
    if target is None:
        target = target_from_rows(sub)
    if target is None:
        return [FALLBACK], [], dict(n_cand=0, error='no finite neutral mass')
    C, X, F, names, info = V.run(spectra_from_rows(sub), target, **sim)
    if len(C.pid) == 0:
        return [FALLBACK], [], info
    Xa = np.concatenate([X, F], 1); na = list(FEATURES) + list(names)
    miss = [f for f in rb.features if f not in set(na)]
    assert not miss, f'ranker features not produced by the v4 path (would be zero-filled): {miss}'
    score = rb.predict(Xa, na)
    smis = predict_list(C, score, TOPK)
    kmap = dict(zip(C.smiles, C.key))
    return (smis or [FALLBACK]), [kmap.get(s) for s in smis], info
'''

C_LOAD = r'''# engine (A+B bank), v4 path (hooks + DreamsFP D + families), ranker
import pandas as pd, lightgbm
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
models = [os.path.join(V4MOD, m['file']) for m in MAN['models']]
E = build_engine('work', models, PRESET, dev, mmap=True)
dpaths = [os.path.join(V4MOD, d['file']) for d in sorted(MAN.get('dreams') or [], key=lambda d: d['slot'])]
V = v4engine.V4(E, dpaths, MAN['families'], device=dev)
rb = load_ranker_v4(os.path.join(V4MOD, MAN['ranker']['file']), MAN['family_features'])
if 'derivation' in MAN['families']:                    # RDKit-version check of the class-3 prior port (site priors)
    n_bad = V.mods['derivation'].self_test()
    print('derivation prior self-test mismatches:', n_bad)
    assert n_bad == 0, 'RDKit build differs from the one the derivation priors were built with'
RUN = dict(kernel='casmi26-v4-inference', started=time.strftime('%Y-%m-%d %H:%M:%S'), engine=ENGINE_VERSION,
           preset=PRESET, families=MAN['families'], device=dev,
           gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None, bank=E.bank.describe(),
           dreams=[Db.describe() for Db in V.Ds],
           ranker=dict(n_features=len(rb.features), n_boosters=len(rb.boosters), rounds=rb.rounds, manifest=MAN.get('ranker')),
           versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                         rdkit=rdkit.__version__, lightgbm=lightgbm.__version__, pandas=pd.__version__))
json.dump(RUN, open('run_manifest.json', 'w'), indent=1, default=str)
print(json.dumps({k: RUN[k] for k in ('engine', 'preset', 'families', 'device', 'gpu')}, default=str), 'ranker features', len(rb.features))
'''

C_RUN = r'''# all molecules -> base lists
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
mols = list(te.groupby('molecule_id', sort=False))
BASE, diag, n_err = {}, [], 0
for gi, (mid, g) in enumerate(mols):
    try:
        smis, keys, info = molecule_predict_v4(V, rb, g)
    except Exception as e:
        print('ERROR', mid, repr(e)); n_err += 1
        smis, keys, info = [FALLBACK], [], dict(error=repr(e))
    BASE[mid] = (smis, keys, float(info.get('lib_max', 0.0) or 0.0))
    diag.append(dict(molecule_id=mid, n_spec=len(g), top1=smis[0], **{k: info.get(k) for k in ('n_cand', 'n_gen', 'lib_max', 'fzmax', 'error')}))
    if (gi + 1) % 25 == 0 or gi == len(mols) - 1:
        print(f'  {gi+1}/{len(mols)} molecules {time.time()-T0:.0f}s', flush=True)
pd.DataFrame(diag).to_csv('diag.csv', index=False)
print('errors', n_err)
'''

C_MERGE = r'''# gated PubChem merge (v3.6 rule) -> submission.csv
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
    smis, keys, lib_max = BASE.get(mid, ([FALLBACK], [], 0.0))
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
    if not final: final = [FALLBACK]
    rows.append((mid, ';'.join(final[:25])))
print('merge stats', stats)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna(FALLBACK)
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
RUN.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), secs=round(time.time() - T0), merge=stats, n_errors=n_err,
           submission_sha256=sha256('submission.csv'))
json.dump(RUN, open('run_manifest.json', 'w'), indent=1, default=str)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()
'''


def pubchem_cell():
    core = open(os.path.join(R, 'work/analysis/final_sub/probe_core2.py'), encoding='utf-8').read()
    runner = open(os.path.join(R, 'work/analysis/final_sub/pc_runner.py'), encoding='utf-8').read()
    return C_PUBCHEM_HEAD + 'CORE = ' + repr(core) + '\nRUNNER = ' + repr(runner) + C_PUBCHEM_TAIL


def cells():
    return [C_SETUP, pubchem_cell(), C_WORK, C_NBPATH, C_LOAD, C_RUN, C_MERGE]


def write_notebook():
    os.makedirs(NBD, exist_ok=True)
    cs = cells()
    for c in cs:
        compile(c, 'cell', 'exec')

    def cell(src):
        lines = src.strip('\n').split('\n')
        return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                    source=[l + '\n' for l in lines[:-1]] + [lines[-1]])
    nb = dict(cells=[cell(c) for c in cs], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
              nbformat=4, nbformat_minor=4)
    with open(os.path.join(NBD, 'casmi26-v4-inference.ipynb'), 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    km = dict(id=KERNEL_ID, title='casmi26-v4-inference', code_file='casmi26-v4-inference.ipynb', language='python',
              kernel_type='notebook', is_private='true', enable_gpu='true', enable_internet='false',
              dataset_sources=['ahmedberatozer/casmi26-v2-pool', DATASET_ID, 'ahmedberatozer/casmi26-v3-models',
                               'ahmedberatozer/casmi26-pubchem-tier', 'metric/rdkit-2026-3-3-wheel'],
              competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], kernel_sources=[])
    with open(os.path.join(NBD, 'kernel-metadata.json'), 'w') as f:
        json.dump(km, f, indent=1)


def put(src, rel, files, link):
    dst = os.path.join(DS, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    (os.link if link else shutil.copy2)(src, dst)
    files[rel.replace('\\', '/')] = sha256(dst)


def main():
    global DS
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--dreams', default=''); ap.add_argument('--link', action='store_true')
    ap.add_argument('--ds_dir', default=''); ap.add_argument('--no_notebook', action='store_true')
    a = ap.parse_args()
    if a.ds_dir:
        DS = os.path.abspath(a.ds_dir)
    fams = [f for f in a.fams.split(',') if f]
    assert 'ids' not in fams
    if os.path.isdir(DS):
        shutil.rmtree(DS)
    os.makedirs(DS)
    files = {}
    for p in sorted(glob.glob(os.path.join(V6CODE, '*.py'))):
        put(p, f'code/casmi/{os.path.basename(p)}', files, False)
    for f in FE_CODE:
        put(os.path.join(HERE, f), f'code/fe_v4/{f}', files, False)
    put(os.path.join(HERE, 'fams', '__init__.py'), 'code/fe_v4/fams/__init__.py', files, False)
    for f in fams:
        put(os.path.join(HERE, 'fams', f'{f}.py'), f'code/fe_v4/fams/{f}.py', files, False)
    res_dirs = [f for f in fams if os.path.isdir(os.path.join(HERE, 'res', f))]
    if any('chemfeat' in open(os.path.join(HERE, 'fams', f'{f}.py'), encoding='utf-8').read().split('"""', 2)[-1] for f in fams):
        res_dirs = ['common'] + res_dirs
    for d in res_dirs:
        for p in sorted(glob.glob(os.path.join(HERE, 'res', d, '**', '*'), recursive=True)):
            if os.path.isfile(p) and not p.endswith(('.log', '.tmp')):
                put(p, 'code/fe_v4/res/' + os.path.relpath(p, os.path.join(HERE, 'res')).replace('\\', '/'), files, a.link)
    models = []
    for i, p in enumerate(MODELS_AB):
        put(os.path.join(R, p), f'fpnet_{i}.pt', files, a.link)
        models.append(dict(file=f'fpnet_{i}.pt', source=p, sha256=files[f'fpnet_{i}.pt']))
    dreams = []                                   # model slots 2, 3, ... (slot order of the offline contexts)
    for i, dp in enumerate([x for x in a.dreams.split(',') if x]):
        fn = 'dreams_D.pt' if i == 0 else f'dreams_D{i + 1}.pt'
        put(os.path.join(R, dp), fn, files, a.link)
        dreams.append(dict(file=fn, source=dp, slot=2 + i, sha256=files[fn]))
    put(os.path.join(R, a.ranker) if not os.path.isabs(a.ranker) else a.ranker, 'ranker_v4.pkl', files, False)
    sys.path.insert(0, os.path.dirname(V6CODE))
    import pickle
    rk = pickle.load(open(os.path.join(DS, 'ranker_v4.pkl'), 'rb'))
    fam_feats = [f for f in rk['features'] if '__' in f]
    assert all(f.split('__')[0] in fams for f in fam_feats), 'ranker uses a family that is not packaged'
    man = dict(dataset=DATASET_ID, kernel=KERNEL_ID, created=time.strftime('%Y-%m-%d %H:%M:%S'), engine='v6.3',
               preset=PRESET, families=fams, family_features=fam_feats, models=models, dreams=dreams,
               ranker=dict(file='ranker_v4.pkl', source=a.ranker, n_features=len(rk['features']),
                           n_boosters=len(rk['boosters']), rounds=rk['rounds'], sha256=files['ranker_v4.pkl']),
               ranker_rows='work/analysis/engine_v6/sim10_s2 (engine v6.3, A+B fp16, moderate, seed 10) + fe_v4 contexts',
               files=files)
    with open(os.path.join(DS, 'MANIFEST.json'), 'w') as f:
        json.dump(man, f, indent=1, default=str)
    if dreams:
        lic = open(os.path.join(R, 'work/analysis/research_dreams/dreams_src/LICENSE'), encoding='utf-8').read()
        notice = ('dreams_D.pt is derived (fine-tuned for spectrum -> fingerprint prediction on the CASMI 2026 training data) '
                  'from the DreaMS self-supervised model: Bushuiev R. et al., Nature Biotechnology (2025); pretrained weights '
                  'ssl_model.ckpt MIT (huggingface roman-bushuiev/DreaMS) and CC-BY-4.0 (zenodo 10997887); architecture code '
                  'MIT (github pluskal-lab/DreaMS), re-implemented in code/casmi/dreams_model.py. Redistributed under the '
                  'same terms with this attribution.\n\nDreaMS code licence:\n')
        with open(os.path.join(DS, 'LICENSE-NOTICE.txt'), 'w', encoding='utf-8') as f:
            f.write(notice + lic)
    meta = dict(title='casmi26-v4-models', id=DATASET_ID, licenses=[dict(name='CC-BY-4.0')],
                description='CASMI 2026 (Enveda) v4 inference assets: engine v6.3 code, fe_v4 feature families and tables, '
                            'FPNet A/B, optional DreamsFP D (DreaMS-derived, see LICENSE-NOTICE.txt), LightGBM ranker, MANIFEST.json.')
    with open(os.path.join(DS, 'dataset-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    if not a.no_notebook:
        write_notebook()
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(DS, '**', '*'), recursive=True) if os.path.isfile(p))
    print(f'[build_v4] {DS}: {len(files)} files, {size/1e6:.1f} MB, families {fams}, ranker feats {len(rk["features"])} '
          f'({len(fam_feats)} family); notebook {NBD if not a.no_notebook else "-"}')


if __name__ == '__main__':
    main()
