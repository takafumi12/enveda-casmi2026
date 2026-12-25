"""v4.2 = FUSION notebook (kernel casmi26-v4-inference, new version): the v3.6 backbone (v1 engine + FPNet A + ranker_0,
public LB 0.354 / 0.358 with PubChem) and the v4 path (engine v6.3 + fe_v4 families + ranker_v4, LB 0.334) produce
one list each; reciprocal-rank fusion (keys = score keys) with the v1 list weighted higher; then the unchanged v3.6
gated PubChem merge (lib_max of the v1 engine). The v4 path runs in a subprocess (both code bases are named 'casmi').

  python work/analysis/fe_v4/make_fusion_nb.py [--w4 0.8] [--k 10]
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4 as B

NBD = os.path.join(R, 'kaggle', 'nb_v4')

SETUP = B.C_SETUP.replace("# CASMI26 v4 = engine v6.3", "# CASMI26 v4.2 FUSION: v3.6 backbone (v1 engine, FPNet A, ranker_0) + v4 path (subprocess) -> RRF -> PubChem merge\n# v4 = engine v6.3").replace(
    "V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))",
    "V2CODE = os.path.dirname(os.path.dirname(find('casmi26-v2-models/**/casmi/engine.py')))\n"
    "V2MOD = os.path.dirname(find('casmi26-v2-models/**/ranker_0.pkl'))\n"
    "V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))").replace(
    "print('V4CODE', V4CODE,", "print('V2CODE', V2CODE, '\\nV2MOD', V2MOD, '\\nV4CODE', V4CODE,")
FUSION_PARAMS = "W1, W4, RRF_K = 1.0, {w4}, {k}          # v1 list weight, v4 list weight, reciprocal-rank constant\n"

WORK = r'''# work dir (pool symlinks) + spectrum cache, built with the v1 code (build.py is byte-identical in v1 and v6.3)
sys.path.insert(0, V2CODE)
os.makedirs('work', exist_ok=True)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy']:
    src = os.path.join(POOL_DIR, f)
    dst = f'work/{f}'
    if not os.path.exists(dst):
        os.symlink(src, dst)
from casmi.build import build_spec_cache
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
print(f'cache built {time.time()-T0:.0f}s')
'''

RUNNER_HEAD = r'''# v4 path runner (subprocess): python v4_runner.py <V4CODE> <V4MOD> <COMP> <out_json>
import os, sys, json, time, random, hashlib
T0 = time.time()
V4CODE, V4MOD, COMP, OUT = sys.argv[1:5]
sys.path.insert(0, V4CODE); sys.path.insert(0, os.path.join(V4CODE, 'fe_v4'))
PRESET = 'moderate'; SEED = 0
MAN = json.load(open(os.path.join(V4MOD, 'MANIFEST.json')))
import rdkit
'''
RUNNER_TAIL = r'''
json.dump({mid: [list(s), [k for k in ks], float(lm)] for mid, (s, ks, lm) in BASE.items()}, open(OUT, 'w'))
print('v4 runner done', len(BASE), f'{time.time()-T0:.0f}s', flush=True)
'''

V4SUB = r'''# v4 path in its own process (engine v6.3 + fe_v4 families + ranker_v4): lists per molecule -> v4_lists.json
open('/kaggle/working/v4_runner.py', 'w').write(RUNNER4)
L4 = {}
try:
    rr = subprocess.run([sys.executable, '/kaggle/working/v4_runner.py', V4CODE, V4MOD, COMP, '/kaggle/working/v4_lists.json'],
                        capture_output=True, text=True, timeout=5 * 3600, cwd='/kaggle/working')
    print(rr.stdout[-4000:]); print(rr.stderr[-3000:])
    L4 = json.load(open('/kaggle/working/v4_lists.json'))
except Exception as e:
    print('V4 PATH FAILED -> v1 lists only:', repr(e))
print('v4 lists', len(L4), f'{time.time()-T0:.0f}s')
'''

V1 = r'''# v1 engine (the v3.6 backbone): pool + FPNet A (casmi26-v2-models) + ranker_0, moderate generation
import numpy as np, pandas as pd, torch
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg
from casmi.ranker import RankerBag
from casmi import fpnet, chem
import casmi; print('casmi from', casmi.__file__)
assert os.path.abspath(casmi.__file__).startswith(os.path.abspath(V2CODE)), casmi.__file__
models = sorted(glob.glob(V2MOD + '/fpnet_*.pt'))
assert len(models) == 1, models
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
Lb = Library('work'); Pb = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
bank = fpnet.ModelBank(models, device=dev)
E1 = Engine(Lb, Pb, tfp, EngineCfg(generate=True), bank)
rb1 = RankerBag.load(V2MOD + '/ranker_0.pkl')
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE1 = {}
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
            C, X, info = E1.run(spectra, target)
            lib_max = float(info.get('lib_max', 0.0))
            if len(C.pid):
                score = rb1.predict(X)
                order = np.argsort(-score, kind='stable')
                seen = set()
                for i in order:
                    k = C.key[i]
                    if k in seen: continue
                    seen.add(k); smis.append(C.smiles[i]); keys.append(k)
                    if len(smis) >= 25: break
        except Exception as e:
            print('ERROR', mid, repr(e))
    BASE1[mid] = (smis, keys, lib_max)
    if (gi + 1) % 50 == 0 or gi == len(mols) - 1:
        print(f'  v1 {gi+1}/{len(mols)} molecules {time.time()-T0:.0f}s', flush=True)
'''

FUSE = r'''# reciprocal-rank fusion of the v1 and v4 lists (by score key; v1 wins exact ties), then the v3.6 PubChem merge
def rrf(lists, weights, k=RRF_K, n=25):
    sc, first, smi = {}, {}, {}
    for li, (smis, keys) in enumerate(lists):
        seen = set()
        for r, (s, kk) in enumerate(zip(smis, keys)):
            kk = kk or s
            if kk in seen:
                continue
            seen.add(kk)
            sc[kk] = sc.get(kk, 0.0) + weights[li] / (k + r + 1)
            smi.setdefault(kk, s); first.setdefault(kk, (li, r))
    order = sorted(sc, key=lambda kk: (-sc[kk], first[kk]))[:n]
    return [smi[kk] for kk in order], order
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
rows, stats = [], dict(untouched=0, gentle=0, aggressive=0, no_pc=0, fused=0, v1_only=0, top1_changed=0)
for mid in te.molecule_id.unique():
    s1, k1, lib_max = BASE1.get(mid, ([], [], 0.0))
    l4 = L4.get(mid)
    if l4 and l4[0] and l4[0] != ['CCO']:
        smis, keys = rrf([(s1, k1), (l4[0], l4[1])], [W1, W4]); stats['fused'] += 1
        stats['top1_changed'] += int(bool(s1) and smis[0] != s1[0])
    else:
        smis, keys = s1, k1; stats['v1_only'] += 1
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
print('fusion / merge stats', stats)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--w4', type=float, default=0.8); ap.add_argument('--k', type=float, default=10)
    a = ap.parse_args()
    runner = RUNNER_HEAD + B.C_NBPATH + '\n' + B.C_LOAD.replace("'run_manifest.json'", "'run_manifest_v4.json'") + '\n' + \
        B.C_RUN.replace("'diag.csv'", "'diag_v4.csv'") + RUNNER_TAIL
    compile(runner, 'v4_runner', 'exec')
    cells = [SETUP.replace("SLOTS_AGG, SLOTS_GENTLE", FUSION_PARAMS.format(w4=a.w4, k=a.k) + "SLOTS_AGG, SLOTS_GENTLE", 1),
             B.pubchem_cell(), WORK, 'RUNNER4 = ' + repr(runner) + '\n' + V4SUB, V1, FUSE]
    for c in cells:
        compile(c, 'cell', 'exec')

    def cell(src):
        lines = src.strip('\n').split('\n')
        return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                    source=[l + '\n' for l in lines[:-1]] + [lines[-1]])
    nb = dict(cells=[cell(c) for c in cells], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
              nbformat=4, nbformat_minor=4)
    os.makedirs(NBD, exist_ok=True)
    with open(os.path.join(NBD, 'casmi26-v4-inference.ipynb'), 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    km = json.load(open(os.path.join(NBD, 'kernel-metadata.json')))
    km['dataset_sources'] = ['ahmedberatozer/casmi26-v2-pool', 'ahmedberatozer/casmi26-v2-models', B.DATASET_ID,
                             'ahmedberatozer/casmi26-v3-models', 'ahmedberatozer/casmi26-pubchem-tier', 'metric/rdkit-2026-3-3-wheel']
    with open(os.path.join(NBD, 'kernel-metadata.json'), 'w') as f:
        json.dump(km, f, indent=1)
    print('fusion notebook written', NBD, 'w4', a.w4, 'k', a.k)


if __name__ == '__main__':
    main()
