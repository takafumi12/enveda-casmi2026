"""Sanity check of channel 1 (library) and channel 2 (analog propagation) on the np holdout.
Pool = train structures only (COCONUT may still be building)."""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.library import Library, SearchCfg
from casmi import structs, chem

ap = argparse.ArgumentParser()
ap.add_argument('--fold', default='np')
ap.add_argument('--n', type=int, default=250)
ap.add_argument('--qlib', type=int, default=9)   # library index used as query source
ap.add_argument('--sim_power', type=float, default=4.0)
ap.add_argument('--exclude_libs', default='')     # analog reference libs to drop, e.g. "0"
ap.add_argument('--ppm', type=float, default=10.0)
ap.add_argument('--aq', default='each')  # analog query: each | merged | top4
ap.add_argument('--skip_c1', action='store_true')
a = ap.parse_args()

L = Library()
split = pd.read_parquet('work/split.parquet')
st = pd.read_parquet('work/train_structs.parquet')
bits = np.load('work/fp_bits.npy')
fp_raw = np.load('work/train_fp_raw.npy')
t0 = time.time()
FP = structs.unpack_bits(fp_raw, bits).astype(np.uint8)
print('fp', FP.shape, f'{time.time()-t0:.0f}s')
smass = st.mass.values
sorder = np.argsort(smass); smass_sorted = smass[sorder]
skey = st.key.values

hold = split[split.fold == a.fold].sid.values
rng = np.random.default_rng(0)
if len(hold) > a.n:
    hold = rng.choice(hold, a.n, replace=False)
cfg = SearchCfg(ppm_win=a.ppm)
# exclusion mask for class-2: all spectra of held-out structures (so the ranker sees no leak)
excl_c2 = np.isin(L.sid, hold)
rep = L.representatives(exclude=excl_c2, key='c2')
lib_filter = None
if a.exclude_libs:
    drop = [int(x) for x in a.exclude_libs.split(',')]
    lib_filter = ~np.isin(L.lib, drop)

r1, r2, r2b = [], [], []
nc = []
for k, sid in enumerate(hold):
    qidx = np.where((L.sid == sid) & (L.lib == a.qlib))[0]
    if len(qidx) == 0:
        continue
    qidx = qidx[:16]
    queries = [(L.mz[L.off[i]:L.off[i+1]], L.it[L.off[i]:L.off[i+1]], int(L.mode[i])) for i in qidx]
    target = float(smass[sid])
    # candidates: train structures within window
    tol = target * a.ppm * 1e-6
    lo = np.searchsorted(smass_sorted, target - tol); hi = np.searchsorted(smass_sorted, target + tol, 'right')
    cand = sorder[lo:hi]
    nc.append(len(cand))
    # class 1: exclude only this structure's query-library spectra
    excl_c1 = (L.sid == sid) & (L.lib == a.qlib)
    if not a.skip_c1:
        d, _ = L.direct_search(queries, target, cfg, exclude=excl_c1)
        lv = np.array([d.get(int(c), {}).get('max', 0.0) for c in cand])
        order = np.argsort(-lv, kind='stable')
        pos = np.where(cand[order] == sid)[0]
        r1.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 and lv[order[pos[0]]] > 0 else 0.0)
    else:
        r1.append(0.0)
    # class 2: analog propagation
    from casmi.spectra import merge_spectra
    if a.aq == 'merged':
        aqs = []
        for md in (1, -1):
            grp = [(m, i_) for m, i_, mo in queries if mo == md]
            if grp:
                mm, ii = merge_spectra(grp); aqs.append((mm, ii, md))
    elif a.aq == 'top4':
        aqs = sorted(queries, key=lambda q: -len(q[0]))[:4]
    else:
        aqs = queries
    an = L.analog_search(aqs, target, cfg, rep, lib_filter=lib_filter)
    if an:
        aid = np.array([s for s, _, _ in an]); asim = np.array([v for _, v, _ in an])
        tan = chem.tanimoto_matrix(FP[cand], FP[aid])
        sc = (tan * (asim ** a.sim_power)[None, :]).max(1)
        order = np.argsort(-sc, kind='stable')
        pos = np.where(cand[order] == sid)[0]
        r2.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0)
        # hit@1 among candidates
    else:
        r2.append(0.0)
    if (k + 1) % 50 == 0:
        print(f'{k+1}: c1 {np.mean(r1):.3f} c2 {np.mean(r2):.3f} ncand median {np.median(nc):.0f} {time.time()-t0:.0f}s', flush=True)
print(f'FINAL fold={a.fold} n={len(r1)}: class1 MRR {np.mean(r1):.3f}  class2(analog) MRR {np.mean(r2):.3f}  '
      f'ncand median {np.median(nc):.0f}')
