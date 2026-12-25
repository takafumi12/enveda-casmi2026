"""Diagnostic (offline): evalfe's provenance statistic for base vs a family variant, STRATIFIED by decoys that share the
truth's formula (isomers) vs not, with the loss reduction relative to the base error of each stratum. Reproduces
evalfe's OOF exactly (same group set / folds / params / seed 0 / 300 rounds; base OOF from the evalfe cache).
COCONUT-only decoys are more often isomers than train-derived decoys, so an isomer-discrimination family is expected
to show a larger absolute COCONUT-side gain; the stratified loss reduction separates that from provenance use.

  python work/analysis/fe_v4/provstrat_fam.py --fams fragnet [--only a,b] [--rr eval/<tag>_rr.parquet]
"""
import sys, os, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, ctxlib
from evalfe import load_family, oof, EV

ap = argparse.ArgumentParser(); ap.add_argument('--fams', required=True); ap.add_argument('--only', default='')
ap.add_argument('--rr', default=''); a = ap.parse_args()
fams = a.fams.split(',')
with ctxlib.FileLock():
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    FD = {}; names = []
    for f in fams:
        d, nm = load_family(f); FD[f] = d; names += [f'{f}:{x}' for x in nm]
    ids, _ = load_family('ids')
    cov = set(ids)
    for f in fams:
        cov &= set(FD[f])
    if a.rr:
        cov &= set(pd.read_parquet(a.rr).ug.values)
    m = meta[meta.ug.isin(cov) & (meta.has_truth > 0)].sort_values('ug').reset_index(drop=True)
    ugs = m.ug.values
    only = set(x for x in a.only.split(',') if x)
    cols = [j for j, f in enumerate(names) if not only or f in only or f.split(':')[1] in only]
    Xb, Xn, Y, PID, gsz = [], [], [], [], []
    for u in ugs:
        X, y = base.get(u); Xb.append(X); Y.append(y); gsz.append(len(y)); PID.append(ids[u][:, 0])
        Xn.append(np.concatenate([FD[f][u] for f in fams], 1)[:, cols])
    Xb = np.concatenate(Xb).astype(np.float32); Xn = np.concatenate(Xn).astype(np.float32); Y = np.concatenate(Y)
    PID = np.concatenate(PID).astype(np.int64); gsz = np.array(gsz)
    usid = np.unique(m.sid.values); perm = np.random.default_rng(0).permutation(len(usid))
    fos = dict(zip(usid, perm % 5)); gfold = np.array([fos[s] for s in m.sid.values])
    starts = np.r_[0, np.cumsum(gsz)[:-1]]; ends = np.cumsum(gsz)
    bnames = list(ctxlib.FEATURES)
    h = hashlib.md5((','.join(map(str, ugs)) + '|' + ','.join(bnames) + '|300|0').encode()).hexdigest()[:12]
    pb = np.load(f'{EV}/base_{h}.npy')
    pv = oof(np.concatenate([Xb, Xn], 1), Y, gsz, gfold, bnames + [names[j].replace(':', '__') for j in cols], 300, 6, 0)
pm = pd.read_parquet(os.path.join(ctxlib.ROOT, 'work/pool_meta.parquet'), columns=['src', 'formula'])
psrc = pm.src.values; pform = pm.formula.values
acc = {}
for nm_, p in (('base', pb), ('new', pv)):
    S = np.zeros((2, 2, 2))
    for i in np.flatnonzero(m.regime.isin(['c2', 'c2L0.85', 'c2L0.70', 'c2L0.55']).values):
        a_, b_ = starts[i], ends[i]; ys = Y[a_:b_]; ss = p[a_:b_]; pid = PID[a_:b_]
        ts = ss[ys > 0].max(); t = np.flatnonzero(ys > 0)[0]
        tf = pform[pid[t]] if pid[t] >= 0 else None
        dec = (ys == 0) & (pid >= 0)
        s_ = np.where(dec, psrc[np.maximum(pid, 0)], 0)
        same = np.array([x >= 0 and pform[x] == tf for x in pid])
        for sf in (0, 1):
            for k, msk in enumerate((dec & ((s_ == 1) | (s_ == 3)), dec & (s_ == 2))):
                mm = msk & (same == bool(sf))
                S[sf, k, 0] += (ss[mm] < ts).sum() + 0.5 * (ss[mm] == ts).sum(); S[sf, k, 1] += mm.sum()
    acc[nm_] = S
print(f'{a.fams} only={a.only or "all"}: {len(m)} groups (C2FAM stratified provenance)')
for sf, lab in ((1, 'same-formula decoys'), (0, 'other-formula decoys')):
    for k, src in ((0, 'train'), (1, 'coconut')):
        b = acc['base'][sf, k]; v = acc['new'][sf, k]
        print(f'{lab:22s} {src:8s} n={int(b[1]):8d}  base {b[0]/b[1]:.4f}  new {v[0]/v[1]:.4f}  gain {(v[0]-b[0])/b[1]:+.4f}  '
              f'loss-reduction {((v[0]-b[0])/b[1])/max(1-b[0]/b[1],1e-9):+.3f}', flush=True)
tot = {nm_: acc[nm_].sum(0) for nm_ in acc}
for k, src in ((0, 'train'), (1, 'coconut')):
    b = tot['base'][k]; v = tot['new'][k]
    print(f'{"all decoys":22s} {src:8s} n={int(b[1]):8d}  base {b[0]/b[1]:.4f}  new {v[0]/v[1]:.4f}  gain {(v[0]-b[0])/b[1]:+.4f}  '
          f'loss-reduction {((v[0]-b[0])/b[1])/max(1-b[0]/b[1],1e-9):+.3f}')
