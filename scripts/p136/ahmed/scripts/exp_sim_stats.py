"""Quick statistics of simulated rows: per-regime/fold single-feature MRRs, c3 reachability, sizes."""
import os, sys, glob, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.ranker import mrr_at

ap = argparse.ArgumentParser(); ap.add_argument('--rows', default='work/sim0/rows'); a = ap.parse_args()
Xs, ys, gs, metas = [], [], [], []; goff = 0
for f in sorted(glob.glob(f'{a.rows}_*.npz')):
    z = np.load(f, allow_pickle=True); m = pd.read_parquet(f.replace('.npz', '_meta.parquet'))
    feats = list(z['features'])
    Xs.append(z['X']); ys.append(z['y']); gs.append(z['g'] + goff); m['gid'] += goff; metas.append(m); goff += int(z['g'].max()) + 1
X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs); meta = pd.concat(metas, ignore_index=True)
print('rows', len(y), 'groups', len(meta))
print(meta.groupby(['regime', 'fold']).agg(n=('gid', 'size'), has_truth=('has_truth', 'mean'), n_cand=('n_cand', 'median'),
                                          n_gen=('n_gen', 'mean'), truth_gen=('truth_gen', 'mean')).to_string())
for name in ['lib_max', 'ap', 'ap_np', 'a1', 'fz', 'fz_single', 'fz_merged', 'fr_int', 'fr_strict', 'sf_int', 'xs_max', 'xs_merged']:
    if name not in feats:
        continue
    rr = mrr_at(X[:, feats.index(name)].astype(np.float64), y, g); meta['rr'] = rr
    print(f'{name:12s}', ' | '.join(f'{k[0]}/{k[1]}={v:.3f}' for k, v in meta.groupby(['regime', 'fold']).rr.mean().items()))
