"""Feature-group ablation of the ranker (grouped CV) to find leaks / measure channel value."""
import os, sys, glob, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.ranker import cv_report

ap = argparse.ArgumentParser()
ap.add_argument('--rows', default='work/sim0/rows'); ap.add_argument('--regimes', default='c1,c2')
ap.add_argument('--rounds', type=int, default=200); ap.add_argument('--threads', type=int, default=6)
ap.add_argument('--max_groups', type=int, default=4000)
ap.add_argument('--groups', default='')   # ablation groups to run, comma-separated names; empty = all
a = ap.parse_args()
sys.argv = ['x']
exec(open(os.path.join(os.path.dirname(__file__), '08_train_ranker.py')).read().split('def main')[0])
X, y, g, meta, feats = load_rows(a.rows)
keep = meta.regime.isin(a.regimes.split(',')).values & (meta.has_truth.values > 0)
rng = np.random.default_rng(0)
gk = meta.gid.values[keep]
if len(gk) > a.max_groups:
    gk = np.sort(rng.choice(gk, a.max_groups, replace=False))
rows = np.isin(g, gk)
X, y, g, meta = X[rows], y[rows], g[rows], meta[meta.gid.isin(gk)].reset_index(drop=True)
print('rows', len(y), 'groups', len(meta), meta.groupby(['regime', 'fold']).size().to_dict())
GROUPS = {
    'all': [],
    'no_lib': [f for f in feats if f.startswith('lib_') or f in ('agree_lib', 'lib_x_fz')],
    'no_mass': ['mass_ppm', 'mass_ppm_rank'],
    'no_gen': [f for f in feats if f.startswith('gen_') or f in ('is_gen', 'n_gen')],
    'no_frag': [f for f in feats if f.startswith('fr_')],
    'no_sf': [f for f in feats if f.startswith('sf_') or f.startswith('formula')],
    'no_analog': [f for f in feats if f in ('ap', 'a1', 'best_tan', 'top_tan', 'mean_tan', 'ap_rank', 'ap_gap', 'ap_grp_max', 'top_sim',
                                             'ap_np', 'best_tan_np', 'top_sim_np', 'ap_np_gap', 'ap_sum', 'n_analog_hi', 'tan_zero_shift', 'agree_ap', 'ap_x_fz')],
    'no_model': [f for f in feats if f.startswith('fz') or f.startswith('fp_') or f.startswith('el_') or f in ('lib_x_fz', 'ap_x_fz', 'agree_lib', 'agree_ap', 'fr_x_fz', 'gen_rank_fz')],
    'no_size': ['n_heavy', 'fp_bits'],
    'no_lib_mass_gen': None,
}
GROUPS['no_lib_mass_gen'] = GROUPS['no_lib'] + GROUPS['no_mass'] + GROUPS['no_gen']
names = a.groups.split(',') if a.groups else list(GROUPS)
for name in names:
    drop = GROUPS[name]
    kcols = [i for i, f in enumerate(feats) if f not in drop]
    t0 = time.time()
    res, _ = cv_report(X[:, kcols], y, g, meta, [feats[i] for i in kcols], dict(num_threads=a.threads), a.rounds, seeds=(0,), verbose=False)
    print(f'{name:16s} ' + ' '.join(f'{k}={v:.3f}' for k, v in sorted(res.items())) + f'  ({time.time()-t0:.0f}s)', flush=True)
