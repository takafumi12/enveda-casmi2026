"""PROP-128 段 0 H1 (R6): 同じ lane を NB の loop (p103_s3_nbrun、set) と H の器 (p128_h.py --set lane:<lane>) で回し、211 列を列ごとに比べる。
同じ注入の関数・同じ NB のセルなので全列が一致するはず (違えば H の器の loop の配線の誤り)。rk_feats の 141 列の一致も別に数える。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p128_h1.py --lane mb32
"""
import argparse, json, os, pickle
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
ap = argparse.ArgumentParser(); ap.add_argument('--lane', default='mb32'); ap.add_argument('--tag', default=''); a = ap.parse_args()
nb = pickle.load(open(os.path.join(PR, f'p128/lane/{a.lane}/kroot/kaggle/working/p111_feats.pkl'), 'rb'))
hd = pickle.load(open(os.path.join(PR, f'p128/hfeat/lane_{a.lane}' + (('_' + a.tag) if a.tag else '') + '/c0of1.pkl'), 'rb'))
cols, rk = nb['cols'], nb['rk_feats']
assert hd['meta']['cols'] == cols and hd['meta']['rk_feats'] == rk, '列名の食い違い'
mids = sorted(set(nb['mol']) | set(hd['rec']))
miss = [m for m in mids if m not in nb['mol'] or m not in hd['rec']]
eq = np.zeros(len(cols)); n = 0; nrow_bad = 0; keybad = 0
for m in mids:
    if m in miss:
        continue
    A, B = nb['mol'][m], hd['rec'][m]
    if A['key'] != B['key'] or A['M'].shape != B['M'].shape:
        keybad += 1; continue
    d = np.isclose(A['M'], B['M'], rtol=1e-5, atol=1e-6, equal_nan=True)
    eq += d.sum(0); n += len(d); nrow_bad += int((~d.all(1)).sum())
rate = eq / max(n, 1)
out = dict(lane=a.lane, n_mol=len(mids), missing=len(miss), key_or_shape_mismatch=keybad, n_rows=n, rows_any_diff=nrow_bad,
           cols_all_equal=int((rate == 1).sum()), n_cols=len(cols), rk_all_equal=int(sum(rate[cols.index(c)] == 1 for c in rk)), n_rk=len(rk),
           diff_cols={c: round(float(r), 6) for c, r in zip(cols, rate) if r < 1},
           nb_stats=nb['p128']['stats'], h_stats=hd['meta']['stats'])
json.dump(out, open(os.path.join(ROOT, f'experiments/evidence/p128-k/h1_{a.lane}' + (('_' + a.tag) if a.tag else '') + '.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False))
