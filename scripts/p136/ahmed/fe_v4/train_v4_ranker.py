"""Final v4 ranker: RankerBag (engine_v6 casmi.ranker) on ALL sim10_s2 groups with a truth, base FEATURES +
'<family>__<feature>' columns (names identical to v4engine.V4.features).

  python work/analysis/fe_v4/train_v4_ranker.py --fams model_views,isomer --drop fam__x --out work/analysis/fe_v4/rankers/ranker_v4.pkl
"""
import os, sys, time, argparse, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import ctxlib
from evalfe import load_family


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', default=''); ap.add_argument('--drop', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=700); ap.add_argument('--lr', type=float, default=0.03)
    ap.add_argument('--seeds', default='0,1,2,3'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--base_drop', default='')
    ap.add_argument('--only', default='')          # qualified 'fam:feat' (or bare feat) list to keep
    ap.add_argument('--train_w', default='')       # '' | wtemp
    a = ap.parse_args()
    from casmi.ranker import RankerBag
    t0 = time.time()
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    fams = [f for f in a.fams.split(',') if f]
    FD = {f: load_family(f) for f in fams}
    ids, _ = load_family('ids')
    cov = set(ids)
    for f in fams:
        cov &= set(FD[f][0])
    m = meta[meta.ug.isin(cov) & (meta.has_truth > 0)].sort_values('ug')
    drop = set(x for x in a.drop.split(',') if x); bdrop = set(x for x in a.base_drop.split(',') if x)
    bcols = [i for i, f in enumerate(base.features) if f not in bdrop]
    names = [base.features[i] for i in bcols]
    sel = []
    for f in fams:
        for j, n in enumerate(FD[f][1]):
            only = set(x for x in a.only.split(',') if x)
            if only and f'{f}:{n}' not in only and n not in only:
                continue
            if f'{f}__{n}' not in drop and n not in drop:
                sel.append((f, j)); names.append(f'{f}__{n}')
    Xs, ys, gs = [], [], []
    for u in m.ug.values:
        X, y = base.get(u)
        cols = [X[:, bcols]] + [FD[f][0][u][:, [j]] for f, j in sel]
        Xs.append(np.concatenate(cols, 1)); ys.append(y); gs.append(np.full(len(y), u, np.int64))
    X = np.concatenate(Xs).astype(np.float32); y = np.concatenate(ys).astype(np.float32); g = np.concatenate(gs)
    print(f'groups {len(m)} of {len(meta)} (coverage {len(cov)}), rows {len(y)}, features {len(names)} ({time.time()-t0:.0f}s)', flush=True)
    params = {'objective': 'lambdarank', 'metric': 'None', 'learning_rate': a.lr, 'num_leaves': 63, 'min_data_in_leaf': 40,
              'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0, 'max_depth': -1,
              'lambdarank_truncation_level': 30, 'label_gain': [0, 1], 'verbose': -1, 'num_threads': a.threads}
    rb = RankerBag(names, params, a.rounds)
    w = None
    if a.train_w == 'wtemp':
        import pandas as pd
        gq = pd.read_csv(os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv')).groupby('sid').g.mean()
        gg = m.sid.map(gq).values; cap = np.nanquantile(gg, 0.98)
        gw = np.where(np.isfinite(gg), np.exp(0.5 * np.clip(gg, None, cap)), 1.0); gw = gw / gw.mean()
        w = np.concatenate([np.full(len(base.get(u)[1]), wv, np.float32) for u, wv in zip(m.ug.values, gw)])
    rb.fit(X, y, g, w=w, seeds=tuple(int(s) for s in a.seeds.split(',')))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rb.save(a.out)
    imp = np.mean([b.feature_importance('gain') for b in rb.boosters], 0)
    top = sorted(zip(names, imp), key=lambda x: -x[1])[:30]
    json.dump(dict(fams=fams, only=a.only, train_w=a.train_w, drop=sorted(drop), base_drop=sorted(bdrop), n_groups=int(len(m)), n_rows=int(len(y)),
                   features=names, params=params, rounds=a.rounds, seeds=a.seeds, top_gain=[(n, float(v)) for n, v in top]),
              open(a.out.replace('.pkl', '.json'), 'w'), indent=1)
    print('saved', a.out, f'{time.time()-t0:.0f}s'); print('top gain:', [(n, round(v)) for n, v in top[:15]])


if __name__ == '__main__':
    if '--no_lock' in sys.argv:
        sys.argv.remove('--no_lock'); main()
    else:
        with ctxlib.FileLock():
            main()
