"""Train the LightGBM reranker on simulated rows; report grouped-CV MRR per regime/fold.

python scripts/08_train_ranker.py --rows work/sim/rows --out work/ranker_a.pkl
"""
import os, sys, glob, time, argparse, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.ranker import RankerBag, cv_report, mrr_at


def load_rows(prefix, target_feats=None):
    """Load shards; columns are aligned by feature name to `target_feats` (or the first shard's)."""
    Xs, ys, gs, metas = [], [], [], []
    goff = 0
    feats = target_feats
    for f in sorted(glob.glob(f'{prefix}_*.npz')):
        if f.endswith('_meta.npz'):
            continue
        z = np.load(f, allow_pickle=True)
        m = pd.read_parquet(f.replace('.npz', '_meta.parquet'))
        X, y, g = z['X'], z['y'], z['g']
        fnames = list(z['features'])
        if feats is None:
            feats = fnames
        if fnames != feats:
            pos = {n: i for i, n in enumerate(fnames)}
            X2 = np.zeros((X.shape[0], len(feats)), np.float32)
            for j, n in enumerate(feats):
                if n in pos:
                    X2[:, j] = X[:, pos[n]]
            X = X2
        Xs.append(X); ys.append(y); gs.append(g + goff)
        m = m.copy(); m['gid'] = m['gid'] + goff
        metas.append(m); goff += int(g.max()) + 1 if len(g) else 0
    X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs); meta = pd.concat(metas, ignore_index=True)
    return X, y.astype(np.float32), g, meta, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', nargs='+', default=['work/sim/rows'])
    ap.add_argument('--out', default='work/ranker_a.pkl')
    ap.add_argument('--objective', default='lambdarank')
    ap.add_argument('--rounds', type=int, default=600)
    ap.add_argument('--leaves', type=int, default=63)
    ap.add_argument('--lr', type=float, default=0.03)
    ap.add_argument('--w1', type=float, default=1.0)   # weight of c1 groups relative to c2
    ap.add_argument('--w3', type=float, default=1.0); ap.add_argument('--wx', type=float, default=1.0)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--no_cv', action='store_true')
    ap.add_argument('--drop', default='')              # comma list of features to drop
    ap.add_argument('--keep_regimes', default='c1,c2,c3,c2x')
    ap.add_argument('--threads', type=int, default=20)
    a = ap.parse_args()
    from casmi.engine import FEATURES as ENG_FEATURES
    parts = [load_rows(r, ENG_FEATURES) for r in a.rows]
    X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    goff = 0; gs = []; metas = []
    for p in parts:
        gs.append(p[2] + goff); m = p[3].copy(); m['gid'] += goff; metas.append(m); goff += int(p[2].max()) + 1
    g = np.concatenate(gs); meta = pd.concat(metas, ignore_index=True); feats = parts[0][4]
    keep = meta.regime.isin(a.keep_regimes.split(',')).values
    keep_rows = np.isin(g, meta.gid.values[keep])
    X, y, g, meta = X[keep_rows], y[keep_rows], g[keep_rows], meta[keep].reset_index(drop=True)
    reach_np = meta[(meta.regime == 'c3') & (meta.fold == 'np')].has_truth.mean() if (meta.regime == 'c3').any() else 0.0
    print(f'  c3 reachability (np): {reach_np:.3f}')
    # only groups with a truth are useful for lambdarank
    has = meta.has_truth.values > 0
    keep_rows = np.isin(g, meta.gid.values[has])
    X, y, g, meta = X[keep_rows], y[keep_rows], g[keep_rows], meta[has].reset_index(drop=True)
    if a.drop:
        dcols = [feats.index(c) for c in a.drop.split(',') if c in feats]
        kcols = [i for i in range(len(feats)) if i not in dcols]
        X = X[:, kcols]; feats = [feats[i] for i in kcols]
    print(f'rows {len(y):,} groups {meta.gid.nunique():,} features {len(feats)}')
    print(meta.groupby(['regime', 'fold']).size())
    # group weights
    wg = np.where(meta.regime.values == 'c1', a.w1, np.where(meta.regime.values == 'c3', a.w3, np.where(meta.regime.values == 'c2x', a.wx, 1.0)))
    w = wg[np.searchsorted(meta.gid.values, g)].astype(np.float32)
    params = dict(objective=a.objective, num_leaves=a.leaves, learning_rate=a.lr, num_threads=a.threads)
    if a.objective != 'lambdarank':
        params['metric'] = 'None'
    t0 = time.time()
    if not a.no_cv:
        res, pred = cv_report(X, y, g, meta, feats, params, a.rounds, w=w, seeds=(0,))
        for k in sorted(res):
            print(f'  {k:16s} {res[k]:.4f}')
        c1 = res.get('c1_np', res.get('c1_all', 0)); c2 = res.get('c2_np', res.get('c2_all', 0))
        print(f'  predLB(np) = 0.162*c1 + 0.271*c2 = {0.162*c1 + 0.271*c2:.4f}   (c1_all {res.get("c1_all",0):.3f} c2_all {res.get("c2_all",0):.3f})')
        # LB-calibrated shares (2026-09-22 diagnostics): f1~0.21, f2*recall~0.16, class-3 ~0.6 (reach*conditional MRR)
        c3 = res.get('c3_np', res.get('c3_all', 0)); reach3 = reach_np
        print(f'  predLB_cal(np) = 0.21*c1 + 0.16*c2 + 0.60*({reach3:.2f}*c3) = {0.21*c1 + 0.16*c2 + 0.60*reach3*c3:.4f}')
        # channel-only baselines for reference
        for name in ['lib_max', 'ap', 'fz', 'fr_int', 'sf_int']:
            if name in feats:
                rr = mrr_at(X[:, feats.index(name)].astype(np.float64), y, g)
                meta['rr'] = rr
                print(f'  single-feature {name:8s}: ' + ' '.join(f'{k}={v:.3f}' for k, v in meta.groupby("regime").rr.mean().items()))
        print(f'  CV time {time.time()-t0:.0f}s')
    rb = RankerBag(feats, params, a.rounds).fit(X, y, g, w, seeds=tuple(range(a.seeds)))
    rb.save(a.out)
    imp = np.mean([b.feature_importance('gain') for b in rb.boosters], axis=0)
    top = np.argsort(-imp)[:25]
    print('top features by gain:', ', '.join(f'{feats[i]}={imp[i]/imp.sum():.3f}' for i in top))
    print('saved', a.out, f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
