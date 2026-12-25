"""Provenance probe for a feature family (DIAGNOSTIC ONLY -- reads pool src, never used as a feature).

  python work/analysis/fe_v4/probe_isomer_prov.py --fam isomer [--regimes C2FAM] [--clf]

Per feature, on pool DECOYS of the selected queries (y == 0, pid >= 0):
  src_auc   within-query AUC P(f(train-derived decoy, src 1/3) > f(COCONUT-only decoy, src 2)), ties 0.5, pooled over
            queries (pair-weighted). |src_auc - 0.5| large -> the feature encodes "looks like a train structure".
  util_auc  within-query AUC P(f(truth) > f(decoy)) (all decoys incl. generated) -- usefulness reference.
Base features are listed as the reference scale (e.g. f.z itself has some src skew: the FP model is trained on library
spectra). With --clf: LightGBM classifier src(train vs COCONUT) on decoys, 3-fold grouped by query structure, base
features vs base + family -> the AUC gain is the provenance information the family ADDS beyond the base.
"""
import os, sys, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import ctxlib
from evalfe import load_family, C2FAM, C3FAM


def auc_pairs(f, a, b):
    """Mann-Whitney numerator / pairs for groups a (positive) and b of vector f."""
    x = np.r_[f[a], f[b]]; na, nb = int(a.sum()), int(b.sum())
    if na == 0 or nb == 0:
        return 0.0, 0.0
    r = ctxlib._avg_rank(x)
    return float(r[:na].sum() - na * (na + 1) / 2.0), float(na * nb)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fam', default='isomer'); ap.add_argument('--regimes', default='C2FAM')
    ap.add_argument('--clf', action='store_true'); ap.add_argument('--maxq', type=int, default=4000)
    ap.add_argument('--matched', action='store_true')
    a = ap.parse_args()
    if a.matched:
        return matched(a)
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    FD, names = load_family(a.fam); ids, _ = load_family('ids')
    regs = C2FAM if a.regimes == 'C2FAM' else (C3FAM if a.regimes == 'C3FAM' else tuple(a.regimes.split(',')))
    m = meta[meta.ug.isin(set(FD) & set(ids)) & (meta.has_truth > 0) & meta.regime.isin(regs)].sort_values('ug')
    m = m.iloc[:a.maxq]
    psrc = pd.read_parquet(os.path.join(ctxlib.ROOT, 'work/pool_meta.parquet'), columns=['src']).src.values
    bnames = list(ctxlib.FEATURES)
    allnames = [f'base:{x}' for x in bnames] + [f'{a.fam}:{x}' for x in names]
    K = len(allnames)
    su = np.zeros(K); sp = np.zeros(K); uu = np.zeros(K); up = np.zeros(K)
    rows = []
    for u, sid in zip(m.ug.values, m.sid.values):
        X, y = base.get(u); F = FD[u]; pid = ids[u][:, 0].astype(np.int64)
        Z = np.concatenate([X.astype(np.float64), F.astype(np.float64)], 1)
        dec = (y == 0) & (pid >= 0)
        s = np.where(dec, psrc[np.maximum(pid, 0)], 0)
        tr = dec & ((s == 1) | (s == 3)); co = dec & (s == 2)
        tru = y > 0; alld = y == 0
        for k in range(K):
            n_, p_ = auc_pairs(Z[:, k], tr, co); su[k] += n_; sp[k] += p_
            n_, p_ = auc_pairs(Z[:, k], tru, alld); uu[k] += n_; up[k] += p_
        if a.clf and dec.any():
            rows.append((Z[tr | co], (s[tr | co] != 2).astype(np.int8), np.full(int((tr | co).sum()), sid)))
    R = pd.DataFrame(dict(feat=allnames, src_auc=su / np.maximum(sp, 1), util_auc=uu / np.maximum(up, 1)))
    R['src_dev'] = (R.src_auc - 0.5).abs()
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
    print(f'{len(m)} queries ({a.regimes}); decoy pairs train x coconut {sp[0]:.0f}')
    print('--- base features, top src deviation'); print(R[R.feat.str.startswith('base:')].sort_values('src_dev', ascending=False).head(15).round(4).to_string(index=False))
    print(f'--- {a.fam} features'); print(R[~R.feat.str.startswith('base:')].sort_values('src_dev', ascending=False).round(4).to_string(index=False))
    if a.clf and rows:
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        Z = np.concatenate([r[0] for r in rows]); yy = np.concatenate([r[1] for r in rows]); ss = np.concatenate([r[2] for r in rows])
        us = np.unique(ss); fo = dict(zip(us, np.random.default_rng(0).permutation(len(us)) % 3)); fold = np.array([fo[x] for x in ss])
        out = {}
        for nm, cols in (('base', np.arange(len(bnames))), ('base+fam', np.arange(K))):
            pr = np.zeros(len(yy))
            for k in range(3):
                tr_ = fold != k
                b = lgb.train(dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, verbose=-1,
                                   feature_fraction=0.8, num_threads=4, seed=0), lgb.Dataset(Z[tr_][:, cols], yy[tr_]), 200)
                pr[~tr_] = b.predict(Z[~tr_][:, cols])
            out[nm] = roc_auc_score(yy, pr)
        print(f'src classifier on decoys (n={len(yy)}, train share {yy.mean():.3f}): AUC base {out["base"]:.4f} '
              f'base+{a.fam} {out["base+fam"]:.4f} gain {out["base+fam"] - out["base"]:+.4f}')


def matched(a):
    """Similarity-matched provenance probe: c2L queries, INVISIBLE (chan 1) pool decoys with Tanimoto to the truth in
    [0.55, 0.70) / [0.70, 0.85) / [0.85, 1]: hidden train relatives (src 1/3) vs COCONUT-only (src 2) decoys at the same
    similarity to the truth. Pair-pooled within (query, bin) AUC P(f(train) > f(coconut)). A feature that only reads the
    spectral evidence should be ~0.5 up to the base-feature reference; a train-ness proxy deviates."""
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows(); res = ctxlib.Resources()
    FD, names = load_family(a.fam); ids, _ = load_family('ids')
    m = meta[meta.ug.isin(set(FD) & set(ids)) & (meta.has_truth > 0) & meta.regime.isin(('c2L0.85', 'c2L0.70', 'c2L0.55'))]
    psrc = pd.read_parquet(os.path.join(ctxlib.ROOT, 'work/pool_meta.parquet'), columns=['src']).src.values
    allnames = [f'base:{x}' for x in ctxlib.FEATURES] + [f'{a.fam}:{x}' for x in names]
    K = len(allnames); su = np.zeros(K); sp = np.zeros(K); ci = ctxlib.COL['chan']; nq = 0
    for u in m.ug.values:
        X, y = base.get(u); F = FD[u]; pid = ids[u][:, 0].astype(np.int64)
        t = np.flatnonzero(y > 0)
        if len(t) == 0 or pid[t[0]] < 0:
            continue
        Z = np.concatenate([X.astype(np.float64), F.astype(np.float64)], 1)
        dec = (y == 0) & (pid >= 0) & (X[:, ci] == 1)
        if not dec.any():
            continue
        fp = res.P.fps(np.r_[pid[t[0]], pid[dec]]).astype(np.float32)
        inter = fp[1:] @ fp[0]; tan = inter / np.maximum(fp[1:].sum(1) + fp[0].sum() - inter, 1e-9)
        di = np.flatnonzero(dec); s = psrc[pid[di]]
        for lo, hi in ((0.55, 0.70), (0.70, 0.85), (0.85, 1.01)):
            b = (tan >= lo) & (tan < hi)
            tr = np.zeros(len(y), bool); co = np.zeros(len(y), bool)
            tr[di[b & ((s == 1) | (s == 3))]] = True; co[di[b & (s == 2)]] = True
            if tr.any() and co.any():
                nq += 1
                for k in range(K):
                    n_, p_ = auc_pairs(Z[:, k], tr, co); su[k] += n_; sp[k] += p_
    R = pd.DataFrame(dict(feat=allnames, m_src_auc=su / np.maximum(sp, 1)))
    R['dev'] = (R.m_src_auc - 0.5).abs()
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
    print(f'matched probe: {nq} (query, bin) cells, {sp[0]:.0f} pairs')
    print('--- base (top dev)'); print(R[R.feat.str.startswith('base:')].sort_values('dev', ascending=False).head(20).round(4).to_string(index=False))
    print(f'--- {a.fam}'); print(R[~R.feat.str.startswith('base:')].sort_values('dev', ascending=False).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
