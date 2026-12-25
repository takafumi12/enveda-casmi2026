"""Diagnostics only (reads pool src OFFLINE; never part of a feature): per-feature provenance probe for a family.

  python work/analysis/fe_v4/probe_ionize_prov.py --fam ionize

For every family feature, over c2-family queries (truth in pool, its spectra hidden):
  auc_tr_co  within-query AUC of the feature separating train-derived DECOYS (src 1/3) from COCONUT-only DECOYS (src 2)
             (0.5 = the feature does not know provenance; averaged over queries having both kinds);
  auc_truth  within-query AUC truth vs all decoys (how much ranking signal the feature has);
  auc_t_tr / auc_t_co  truth vs train-derived decoys / truth vs COCONUT decoys.
A feature with auc_tr_co far from 0.5 AND auc_t_co >> auc_t_tr is a provenance suspect.
"""
import os, sys, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import ctxlib
from evalfe import load_family


def auc(a, b):
    """P(a > b) + 0.5 P(a == b) for samples a, b."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    allv = np.concatenate([a, b])
    r = pd.Series(allv).rank(method='average').values
    ra = r[:len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fam', required=True); ap.add_argument('--max_q', type=int, default=4000)
    a = ap.parse_args()
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    F, names = load_family(a.fam); ids, _ = load_family('ids')
    psrc = pd.read_parquet(os.path.join(ctxlib.ROOT, 'work/pool_meta.parquet'), columns=['src']).src.values
    m = meta[meta.ug.isin(set(F) & set(ids)) & (meta.has_truth > 0) & meta.regime.str.startswith('c2')]
    m = m.sort_values('ug').head(a.max_q)
    acc = {k: {n: [] for n in names} for k in ('tr_co', 'truth', 't_tr', 't_co')}
    for u in m.ug.values:
        _, y = base.get(u)
        X = F[u]; pid = ids[u][:, 0].astype(np.int64)
        dec = (y == 0) & (pid >= 0)
        s = np.where(pid >= 0, psrc[np.maximum(pid, 0)], 0)
        tr = dec & ((s == 1) | (s == 3)); co = dec & (s == 2); t = y > 0
        for j, n in enumerate(names):
            x = X[:, j]
            if tr.any() and co.any():
                acc['tr_co'][n].append(auc(x[tr], x[co]))
            acc['truth'][n].append(auc(x[t], x[y == 0]))
            if tr.any():
                acc['t_tr'][n].append(auc(x[t], x[tr]))
            if co.any():
                acc['t_co'][n].append(auc(x[t], x[co]))
    R = pd.DataFrame({f'auc_{k}': {n: np.nanmean(v[n]) if len(v[n]) else np.nan for n in names} for k, v in acc.items()})
    R['n_q'] = len(m)
    pd.set_option('display.width', 200)
    print(R.round(4).to_string())
    R.to_csv(os.path.join(HERE, 'eval', f'probe_{a.fam}.csv'))


if __name__ == '__main__':
    main()
