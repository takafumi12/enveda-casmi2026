"""Per-feature provenance probe for fams/fragnet (diagnostic only; reads pool src, never used by the family).

For every C2FAM sim10_s2 group (optionally np fold only) and every fragnet feature (oriented: larger = better
explanation), the share of train-derived (src 1/3) and COCONUT-only (src 2) pool decoys ranked BELOW the truth (ties
half), all decoys and same-formula decoys only; reference features: base fr_int, fz and frag2 mix_rank / covw1.
A feature that encodes train-likeness separates the truth from COCONUT decoys much better than from train decoys.

  python work/analysis/fe_v4/probe_fragnet_prov.py [--fold np]
"""
import os, sys, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import ctxlib
from evalfe import load_family

ORIENT_NEG = {'fn_rank', 'fn_grp_rank', 'fn_raw_rank', 'fn_pk_rank', 'fn_fc_rank', 'fn_sp_rank', 'mix_rank', 'cov_rank'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', default='all'); a = ap.parse_args()
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    fn, fnn = load_family('fragnet'); f2, f2n = load_family('frag2'); ids, _ = load_family('ids')
    psrc = pd.read_parquet(os.path.join(ctxlib.ROOT, 'work/pool_meta.parquet'), columns=['src', 'formula'])
    src = psrc.src.values; pform = psrc.formula.values
    m = meta[meta.ug.isin(set(fn) & set(f2)) & (meta.has_truth > 0) & meta.regime.isin(['c2', 'c2L0.85', 'c2L0.70', 'c2L0.55'])]
    if a.fold != 'all':
        m = m[m.fold == a.fold]
    feats = [(f'fragnet:{x}', 'fn', i) for i, x in enumerate(fnn)] + [('base:fr_int', 'X', ctxlib.COL['fr_int']),
             ('base:fz', 'X', ctxlib.COL['fz'])] + [(f'frag2:{x}', 'f2', f2n.index(x)) for x in ('mix_rank', 'covw1', 'cov_rank')]
    acc = {f[0]: np.zeros(8) for f in feats}      # below_tr, n_tr, below_co, n_co (all) + same-formula versions
    for u in m.ug.values:
        X, y = base.get(u)
        if y.max() <= 0:
            continue
        pid = ids[u][:, 0].astype(np.int64)
        t = int(np.flatnonzero(y > 0)[0])
        dec = (y == 0) & (pid >= 0)
        s_ = np.where(dec, src[np.maximum(pid, 0)], 0)
        tr = dec & ((s_ == 1) | (s_ == 3)); co = dec & (s_ == 2)
        tf = pform[pid[t]] if pid[t] >= 0 else None
        same = np.array([p >= 0 and pform[p] == tf for p in pid]) if tf is not None else np.zeros(len(pid), bool)
        for name, fam, j in feats:
            x = (fn[u][:, j] if fam == 'fn' else (f2[u][:, j] if fam == 'f2' else X[:, j])).astype(np.float64)
            if name.split(':')[1] in ORIENT_NEG:
                x = -x
            ts = x[t]
            for off, msk in ((0, np.ones(len(x), bool)), (4, same)):
                for k, sel in ((0, tr & msk), (2, co & msk)):
                    acc[name][off + k] += (x[sel] < ts).sum() + 0.5 * (x[sel] == ts).sum(); acc[name][off + k + 1] += sel.sum()
    rows = []
    for name, v in acc.items():
        rows.append(dict(feature=name, win_tr=v[0] / max(v[1], 1), win_co=v[2] / max(v[3], 1),
                         diff_co_minus_tr=v[2] / max(v[3], 1) - v[0] / max(v[1], 1),
                         same_win_tr=v[4] / max(v[5], 1), same_win_co=v[6] / max(v[7], 1),
                         same_diff=v[6] / max(v[7], 1) - v[4] / max(v[5], 1)))
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(f'C2FAM groups ({a.fold}): {len(m)}')
    print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
