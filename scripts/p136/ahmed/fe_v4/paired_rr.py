"""Paired comparison of two evalfe runs on the same group set (rr_new of run A vs rr_new of run B), with the evalfe
Poisson bootstrap over structures (90% CI), 'all' and 'np' rows. Use it for "does family X add beyond family Y":
  python work/analysis/fe_v4/paired_rr.py --a frag2_fragnet_v1 --b frag2_only_ref
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from evalfe import boot, C2FAM, C3FAM, EV


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--a', required=True); ap.add_argument('--b', required=True)
    a = ap.parse_args()
    A = pd.read_parquet(f'{EV}/{a.a}_rr.parquet'); B = pd.read_parquet(f'{EV}/{a.b}_rr.parquet')
    m = A.merge(B[['ug', 'rr_new', 'rr_base']], on='ug', suffixes=('', '_b'))
    assert len(m) == len(A) == len(B), (len(m), len(A), len(B))
    assert np.allclose(m.rr_base.values, m.rr_base_b.values), 'different base OOF (seed / bag / group set)'
    d = m.rr_new.values - m.rr_new_b.values; sid = m.sid.values
    rows = []
    for fold in ('all', 'np'):
        fm = np.ones(len(m), bool) if fold == 'all' else (m.fold.values == fold)
        for reg in ('ALL', 'C2FAM', 'C2FAM_wt', 'C3FAM', 'c1'):
            rm = (np.ones(len(m), bool) if reg == 'ALL' else m.regime.isin(C2FAM).values if reg.startswith('C2FAM')
                  else m.regime.isin(C3FAM).values if reg == 'C3FAM' else (m.regime.values == reg))
            w = m.w_temp.values if reg == 'C2FAM_wt' else None
            est, lo, hi, n = boot(d, sid, fm & rm, w)
            rows.append(dict(fold=fold, regime=reg, n=n, a=float(np.average(m.rr_new.values[fm & rm], weights=None if w is None else w[fm & rm])),
                             b=float(np.average(m.rr_new_b.values[fm & rm], weights=None if w is None else w[fm & rm])), d=est, lo90=lo, hi90=hi))
    pd.set_option('display.width', 200)
    print(f'paired {a.a} - {a.b} ({len(m)} groups)')
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
