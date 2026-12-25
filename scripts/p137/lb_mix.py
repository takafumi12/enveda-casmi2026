"""PROP-137 段 2 の 2-3: LB の帯の材料の 1 枚の表 (§2.5 2-3・§3.6 (2)、5 巡目 S25 (c))。
  np の 241 分子と near_full の 3 分子 = 交差 (段 1、学んでいない側の C、割り 5 通りの平均、data/processed/p137/fit/s1/ev1_s1.parquet の X_on)
  ほかの 1,327 分子 = NP_full+守り (data/processed/p137/fit/s2/ev1_s2.parquet の NP_on、np と near_full は採点の器が拒むので NaN)
  相手 = A′+守り (両方の表で同じ値なのを assert)
→ data/processed/p137/lb/ev1_mix.parquet (git 外)。列 molecule_id, layer, source, from_cross, NP+g, A_prime+g
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p137/lb_mix.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(ROOT, 'data/processed/p137')


def main():
    S1 = pd.read_parquet(os.path.join(PR, 'fit/s1/ev1_s1.parquet'))
    S2 = pd.read_parquet(os.path.join(PR, 'fit/s2/ev1_s2.parquet'))
    assert len(S1) == len(S2) == 1571 and (S1.molecule_id.values == S2.molecule_id.values).all(), '分子の並びが違う'
    assert np.abs(S1.A_on.values - S2.A_on.values).max() < 1e-12, '相手 A′+守り が段 1 と段 2 で違う'
    cross = (~S2.scored).values
    npm = ((S2.layer == 'C1') & (S2.source == 'np_examples')).values
    assert npm.sum() == 241 and S2.near_full.sum() == 3 and (cross == (npm | S2.near_full.values)).all() and cross.sum() == 244
    assert S2.NP_on[cross].isna().all() and S2.NP_on[~cross].notna().all(), 'NP_full の np・near_full の値が表にある (採点の器の外れ)'
    M = S2[['molecule_id', 'layer', 'source']].copy()
    M['from_cross'] = cross
    M['NP+g'] = np.where(cross, S1.X_on.values, S2.NP_on.values)
    M['A_prime+g'] = S2.A_on.values
    assert len(M) == 1571 and int(M.from_cross.sum()) == 244 and np.isfinite(M['NP+g']).all()
    os.makedirs(os.path.join(PR, 'lb'), exist_ok=True)
    out = os.path.join(PR, 'lb/ev1_mix.parquet')
    M.to_parquet(out, index=False)
    d = M['NP+g'] - M['A_prime+g']
    print('ev1_mix', len(M), 'from_cross', int(M.from_cross.sum()), {c: round(float(d[M.layer == c].mean()), 5) for c in ('C1', 'C2a', 'C2b')})


if __name__ == '__main__':
    main()
