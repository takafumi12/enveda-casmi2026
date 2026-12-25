"""HOLDX の C1 の問いの参照の数の水準 (lib_nspec ≈ log1p(n) の ≤10 / 11-32 / >32 の幅) と J の兄弟・[M+H]+ の交差 (集計値だけ)。"""
import sys, json
import numpy as np, pandas as pd
OUT = sys.argv[1]
S = pd.read_parquet(f'{OUT}/S.parquet'); B = pd.read_parquet(f'{OUT}/b_holdx.parquet'); B['group_id'] = B.mid.astype(int)
agg = {c: 'any' for c in S.columns if c.endswith('_sib') or c.endswith('_key')}
agg.update(dict(q_mh_any='first', any_mh='first', fold='first'))
U = S.groupby('group_id').agg(agg).reset_index().merge(B, on='group_id', how='left', validate='1:1')
c = U[(U.n_noncopy > 0) & ~U.lane_sib & ~U.jc1np_sib]
assert len(c) == 2182, len(c)
def bins(d):
    n = d.n_noncopy
    return {'n': int(len(d)), 'le10': int((n <= 10).sum()), '11_32': int(((n > 10) & (n <= 32)).sum()), 'gt32': int((n > 32).sum())}
o = {'all': bins(c), 'q_mh_any': bins(c[c.q_mh_any]), 'any_mh': bins(c[c.any_mh]), 'no_Jsib': bins(c[~c.J_sib]),
     'q_mh_any_no_Jsib': bins(c[c.q_mh_any & ~c.J_sib])}
print(json.dumps(o, indent=1))
