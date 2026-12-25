"""PROP-135 段 ③ (考察、記述): 守り 3 つ (MM2-A・MB32・E180) の腕の差の分子 bootstrap CI。
guard_per.pkl (guard_ca.py の出力) の PG3 = {腕: (守りなし, 守りつき)} の (8 seed, 分子) の RR を seed 平均し、
C_a − A′・D_r3 − A′ (守りの前後) の paired 差と 95% CI (分子の bootstrap 2,000 回、seed 0) を出す。判定には使わない (正典: 守りは記録だけ)。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p135/guards3_ci.py <out.json>
"""
import json, pickle, sys
import numpy as np

d = pickle.load(open('data/processed/p135/fit/guard_per.pkl', 'rb'))
gl = np.array(d['gl'])
panel = np.where(np.char.startswith(gl, 'mm2a'), 'MM2-A', np.where(gl == 'mb32', 'MB32', 'E180'))
assert (panel == 'MM2-A').sum() == 1180 and (panel == 'MB32').sum() == 32 and (panel == 'E180').sum() == 1572
rng = np.random.default_rng(0)
res = dict(prop='PROP-135', stage='段 ③ 考察の記述 (守り 3 つの分子 bootstrap CI)', B=2000, pairs={})
for a in ('C_a', 'D_r3'):
    for gi, gname in ((1, '+g'), (0, '')):
        x = d['PG3'][a][gi].mean(0); y = d['PG3']['A_prime'][gi].mean(0)
        assert np.isfinite(x).all() and np.isfinite(y).all() and x.std() > 0
        out = {}
        for p in ('MM2-A', 'MB32', 'E180'):
            dd = (x - y)[panel == p]; n = len(dd)
            bs = dd[rng.integers(0, n, (2000, n))].mean(1)
            out[p] = dict(n=int(n), pt=float(dd.mean()), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                          moved=int((np.abs(dd) > 1e-12).sum()), mol_equiv=float(dd.sum()))
        res['pairs'][f'{a}{gname}-A_prime{gname}'] = out
json.dump(res, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
for k, v in res['pairs'].items():
    print(k, {p: (round(o['pt'], 4), [round(c, 4) for c in o['ci']], o['moved']) for p, o in v.items()})
