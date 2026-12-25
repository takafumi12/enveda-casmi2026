"""PROP-135 §6.5: NB の作りのまとめた C (8 本の確率の平均) の C_a+g − A′+g (+0.0085) が seed 平均 (+0.0051) より大きい理由の分解 (.venv、CPU 1 コア)。
入力: data/processed/p135/fit/guard_per.pkl (guard_ca.py、seed ごとの分子ごとの RR) と data/processed/p135/lb/c0/ev1_agg.parquet (lb_c0.py、まとめた C)
出力: experiments/evidence/p135-s1/agg_gap.json (集計の数だけ、分子ごとの表は書かない)。D_EV1 = 0.2 C1 + 0.3 C2a + 0.3 C2b (正規化しない、p135-s1 と同じ)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p135/agg_gap.py
"""
import pickle, json, sys
import numpy as np, pandas as pd
g = pickle.load(open('data/processed/p135/fit/guard_per.pkl', 'rb'))
S = pd.read_parquet('data/processed/p135/lb/c0/ev1_agg.parquet')
assert list(S.molecule_id) == list(g['mol'])
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
out = {}
for a in ('C_a', 'A_prime', 'D_r3'):
    P = g['PERg'][a]; assert P.shape == (8, 1571) and np.isfinite(P).all()
    m = P.mean(0); ag = S[f'{a}+g'].values
    out[a] = {c: dict(seedavg=float(m[S.layer == c].mean()), agg=float(ag[S.layer == c].mean()),
                      agg_minus_seedavg=float((ag - m)[S.layer == c].mean()), seed_sd_mean=float(P.std(0)[S.layer == c].mean())) for c in W}
dC = S['C_a+g'].values - S['A_prime+g'].values
dS = g['PERg']['C_a'].mean(0) - g['PERg']['A_prime'].mean(0)
res = {}
for c in W:
    mk = (S.layer == c).values
    x = dC[mk] - dS[mk]
    srt = np.sort(x)
    res[c] = dict(n=int(mk.sum()), agg=float(dC[mk].mean()), seedavg=float(dS[mk].mean()), gap=float(x.mean()),
                  n_moved=int((np.abs(x) > 1e-9).sum()), gap_top10_pos_share=float(np.sort(x)[::-1][:10].sum() / x.sum()) if x.sum() else None,
                  gap_pos_sum=float(x[x > 0].sum()), gap_neg_sum=float(x[x < 0].sum()))
# within-seed: per seed the diff, and bootstrap SE of gap across molecules
D = (g['PERg']['C_a'] - g['PERg']['A_prime'])
perseed = {c: [float(D[s][(S.layer == c).values].mean()) for s in range(8)] for c in W}
D3 = lambda d: sum(W[c] * d[c] for c in W)
rng = np.random.default_rng(0)
gapD = []
for b in range(2000):
    v = {}
    for c in W:
        x = (dC - dS)[(S.layer == c).values]; v[c] = x[rng.integers(0, len(x), len(x))].mean()
    gapD.append(D3(v))
R = (dict(arms=out, pair=res, perseed=perseed, perseed_D=[D3({c: perseed[c][s] for c in W}) for s in range(8)],
                      gap_D_EV1=D3({c: res[c]['gap'] for c in W}), gap_D_EV1_boot_ci=[float(np.quantile(gapD, .025)), float(np.quantile(gapD, .975))], boot='分子の bootstrap 2,000 回 (seed 0)、seed の組の揺れは含まない'))
json.dump(R, open('experiments/evidence/p135-s1/agg_gap.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: R[k] for k in ('gap_D_EV1', 'gap_D_EV1_boot_ci', 'perseed_D')}))
