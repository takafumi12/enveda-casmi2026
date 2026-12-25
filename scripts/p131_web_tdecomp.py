"""PROP-131 R4 の記述: T (v2) の Web 版 − smoke 版を項に分ける → experiments/evidence/p131-web-check/t_decomp.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p131_web_tdecomp.py"""
import json, sys
from pathlib import Path
WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
import p131_webcheck as W
r = json.load(open(WT / 'experiments/evidence/p131-web-check/webcheck_g.json'))
ts = json.load(open(WT / 'experiments/evidence/p131-smoke/t_smoke.json'))
w = W.W8.wroot('g')
h, h121 = W.jl(w / 'p125_health.json'), W.jl(w / 'p121_health.json')
W.W125.SM, W.W125.LOC = W.SM, W.LOC
b, _ = W.W125.w4w5(h, h121, 'g')
out = {}
for L in W.T_LANES:
    sm = ts['lanes'][L]['terms_v2']
    te = json.load(open(WT / 'experiments/evidence/p125-c0/time/t_est.json'))['lanes'][L]
    A = te['T_A'] * (400 / te['n_mol']) * b['k_tp'] / 3600
    ns = b['lanes'][L]['new_s']
    web = dict(v5=sm['v5'], A=A, add_cpu=ns['cpu'] / 3600, ICE_add=ns['ICE_add'] / 3600, GL_add=ns['GL_add'] / 3600,
               e1=r['W4v2']['lanes'][L]['e1_v2_h'], c128=r['W4']['lanes'][L]['c128_h'])
    out[L] = dict(web={k: round(v, 3) for k, v in web.items()}, smoke=sm, diff={k: round(web[k] - sm[k], 3) for k in sm},
                  T_web=round(sum(web.values()), 3), T_smoke=ts['lanes'][L]['T_v2'])
out['factors'] = dict(web_p131g=dict(k_tp=b['k_tp'], k_cpu=b['k_cpu_used'], t4={k: round(v, 3) for k, v in b['t4_web'].items()}),
                      note='smoke の T は PROP-128 W4 (p128d の Web) の係数。差の大半は ICE_add・GL_add の t4 比 (手元 visible_g の分母が p128 の visible_d より 16〜22% 速い) と k_tp')
json.dump(out, open(WT / 'experiments/evidence/p131-web-check/t_decomp.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=0))
