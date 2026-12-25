"""PROP-099 U4 の seed の床 (規則 p099-impl-rule): E180 奇の iso-MRR の差 (w 0.3 − 0) を head の版ごとに。
床 = |Δ_s1 − Δ_s2| (seed を固定した 2 本)、同梱する gate 0 の head ('') の Δ が 2 × 床 を割れば LB に出さない。
identity: '' の iso 順位が p099-s1 の枠 (data/processed/p099/frame/<panel>.json) と全分子一致。出力 experiments/evidence/p099-impl/seed_floor.json"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
F = os.path.join(MAIN, 'processed/p099/frame')
I, R0 = {}, {}
for p in ('e180_400', 'e180_rest1172'):
    I.update(json.load(open(os.path.join(F, f'iso_{p}.json')))['mol'])
    R0.update(json.load(open(os.path.join(F, f'{p}.json')))['mol'])
mids = sorted(m for m in I if I[m].get('iso'))
bad = [m for m in mids if '' in I[m]['iso'] and any(abs(I[m]['iso'][''][w] - R0[m]['iso'][w]) > 1e-6 for w in ('0.0', '0.3'))]
out = dict(n=len(mids), identity_gate0_vs_s1=dict(mismatch=len(bad), examples=bad[:5]), delta={})
for t in ('', '_s1', '_s2', '_c1'):
    ms = [m for m in mids if t in I[m]['iso']]
    d = np.array([1 / I[m]['iso'][t]['0.3'] - 1 / I[m]['iso'][t]['0.0'] for m in ms])
    out['delta'][t or 'gate0'] = dict(n=len(ms), iso_delta=round(float(d.mean()), 5), up=int((d > 0).sum()), down=int((d < 0).sum()))
floor = abs(out['delta']['_s1']['iso_delta'] - out['delta']['_s2']['iso_delta'])
g0 = out['delta']['gate0']['iso_delta']
out.update(floor=round(floor, 5), gate0_delta=g0, pass_seed=bool(g0 >= 2 * floor and not bad),
           rule='同梱する gate 0 の head の Δ が 2 × |Δ_s1 − Δ_s2| を割れば LB に出さない (p099-impl-rule)')
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p099-impl'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p099-impl/seed_floor.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
