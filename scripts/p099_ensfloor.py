"""PROP-099 案 B の止め線 (規則 p099-ens-rule): E180 奇の iso-MRR の差 (w 0.3 − 0) を、平均の head (cos の平均) 1〜5 と 6〜10 で。
床 = |Δ(e15) − Δ(e610)|、Δ(e15) < 2 × 床 なら出さずに閉じる。identity: gate 0 の head ('gate0' 群) の iso 順位が p099-s1 の枠と一致。
出力 experiments/evidence/p099-ens/floor.json"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
F = os.path.join(MAIN, 'processed/p099/frame')
I, R0 = {}, {}
for p in ('e180_400', 'e180_rest1172'):
    D = json.load(open(os.path.join(F, f'iso_{p}_ens.json')))
    I.update(D['mol']); groups = D['groups']
    R0.update(json.load(open(os.path.join(F, f'{p}.json')))['mol'])
mids = sorted(m for m in I if I[m].get('iso'))
bad = [m for m in mids if 'gate0' in I[m]['iso'] and any(abs(I[m]['iso']['gate0'][w] - R0[m]['iso'][w]) > 1e-6 for w in ('0.0', '0.3'))]
out = dict(n=len(mids), groups=groups, identity_gate0_vs_s1=dict(mismatch=len(bad), examples=bad[:5]), delta={})
for g in groups:
    ms = [m for m in mids if g in I[m]['iso']]
    d = np.array([1 / I[m]['iso'][g]['0.3'] - 1 / I[m]['iso'][g]['0.0'] for m in ms])
    out['delta'][g] = dict(n=len(ms), iso_delta=round(float(d.mean()), 5), up=int((d > 0).sum()), down=int((d < 0).sum()))
e15, e610 = out['delta']['e15']['iso_delta'], out['delta']['e610']['iso_delta']
floor = abs(e15 - e610)
out.update(floor=round(floor, 5), two_floor=round(2 * floor, 5), e15=e15, pass_ens=bool(e15 >= 2 * floor and not bad and out['delta']['e15']['n'] == len(mids)),
           rule='Δ(平均 1〜5) < 2 × |Δ(平均 1〜5) − Δ(平均 6〜10)| なら出さずに閉じる (p099-ens-rule、平均 = cos の平均)')
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p099-ens'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p099-ens/floor.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
