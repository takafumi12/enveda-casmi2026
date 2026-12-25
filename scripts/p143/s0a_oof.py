"""PROP-143 段 0a (記述): fz の族の中を分けた腕 (fzx・fzc・fz2) と族を丸ごと O にした腕 (R-fz)・R・O を、
H の OOF (C の学習の側の問い 1,137、交差 10 本 × 8 seed) の問いごとの RR で比べる。守りなし (off) / 守りつき (on)。
器は scripts/p136post/c2a_oof.py の per_query (偵察 11-13 の fam_oof.py と同じ。R − O と R-fz − R が偵察の値と全桁一致を assert)。
± は H の問いの層内 bootstrap 1,000 回の SE だけ (τ・割りの SD は入れない)。
出力: experiments/evidence/p143-s0a/oof.json
usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p143/s0a_oof.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136post')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import c2a_oof as C  # noqa: E402
XR = C.XR; MAIN = XR.MAIN
arms = {'O': (C.ARMS_O, XR.E1W_O), 'R': (C.ARMS_R, XR.E1W_R),
        'R-fz': (os.path.join(MAIN, 'processed/p136/fit_xr/R-fz/arms'), XR.E1W_R)}
for f in ('fzx', 'fzc', 'fz2'):
    arms['R-' + f] = (os.path.join(MAIN, f'processed/p143/fit_xr/R-{f}/arms'), XR.E1W_R)
D = {k: {} for k in arms}
for r in C.SPL:
    for h in (0, 1):
        nm = f'NPX_{r}_h{h}'
        for k, (ad, pt) in arms.items():
            D[k][r, h], _ = C.per_query(ad, nm, pt)
        C.log(nm)
W = C.W
PAIRS = [('R-fz', 'R'), ('R-fzx', 'R'), ('R-fzc', 'R'), ('R-fz2', 'R'), ('R-fz2', 'R-fz'), ('R-fzc', 'R-fz'), ('R-fzx', 'R-fz'),
         ('R-fz', 'O'), ('R', 'O')]
out = dict(prop='PROP-143', id='p143-s0a', panel='H の OOF (C の学習の側 1,137 問い、10 本 × 8 seed)', W=W,
           note='値は (平均の paired 差, 層内 bootstrap の SE)。a-b = 腕 a − 腕 b。fzx = 掛け合わせ 5 列だけ O、fzc = 残り 17 列だけ O、fz2 = R と O の 22 列を両方 (177 列)')
base = D['R'][C.SPL[0], 0]
lay = base.layer.values
out['n_by_layer'] = {ly: int((lay == ly).sum()) for ly in C.LAY}
for a, b in PAIRS:
    for var in ('off', 'on'):
        rng = np.random.default_rng(1)
        ds = []
        for r in C.SPL:
            for h in (0, 1):
                x, y = D[a][r, h], D[b][r, h]
                assert (x.qid.values == base.qid.values).all() and (y.qid.values == base.qid.values).all()
                ds.append(x['rr_' + var].values - y['rr_' + var].values)
        d = np.mean(ds, 0)
        res = {}
        for ly in C.LAY:
            v = d[lay == ly]; bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
            res[ly] = (round(float(v.mean()), 4), round(float(np.std(bs)), 4))
        Dh = sum(W[c] * res[c][0] for c in C.LAY); se = np.sqrt(sum((W[c] * res[c][1]) ** 2 for c in C.LAY))
        res['D_H'] = (round(float(Dh), 4), round(float(se), 4))
        out[f'{a}-{b}|{var}'] = res
        print(a, '-', b, var, res, flush=True)
# identity: 偵察 (next-candidates-2026-11-13 §2.2・§8) と p136-post-c2a の値
for k, v in {('R-fz-R|off', 'D_H'): 0.0146, ('R-fz-R|on', 'D_H'): 0.0095, ('R-O|off', 'D_H'): -0.0131, ('R-O|off', 'C2a'): -0.0266,
             ('R-O|on', 'C2a'): -0.0197}.items():
    assert abs(out[k[0]][k[1]][0] - v) < 1e-4, ('identity が崩れた', k, out[k[0]][k[1]], v)
out['identity'] = 'R−O・R-fz−R が偵察の fam_oof と p136-post-c2a の値に一致'
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p143-s0a'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p143-s0a/oof.json'), 'w'), indent=1, ensure_ascii=False)
C.log('書いた oof.json')
