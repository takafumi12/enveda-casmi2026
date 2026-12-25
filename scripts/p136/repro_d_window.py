# PROP-136 p136-repro (1): DreaMS の fine-tune (D) の学習の log の最後の窓 (step 16,200〜20,000 の 20 点) と検証の最後の 3 点を
# Ahmed の pilot_d1 と並べる。引数 = lane 名 (logs/d_<name>.log)。線は rules.json の fixed_bands.D_bce_el (bce 0.005・el 0.001)
import re, sys, json, numpy as np
P = '/path/to/enveda/data/processed/p136'
BAND = dict(bce=0.005, el=0.001)


def parse(f):
    L = {}; V = {}; info = []
    for l in open(f):
        m = re.match(r'step (\d+) bce ([\d.]+) ctr ([\d.]+) top1 ([\d.]+) el ([\d.]+)', l)
        if m: L[int(m[1])] = dict(bce=float(m[2]), el=float(m[5]), top1=float(m[4]), ctr=float(m[3]))
        m = re.match(r'\s*VAL step (\d+): np-dev ([\d.]+) np-dev-merged ([\d.]+) nplib ([\d.]+)', l)
        if m: V[int(m[1])] = dict(npdev=float(m[2]), npm=float(m[3]), nplib=float(m[4]))
        if re.match(r'\[(Data|dfp|ssl|DreaMS|load)', l) or 'missing' in l or 'positives' in l: info.append(l.strip()[:300])
    return L, V, info


def win(L, lo=16200, hi=20000):
    ks = [k for k in L if lo <= k <= hi]
    return len(ks), {q: float(np.mean([L[k][q] for k in ks])) for q in ('bce', 'el', 'top1', 'ctr')}


out = {}
for name, f in [('ahmed_D', 'ahmed_logs/dreams_ft/pilot_d1.txt')] + [(n, f'logs/d_{n}.log') for n in sys.argv[1:]]:
    L, V, info = parse(f'{P}/{f}')
    assert L, f
    n, w = win(L)
    v3 = sorted(V)[-3:]
    out[name] = dict(n_win=n, win=w, early={k: L.get(k) for k in (200, 400, 600)}, last_step=max(L),
                     val3={q: float(np.mean([V[k][q] for k in v3])) for q in ('npdev', 'npm', 'nplib')} if V else {},
                     val_last=V.get(max(V)) if V else None, info=info[:12])
ref = out['ahmed_D']['win']
for name in sys.argv[1:]:
    d = {q: out[name]['win'][q] - ref[q] for q in ('bce', 'el')}
    out[name]['diff_vs_ahmed'] = d
    out[name]['in_band'] = {q: abs(d[q]) <= BAND[q] for q in d}
print(json.dumps(out, indent=1, ensure_ascii=False))
