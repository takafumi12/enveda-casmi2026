# PROP-136 p136-repro (1): 予測器の学習の log の最後の窓 (step 36,200〜39,800 の 19 点) と検証の最後の 5 点を Ahmed の log と並べる。引数 = lane 名 (logs/fp_<name>.log)
import re, sys, json, numpy as np
P = '/path/to/enveda/data/processed/p136'
def parse(f):
    L = {}; V = {}; data = None
    for l in open(f):
        m = re.match(r'step (\d+) bce ([\d.]+) ctr ([\d.]+) top1 ([\d.]+) el ([\d.]+)', l)
        if m: L[int(m[1])] = dict(bce=float(m[2]), el=float(m[5]), top1=float(m[4]))
        m = re.match(r'\s*VAL step (\d+): np ([\d.]+) np-merged ([\d.]+) nplib ([\d.]+) syn ([\d.]+)', l)
        if m: V[int(m[1])] = dict(np=float(m[2]), npm=float(m[3]), nplib=float(m[4]), syn=float(m[5]))
        if l.startswith('[Data]'): data = l.strip()
    return L, V, data
def win(L, lo=36200, hi=39800):
    ks = [k for k in L if lo <= k <= hi]
    return len(ks), {q: float(np.mean([L[k][q] for k in ks])) for q in ('bce', 'el', 'top1')}
out = {}
for name, f in [('ahmed_A', 'ahmed_logs/logs/log_train_a.txt'), ('ahmed_B', 'ahmed_logs/logs/log_train_b.txt'),
                ('ahmed_full1', 'ahmed_logs/logs/log_train_full1.txt')] + \
               [(n, f'logs/fp_{n}.log') for n in sys.argv[1:]]:
    L, V, data = parse(f'{P}/{f}')
    n, w = win(L)
    v5 = [k for k in V if 32000 <= k <= 40000]
    vm = {q: float(np.mean([V[k][q] for k in v5])) for q in ('np', 'npm', 'nplib', 'syn')} if v5 else {}
    out[name] = dict(data=data, n_win=n, win=w, step200=L.get(200), step600=L.get(600), last_step=max(L), val5_n=len(v5), val5=vm,
                     val_last=V.get(max(V)) if V else None)
print(json.dumps(out, indent=1))
