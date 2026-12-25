"""K4: pc_lists_v5.json (NB) の pc の SMILES の知名度を PubChem の窓 (target ±10 ppm) の索引から引き直し、p119/pc_deep の v5 の pc_pop と比べる"""
import json, os, sys
import numpy as np
PR = '/path/to/enveda/data/processed'
IN = os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle/input')
PCD = os.path.join(IN, 'casmi26-p103-pctier')
POPD = os.path.join(IN, 'casmi26-p103-assets/casmi26-pubchem-popularity-prior')
mass = np.load(os.path.join(PCD, 'pc_mass.npy'), mmap_mode='r'); off = np.load(os.path.join(PCD, 'pc_off.npy'), mmap_mode='r')
buf = np.load(os.path.join(PCD, 'pc_smiles.npy'), mmap_mode='r')
ls = np.load(os.path.join(POPD, 'pc_lsid.npy'), mmap_mode='r'); lp = np.load(os.path.join(POPD, 'pc_lpmid.npy'), mmap_mode='r')
PPM = 10.0


def window(t):
    tol = t * PPM * 1e-6
    a = int(np.searchsorted(mass, t - tol, 'left')); b = int(np.searchsorted(mass, t + tol, 'right'))
    if b <= a:
        return a, []
    o = np.asarray(off[a:b + 1]).astype(np.int64); raw = bytes(buf[o[0]:o[-1]]); base = o[0]
    return a, [raw[o[i] - base:o[i + 1] - base].decode('ascii') for i in range(b - a)]


rep = {}
for L in sys.argv[1].split(','):
    P5 = json.load(open(os.path.join(PR, 'p121/smoke', L, 'kroot/kaggle/working/pc_lists_v5.json')))
    D = json.load(open(os.path.join(PR, 'p119/pc_deep', f'{L}.json')))['mol']
    n = ok = miss = multi = 0; dmax = 0.0; dz = 0.0
    for m, p in P5.items():
        v = (D.get(m) or {}).get('v5') or {}
        if not p.get('pc'):
            continue
        a0, W = window(float(p['target']))
        pos = {}
        for i, s in enumerate(W):
            pos.setdefault(s, []).append(i)
        pop = (np.asarray(ls[a0:a0 + len(W)], np.float32) + np.asarray(lp[a0:a0 + len(W)], np.float32))
        for j, (s, S) in enumerate(zip(p['pc'], p['pc_fz'])):
            n += 1
            ii = pos.get(s)
            if not ii:
                miss += 1; continue
            multi += int(len(ii) > 1)
            pv = float(max(pop[i] for i in ii))
            ref = (v.get('pc_pop') or [None] * 25)[j]
            if ref is not None:
                d = abs(pv - float(ref)); dmax = max(dmax, d); ok += int(d < 1e-6)
                # pc_z = S − 0.25·pop (p120_feat.pc_long と同じ式)
                dz = max(dz, abs((float(S) - 0.25 * pv) - (float(v['pc_fz'][j]) - 0.25 * float(ref))))
    rep[L] = dict(n=n, pop_eq=ok, not_in_window=miss, dup_smiles_in_window=multi, pop_maxabs=dmax, pc_z_maxabs=dz)
    print(L, rep[L], flush=True)
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k125_pcpop.json'), 'w'), indent=1)
