"""Parity gates for the v4-on-v1 path (run in the v1 package, like the Kaggle notebook):
  (1) hooks do not change the v1 engine: X / candidates of a hooked engine == an unhooked engine (same process);
  (2) online family features (V1FE.run with families) == offline features built from the dumped contexts
      (build_feats.py with FE_SIM/FE_CTX/FE_FEATS pointing at the same sim) -> compare with --offline_feats.

  python work/analysis/fe_v4/parity_v1.py --rows work/analysis/v1fe/sim1x_smoke/rows --fams derivation,frag2 \
         --offline_feats work/analysis/v1fe/sim1x_smoke/feats --n 20
"""
import os, sys, time, argparse, glob
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
os.chdir(R)
V1CODE = os.path.join(R, 'work', 'analysis', 'v1fe', 'code')
sys.path.insert(0, V1CODE)
import casmi
sys.path.insert(1, HERE)
import numpy as np, pandas as pd, torch
from casmi import fpnet, fpnet6
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
for mod in (fpnet, fpnet6):
    _o = mod.autocast_dtype
    mod.autocast_dtype = (lambda o: (lambda device='cuda': (lambda d: d if d == torch.float32 else torch.float16)(o(device))))(_o)
import v1engine
from simulate_v1ctx import Ctx, MODELS_FE


def load_offline(feats_dir, fam):
    d = {}; names = None
    for f in sorted(glob.glob(f'{feats_dir}/{fam}/*.npz')):
        z = np.load(f, allow_pickle=True); names = [str(x) for x in z['names']]
        off = np.r_[0, np.cumsum(z['n'])]
        for i, u in enumerate(z['ug']):
            d[int(u)] = z['F'][off[i]:off[i + 1]]
    return d, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True); ap.add_argument('--fams', default='')
    ap.add_argument('--offline_feats', default=''); ap.add_argument('--n', type=int, default=20)
    a = ap.parse_args()
    fams = [f for f in a.fams.split(',') if f]
    meta = pd.concat([pd.read_parquet(f).assign(shard=int(f.split('_')[-2])) for f in glob.glob(f'{a.rows}_*_meta.parquet')
                      if '_p' not in os.path.basename(f)], ignore_index=True)
    meta['ug'] = meta.shard * 10_000_000 + meta.gid
    meta = meta.sample(min(a.n, len(meta)), random_state=0)
    L = Library('work'); P = Pool('work'); tfp = np.load('work/train_fp_sel.npy')
    bank = fpnet.ModelBank(['work/fpnet_a.pt'], device='cuda')
    E0 = Engine(L, P, tfp, EngineCfg(generate=True), bank, verbose=False)          # unhooked reference
    E1 = Engine(L, P, tfp, EngineCfg(generate=True), bank, verbose=False)
    V = v1engine.V1FE(E1, MODELS_FE, fams, device='cuda')
    ctx = Ctx(L, P)
    OFF = {f: load_offline(a.offline_feats, f) for f in fams} if a.offline_feats else {}
    bad_hook = bad_fam = 0; worst = {}
    t0 = time.time()
    for row in meta.itertuples():
        q = dict(sid=int(row.sid), regime=row.regime, qlib=int(row.qlib), qidx=np.asarray(list(row.qidx), np.int64),
                 target=float(row.target), truth_pid=int(P.key2pid[ctx.skey[int(row.sid)]]))
        sp = ctx.spectra(q['qidx']); kw = ctx.args(q)
        C0, X0, _ = E0.run(sp, q['target'], **kw)
        C1, X1, F, names, info = V.run(sp, q['target'], **kw)
        same = len(C0.pid) == len(C1.pid) and list(C0.key) == list(C1.key) and np.array_equal(X0, X1)
        if not same:
            bad_hook += 1; print('  HOOK MISMATCH ug', row.ug, len(C0.pid), len(C1.pid), float(np.abs(X0 - X1).max()) if X0.shape == X1.shape else 'shape')
        off = 0
        for f in fams:
            d, nm = OFF.get(f, (None, None))
            k = sum(1 for n in names if n.startswith(f + '__'))
            Fo = F[:, off:off + k]; off += k
            if d is None or int(row.ug) not in d:
                continue
            F0 = d[int(row.ug)]
            if F0.shape != Fo.shape:
                bad_fam += 1; print('  FAMILY SHAPE', f, row.ug, F0.shape, Fo.shape); continue
            e = (np.abs(Fo.astype(np.float64) - F0) / np.maximum(1.0, np.abs(F0))).max(0)
            for j, n in enumerate(nm):
                worst[f'{f}:{n}'] = max(worst.get(f'{f}:{n}', 0.0), float(e[j]))
            if (e > 1e-4).any():
                bad_fam += 1; print('  FAMILY MISMATCH', f, row.ug, [(nm[j], float(e[j])) for j in np.flatnonzero(e > 1e-4)][:5])
    print(f'parity_v1: {len(meta)} queries | hook mismatches {bad_hook} | family mismatches {bad_fam} | {time.time()-t0:.0f}s')
    if worst:
        print('worst:', sorted(worst.items(), key=lambda x: -x[1])[:6])
    sys.exit(1 if (bad_hook or bad_fam) else 0)


if __name__ == '__main__':
    main()
