"""Parity gate: the v4 inference path (v4engine.V4 on raw query spectra) reproduces the offline family features
(feats/<fam>/*.npz built from replayed contexts) and the stored base rows, on simulation queries.

  python work/analysis/fe_v4/parity_v4.py --fams model_views,isomer --n 60
fp16 autocast forced like sim10_s2 / replay (Kaggle T4 precision)."""
import os, sys, time, argparse, glob
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.abspath(os.path.join(HERE, '..', 'engine_v6'))
sys.path.insert(0, V6); sys.path.insert(0, HERE)
import simulate as S                          # chdir(repo root); engine_v6/code on sys.path
import numpy as np, pandas as pd, torch
from casmi import fpnet, pipeline
_orig = fpnet.autocast_dtype
fpnet.autocast_dtype = lambda device='cuda': (lambda d: d if d == torch.float32 else torch.float16)(_orig(device))
import ctxlib, v4engine
from evalfe import load_family


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fams', required=True); ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--dreams', default='work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt')
    a = ap.parse_args()
    fams = a.fams.split(',')
    FD = {f: load_family(f) for f in fams}
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    cov = set.intersection(*[set(FD[f][0]) for f in fams])
    m = meta[meta.ug.isin(cov)]
    m = pd.concat([d.sample(min(len(d), max(1, a.n // 7)), random_state=0) for _, d in m.groupby('regime')])
    E = pipeline.build_engine('work', S.MODELS_AB, 'moderate', 'cuda', mmap=True)
    V = v4engine.V4(E, a.dreams, fams)
    ctx = S.Ctx(E)
    from casmi.pipeline import spectra_from_library
    worst = {}; nbad = 0; t0 = time.time()
    for row in m.itertuples():
        q = dict(sid=int(row.sid), regime=row.regime, T=float(row.T), qlib=int(row.qlib),
                 qidx=np.asarray(list(row.qidx), np.int64), ppm=float(row.ppm), target=float(row.target),
                 truth_pid=int(ctx.P.key2pid[ctx.skey[int(row.sid)]]), seed=int(row.seed))
        kw, _, _ = ctx.args(q)
        C, X, F, names, info = V.run(spectra_from_library(ctx.L, q['qidx']), q['target'], **kw)
        X0, _ = base.get(row.ug)
        dx = float(np.abs(X.astype(np.float64) - X0).max()) if X.shape == X0.shape else np.inf
        off = 0; bad = []
        for f in fams:
            d, nm = FD[f]
            F0 = d[int(row.ug)]; k = len(nm)
            F1 = F[:, off:off + k]; off += k
            assert [n.split('__', 1)[1] for n in names[off - k:off]] == nm
            if F1.shape != F0.shape:
                bad.append(f'{f}:shape'); continue
            err = np.abs(F1.astype(np.float64) - F0) / np.maximum(1.0, np.abs(F0))
            e = err.max(0)
            for j in np.flatnonzero(e > 1e-4):
                bad.append(f'{f}:{nm[j]}:{e[j]:.2e}')
            for j, n in enumerate(nm):
                worst[f'{f}:{n}'] = max(worst.get(f'{f}:{n}', 0.0), float(e[j]) if len(e) else 0.0)
        if dx > 1e-6 or bad:
            nbad += 1; print(f'  MISMATCH ug {row.ug} {row.regime} dX {dx:.2e} {bad[:6]}', flush=True)
    print(f'parity: {len(m)} queries, {nbad} with mismatches, {time.time()-t0:.0f}s')
    w = sorted(worst.items(), key=lambda x: -x[1])[:8]
    print('worst relative errors:', w)
    sys.exit(1 if nbad else 0)


if __name__ == '__main__':
    main()
