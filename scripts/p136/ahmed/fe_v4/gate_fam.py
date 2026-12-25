"""Gate for a feature family: order invariance (features permute with the candidates), finiteness, determinism.

  python work/analysis/fe_v4/gate_fam.py --fam isomer [--nq 60]
Uses the first ctx files; for each query compares compute(v)[perm] with compute(permute_view(v, perm)) (max abs diff
<= 1e-5 relative) and compute(v) twice (determinism). Exit code 1 on failure."""
import os, sys, argparse, importlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ctxlib


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fam', required=True); ap.add_argument('--nq', type=int, default=60)
    a = ap.parse_args()
    mod = importlib.import_module(f'fams.{a.fam}')
    res = ctxlib.Resources()
    if hasattr(mod, 'prepare'):
        mod.prepare(res)
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    files = ctxlib.ctx_files()[:3]
    rng = np.random.default_rng(0); bad = 0; k = 0; t0 = time.time()
    for v in ctxlib.iter_views(files, res, base, meta):
        d1 = mod.compute(v); d2 = mod.compute(ctxlib.permute_view(v, np.arange(v.n)))
        perm = rng.permutation(v.n)
        dp = mod.compute(ctxlib.permute_view(v, perm))
        for name in d1:
            x = np.asarray(d1[name], np.float64); y = np.asarray(dp[name], np.float64); z = np.asarray(d2[name], np.float64)
            if not np.isfinite(x).all():
                print('NON-FINITE', name, v.ug); bad += 1
            tol = 1e-5 * max(1.0, np.abs(x).max())
            if np.abs(x[perm] - y).max() > tol:
                print('ORDER-DEPENDENT', name, v.ug, float(np.abs(x[perm] - y).max())); bad += 1
            if np.abs(x - z).max() > 0:
                print('NON-DETERMINISTIC', name, v.ug); bad += 1
        k += 1
        if k >= a.nq:
            break
    print(f'gate {a.fam}: {k} queries, {bad} failures, {time.time()-t0:.0f}s')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
