"""Compute feature families over the replayed contexts.

  python work/analysis/fe_v4/build_feats.py --fams model_views,isomer --procs 3 [--limit_files 4] [--force]

A family is work/analysis/fe_v4/fams/<name>.py exposing  compute(v: ctxlib.QueryView) -> Dict[str, np.ndarray]
(and optionally  prepare(res)  for per-process setup). Output per (family, ctx file):
  work/analysis/fe_v4/feats/<name>/<ctx basename>.npz   ug (q,), n (q,), F (rows, k) float32, names (k,)
Rows follow each query's candidate order == the stored base rows.
"""
import os, sys, time, glob, argparse, importlib, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

OUT = os.environ.get('FE_FEATS') or os.path.join(HERE, 'feats')


def load_fam(name):
    return importlib.import_module(f'fams.{name}')


def work(args):
    files, fams, force, wid = args
    import ctxlib
    res = ctxlib.Resources()
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    mods = {f: load_fam(f) for f in fams}
    for f, m in mods.items():
        if hasattr(m, 'prepare'):
            m.prepare(res)
    t0 = time.time(); nq = 0
    for fn in files:
        bn = os.path.basename(fn).replace('.pkl', '')
        todo = [f for f in fams if force or not os.path.exists(f'{OUT}/{f}/{bn}.npz')]
        if not todo:
            continue
        acc = {f: dict(ug=[], n=[], F=[], names=None) for f in todo}
        for v in ctxlib.iter_views([fn], res, base, meta):
            for f in todo:
                d = mods[f].compute(v)
                names = sorted(d)
                if acc[f]['names'] is None:
                    acc[f]['names'] = names
                assert names == acc[f]['names'], (f, names)
                F = np.stack([np.asarray(d[k], np.float32).reshape(-1) for k in names], 1) if names else np.zeros((v.n, 0), np.float32)
                assert F.shape[0] == v.n, (f, F.shape, v.n)
                if not np.isfinite(F).all():
                    bad = [names[j] for j in np.flatnonzero(~np.isfinite(F).all(0))]
                    raise ValueError(f'{f}: non-finite values in {bad} (ug {v.ug})')
                acc[f]['ug'].append(v.ug); acc[f]['n'].append(v.n); acc[f]['F'].append(F)
            nq += 1
        for f in todo:
            a = acc[f]
            os.makedirs(f'{OUT}/{f}', exist_ok=True)
            np.savez(f'{OUT}/{f}/{bn}.npz', ug=np.array(a['ug'], np.int64), n=np.array(a['n'], np.int64),
                     F=np.concatenate(a['F']) if a['F'] else np.zeros((0, 0), np.float32), names=np.array(a['names'] or []))
        print(f'  [p{wid}] {bn} {nq} queries {time.time()-t0:.0f}s ({(time.time()-t0)/max(nq,1)*1000:.0f} ms/q)', flush=True)
    return nq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--procs', type=int, default=3)
    ap.add_argument('--ctx', default=os.environ.get('FE_CTX') or os.path.join(HERE, 'ctx')); ap.add_argument('--limit_files', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    fams = a.fams.split(',')
    import time as _tt
    files = sorted(f for f in glob.glob(f'{a.ctx}/ctx_*.pkl') if _tt.time() - os.path.getmtime(f) > 60)   # skip files being written
    if a.limit_files:
        files = files[:a.limit_files]
    a.procs = min(a.procs, 3)
    print(f'{len(files)} ctx files, families {fams}, procs {a.procs}', flush=True)
    import ctxlib, time as _t
    # at most 2 concurrent build runs machine-wide (RAM): take one of two slot locks
    slot = None
    while slot is None:
        for k in range(2):
            p = os.path.join(OUT, f'.slot{k}')
            os.makedirs(OUT, exist_ok=True)
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
                slot = p; break
            except FileExistsError:
                if _t.time() - os.path.getmtime(p) > 3 * 3600:
                    os.remove(p)
        if slot is None:
            print('  [slot] waiting for a build slot', flush=True); _t.sleep(20)
    try:
        if a.procs <= 1:
            work((files, fams, a.force, 0)); return
        import multiprocessing as mp
        chunks = [files[i::a.procs] for i in range(a.procs)]
        with mp.get_context('spawn').Pool(a.procs) as pool:
            tot = sum(pool.map(work, [(c, fams, a.force, i) for i, c in enumerate(chunks)]))
        print('done', tot)
    finally:
        os.remove(slot)


if __name__ == '__main__':
    main()
