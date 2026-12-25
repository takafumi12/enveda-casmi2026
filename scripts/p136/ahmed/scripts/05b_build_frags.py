"""Precompute MetFrag-lite fragment masses for every pool structure -> work/pool_frag_{off,mass}.npy"""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from multiprocessing import Pool as MPool
from casmi import frag


def work(args):
    lo, smis = args
    out = []
    for s in smis:
        try:
            f = frag.fragments_for_smiles(s, max_depth=2, max_out=100000)
        except Exception:
            f = np.zeros(0)
        out.append(f.astype(np.float32))
    return lo, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--pooldir', default='work'); a = ap.parse_args()
    t0 = time.time()
    meta = pd.read_parquet(f'{a.pooldir}/pool_meta.parquet', columns=['smiles'])
    smis = meta.smiles.tolist()
    n = len(smis)
    chunks = [(lo, smis[lo:lo + 2000]) for lo in range(0, n, 2000)]
    res = [None] * len(chunks)
    with MPool(20) as p:
        for k, (lo, out) in enumerate(p.imap_unordered(work, chunks)):
            res[lo // 2000] = out
            if k % 20 == 0:
                print(f'  {k}/{len(chunks)} chunks {time.time()-t0:.0f}s', flush=True)
    frags = [f for out in res for f in out]
    lens = np.array([len(f) for f in frags], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    mass = np.concatenate(frags).astype(np.float32)
    np.save(f'{a.pooldir}/pool_frag_off.npy', off); np.save(f'{a.pooldir}/pool_frag_mass.npy', mass)
    print('structures', n, 'total frags', len(mass), 'median per struct', np.median(lens), 'max', lens.max(),
          f'size {mass.nbytes/1e6:.0f} MB', f'{time.time()-t0:.0f}s')
