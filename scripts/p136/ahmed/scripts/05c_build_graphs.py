"""Precompute graph tokens (atoms, SPD, bonds) for every pool structure -> work/pool_graph_*.npy"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from multiprocessing import Pool as MPool
from casmi import graphs


def work(args):
    lo, smis = args
    out = []
    for s in smis:
        try:
            t = graphs.mol_tokens(s)
        except Exception:
            t = None
        out.append(t)
    return lo, out


if __name__ == '__main__':
    t0 = time.time()
    meta = pd.read_parquet('work/pool_meta.parquet', columns=['smiles'])
    smis = meta.smiles.tolist(); n = len(smis)
    chunks = [(lo, smis[lo:lo + 2000]) for lo in range(0, n, 2000)]
    res = [None] * len(chunks)
    with MPool(20) as p:
        for k, (lo, out) in enumerate(p.imap_unordered(work, chunks)):
            res[lo // 2000] = out
            if k % 40 == 0:
                print(f'  {k}/{len(chunks)} chunks {time.time()-t0:.0f}s', flush=True)
    toks = [t for out in res for t in out]
    na = np.array([0 if t is None else len(t[0]) for t in toks], np.int64)
    off = np.concatenate([[0], np.cumsum(na)]); moff = np.concatenate([[0], np.cumsum(na * na)])
    atoms = np.concatenate([t[0] for t in toks if t is not None]).astype(np.uint8)
    spd = np.concatenate([t[1].ravel() for t in toks if t is not None]).astype(np.uint8)
    bond = np.concatenate([t[2].ravel() for t in toks if t is not None]).astype(np.uint8)
    np.save('work/pool_graph_off.npy', off); np.save('work/pool_graph_moff.npy', moff)
    np.save('work/pool_graph_atoms.npy', atoms); np.save('work/pool_graph_spd.npy', spd); np.save('work/pool_graph_bond.npy', bond)
    print('mols', n, 'missing', int((na == 0).sum()), 'atoms', len(atoms), 'matrix bytes', len(spd), f'{time.time()-t0:.0f}s')
