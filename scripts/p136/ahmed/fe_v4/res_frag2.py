"""frag2 precompute (full pool, by pid; intrinsic chemistry of the pool SMILES only -- the same functions run on the fly for
generated candidates, so train / COCONUT / generated entries are treated identically):

  --step caps  fragcaps.caps_of_smiles        -> res/frag2/pool_cap.npy  uint8 (n_pool, n_caps) + caps.txt
  --step f1    frag.fragments_for_smiles(s, max_depth=1)  (1-bond-break fragments, rounded 1e-3 like the engine's
               depth-2 table)                 -> res/frag2/pool_f1_off.npy int64 (n_pool+1,), pool_f1_mass.npy float32

  python work/analysis/fe_v4/res_frag2.py --step f1 --procs 4
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'res', 'frag2')


def cap_chunk(smis):
    import fragcaps
    return np.stack([fragcaps.caps_of_smiles(s) for s in smis]) if len(smis) else np.zeros((0, len(fragcaps.CAPS)), np.uint8)


def f1_of_smiles(s):
    """Depth-1 fragment masses of one structure (shared with fams/frag2 for generated candidates)."""
    sys.path.insert(0, os.path.join(ROOT, 'work', 'analysis', 'engine_v6', 'code'))
    from casmi import frag as fragmod
    return fragmod.fragments_for_smiles(s, max_depth=1).astype(np.float32)


def f1_chunk(smis):
    fr = [f1_of_smiles(s) for s in smis]
    return np.array([len(f) for f in fr], np.int64), (np.concatenate(fr) if fr else np.zeros(0, np.float32))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--step', default='caps')
    a = ap.parse_args()
    import multiprocessing as mp
    os.makedirs(OUT, exist_ok=True)
    pm = pd.read_parquet(f'{ROOT}/work/pool_meta.parquet', columns=['smiles'])
    smis = list(pm.smiles.values)
    t0 = time.time()
    chunks = [smis[i:i + 4000] for i in range(0, len(smis), 4000)]
    if a.step == 'caps':
        import fragcaps
        with mp.get_context('spawn').Pool(min(a.procs, 4)) as pool:
            parts = pool.map(cap_chunk, chunks, chunksize=2)
        out = np.concatenate(parts).astype(np.uint8)
        assert out.shape == (len(smis), len(fragcaps.CAPS))
        np.save(f'{OUT}/pool_cap.npy', out)
        with open(f'{OUT}/caps.txt', 'w') as fh:
            fh.write('\n'.join(fragcaps.CAPS))
        print(f'pool caps {out.shape} {time.time()-t0:.0f}s; share>0:',
              {c: round(float((out[:, j] > 0).mean()), 4) for j, c in enumerate(fragcaps.CAPS)}, flush=True)
    elif a.step == 'f1':
        lens, masses = [], []
        with mp.get_context('spawn').Pool(min(a.procs, 4)) as pool:
            for i, (ln, ms) in enumerate(pool.imap(f1_chunk, chunks, chunksize=1)):
                lens.append(ln); masses.append(ms)
                if i % 25 == 0:
                    print(f'  f1: {i+1}/{len(chunks)} chunks {time.time()-t0:.0f}s', flush=True)
        ln = np.concatenate(lens); off = np.zeros(len(ln) + 1, np.int64); off[1:] = np.cumsum(ln)
        ms = np.concatenate(masses).astype(np.float32)
        assert len(ln) == len(smis) and off[-1] == len(ms)
        np.save(f'{OUT}/pool_f1_mass.npy', ms); np.save(f'{OUT}/pool_f1_off.npy', off)
        print(f'pool depth-1 fragments: {len(ms):,} masses, mean {ln.mean():.1f}/structure, empty {(ln == 0).mean():.4f}, '
              f'{time.time()-t0:.0f}s', flush=True)
