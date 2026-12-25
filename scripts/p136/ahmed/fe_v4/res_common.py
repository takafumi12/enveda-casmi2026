"""Precompute chemfeat.struct_record for every pool entry (by pid) and every train structure (by sid).
  python work/analysis/fe_v4/res_common.py --procs 6      -> res/common/{pool_rec,train_rec}.npy"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def rec_chunk(smis):
    import chemfeat
    return np.stack([chemfeat.struct_record(s) for s in smis]) if len(smis) else np.zeros((0, len(chemfeat.REC_FIELDS)), np.float32)


def run(smis, procs, name):
    import multiprocessing as mp
    t0 = time.time()
    chunks = [smis[i:i + 2000] for i in range(0, len(smis), 2000)]
    with mp.get_context('spawn').Pool(procs) as pool:
        parts = pool.map(rec_chunk, chunks, chunksize=4)
    out = np.concatenate(parts).astype(np.float32)
    print(f'{name}: {out.shape} {time.time()-t0:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=6); a = ap.parse_args()
    os.makedirs(f'{HERE}/res/common', exist_ok=True)
    tr = pd.read_parquet(f'{ROOT}/work/train_structs.parquet', columns=['sid', 'smiles']).sort_values('sid')
    np.save(f'{HERE}/res/common/train_rec.npy', run(list(tr.smiles.values), a.procs, 'train'))
    pm = pd.read_parquet(f'{ROOT}/work/pool_meta.parquet', columns=['smiles'])
    np.save(f'{HERE}/res/common/pool_rec.npy', run(list(pm.smiles.values), a.procs, 'pool'))
