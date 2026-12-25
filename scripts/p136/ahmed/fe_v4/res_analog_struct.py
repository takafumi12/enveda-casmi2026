"""Precompute fams.analog_struct.graph_record + formula vectors for every pool entry (by pid) and train structure (by sid).
  python work/analysis/fe_v4/res_analog_struct.py --procs 4 [--step rec|str|all]
-> res/analog_struct/{pool,train}_{hash,num,fvec}.npy  (step rec; same functions the family calls for generated candidates)
-> res/analog_struct/{pool,train}_{el,core}smi_{buf,off}.npy  (step str: analog_struct.graph_strings = canonical element-
   graph SMILES and core SMILES, packed as uint8 buffer + int64 offsets; generated candidates call graph_strings)
Inputs: pool_meta.parquet smiles/formula (row = pid), train_structs.parquet smiles/formula (row = sid). No src / train_sid
columns are read."""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'res', 'analog_struct')


def chunk(args):
    smis, fms = args
    import ctxlib  # noqa: F401  (engine_v6 code on sys.path)
    from fams import analog_struct as A
    H = np.zeros((len(smis), A.HASH_W), np.int64); N = np.zeros((len(smis), len(A.NUM_FIELDS)), np.int16)
    F = np.zeros((len(smis), len(A._EL)), np.int16)
    for i, (s, f) in enumerate(zip(smis, fms)):
        h, n, _ = A.graph_record(s)
        H[i] = h; N[i] = n; F[i] = A.formula_vec(f)
    return H, N, F


def chunk_str(smis):
    import ctxlib  # noqa: F401
    from fams import analog_struct as A
    return [A.graph_strings(s) for s in smis]


def run_str(smis, procs, name):
    import multiprocessing as mp
    from fams import analog_struct as A
    t0 = time.time()
    cs = 2000
    jobs = [smis[i:i + cs] for i in range(0, len(smis), cs)]
    with mp.get_context('spawn').Pool(procs) as pool:
        parts = pool.map(chunk_str, jobs, chunksize=2)
    el = [a for p in parts for a, _ in p]; co = [b for p in parts for _, b in p]
    for f, lst in (('el', el), ('core', co)):
        buf, off = A.pack_strings(lst)
        np.save(f'{OUT}/{name}_{f}smi_buf.npy', buf); np.save(f'{OUT}/{name}_{f}smi_off.npy', off)
    print(f'{name} strings: {len(el)} {time.time()-t0:.0f}s  empty graph {np.mean([x == "" for x in el]):.4f}  '
          f'empty core {np.mean([x == "" for x in co]):.3f}', flush=True)


def run(smis, fms, procs, name):
    import multiprocessing as mp
    t0 = time.time()
    cs = 2000
    jobs = [(smis[i:i + cs], fms[i:i + cs]) for i in range(0, len(smis), cs)]
    with mp.get_context('spawn').Pool(procs) as pool:
        parts = pool.map(chunk, jobs, chunksize=2)
    H = np.concatenate([p[0] for p in parts]); N = np.concatenate([p[1] for p in parts]); F = np.concatenate([p[2] for p in parts])
    np.save(f'{OUT}/{name}_hash.npy', H); np.save(f'{OUT}/{name}_num.npy', N); np.save(f'{OUT}/{name}_fvec.npy', F)
    print(f'{name}: {H.shape} {time.time()-t0:.0f}s  empty-core {np.mean(H[:,0]==0):.3f}  bad-formula {np.mean(F[:,0]<0):.4f}',
          flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--step', default='all', choices=['rec', 'str', 'all']); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tr = pd.read_parquet(f'{ROOT}/work/train_structs.parquet', columns=['sid', 'smiles', 'formula']).sort_values('sid')
    assert (tr.sid.values == np.arange(len(tr))).all()
    pm = pd.read_parquet(f'{ROOT}/work/pool_meta.parquet', columns=['smiles', 'formula', 'pid'])
    assert (pm.pid.values == np.arange(len(pm))).all()
    if a.step in ('rec', 'all'):
        run(list(tr.smiles.values), list(tr.formula.values), a.procs, 'train')
        run(list(pm.smiles.values), list(pm.formula.values), a.procs, 'pool')
    if a.step in ('str', 'all'):
        run_str(list(tr.smiles.values), a.procs, 'train')
        run_str(list(pm.smiles.values), a.procs, 'pool')
