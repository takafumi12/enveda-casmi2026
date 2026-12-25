#!/usr/bin/env python3
"""PROP-102 段 4: fragnet の pool の record 表 (rec_ok・rec_aoff・rec_atom・rec_boff・rec_bond) を自前で作る (.venv_fwd、CPU)。

段 1 (`p102_s1_fragnet.py`) は rec_* を Ahmed の実体への symlink にし、2,000 分子の抜き取りで mol_record との一致を確かめただけだった。
提出版の Dataset に Ahmed の表を入れないため、v2-pool の全 SMILES で fn.mol_record → fn.pack_record (MIT のコード) を回して
同じ形式で書き、Ahmed の rec_* と全要素の一致を数える (一致は記述。不一致があっても自前の値を使う = 推論は自前の表で決まる)。
出力: data/processed/p102/tables/full/res/fragnet_rec_own/rec_*.npy (git 外) + experiments/evidence/p102-s4/rec.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p102_s4_rec.py
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
CODE = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
sys.path[:0] = [CODE, os.path.join(CODE, 'fe_v4')]
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(MAIN, 'processed/p102/s1/numba_cache'))
from fams import fragnet as fn  # noqa: E402

AHMED_RES = os.path.join(CODE, 'fe_v4/res/fragnet')
V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
OUT = os.path.join(MAIN, 'processed/p102/tables/full/res/fragnet_rec_own')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s4')


def _one(chunk):
    out = []
    for smi in chunk:
        try:
            r = fn.mol_record(smi)
        except Exception:
            r = None
        out.append(fn.pack_record(r))
    return out


def main():
    t0 = time.time()
    smi = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['smiles']).smiles.astype(str).tolist()
    n = len(smi); assert n > 700000, n
    k = 2000
    chunks = [smi[i:i + k] for i in range(0, n, k)]
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 8))
    with Pool(nw) as p:
        res = [r for part in p.imap(_one, chunks, chunksize=1) for r in part]
    assert len(res) == n
    ok = np.array([r[0] for r in res], np.uint8)
    A = [r[1] for r in res]; B = [r[2] for r in res]
    aoff = np.zeros(n + 1, np.int64); aoff[1:] = np.cumsum([len(a) for a in A])
    boff = np.zeros(n + 1, np.int64); boff[1:] = np.cumsum([len(b) for b in B])
    atom = np.concatenate(A).astype(np.uint8); bond = np.concatenate(B).astype(np.uint8)
    os.makedirs(OUT, exist_ok=True)
    own = dict(rec_ok=ok, rec_aoff=aoff, rec_atom=atom, rec_boff=boff, rec_bond=bond)
    for f, a in own.items():
        np.save(os.path.join(OUT, f + '.npy'), a)
    cmp = {}
    for f, a in own.items():
        b = np.load(os.path.join(AHMED_RES, f + '.npy'), mmap_mode='r')
        same_shape = a.shape == b.shape
        cmp[f] = dict(shape_own=list(a.shape), shape_ahmed=list(b.shape), dtype_own=str(a.dtype), dtype_ahmed=str(b.dtype),
                      equal=bool(same_shape and np.array_equal(a, np.asarray(b))))
    cmp['ok_counts_own'] = {int(v): int(c) for v, c in zip(*np.unique(ok, return_counts=True))}
    rep = dict(n_pool=n, secs=round(time.time() - t0, 1), out=OUT, compare_ahmed=cmp, all_equal=all(v['equal'] for kk, v in cmp.items() if kk.startswith('rec_')))
    assert ok.sum() > 0 and (ok == 1).mean() > 0.99, cmp['ok_counts_own']
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'rec.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == '__main__':
    sys.exit(main())
