"""PROP-103 段 0 gate 0-c の材料: SMILES の集合ごとに Ahmed の raw FP (chem.raw_fingerprint、16,551 bit、bit の選び方の前) を作り、
packbits で data/processed/p103/g0c/raw_<name>.npy に保存する (行順は入力の表のまま)。Ahmed のコード (MIT、v4b の code/casmi/chem.py) を
そのまま import して生成器の設定を揃える。失敗した行は全ゼロ + ok=False (数を出力する、黙って続けない)。
usage: scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_g0c_rawfp.py --set train|v2pool|pool_v1 [--tag fwd]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
V2 = MR / 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool'
CODE = MR / 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code'
OUT = MR / 'data/processed/p103/g0c'
SETS = {'train': (V2 / 'train_structs.parquet', 'smiles'),
        'v2pool': (V2 / 'pool_meta.parquet', 'smiles'),
        'pool_v1': (MR / 'data/processed/candidate_db/pool_v1/pool.parquet', 'smiles')}
_chem = None


def _init():
    global _chem
    sys.path.insert(0, str(CODE))
    from casmi import chem
    _chem = chem


def _work(smis):
    out = np.zeros((len(smis), (16551 + 7) // 8), np.uint8)
    ok = np.zeros(len(smis), bool)
    for i, s in enumerate(smis):
        fp = _chem.raw_fingerprint(s)
        if fp is not None:
            assert fp.shape[0] == 16551, fp.shape
            out[i] = np.packbits(fp); ok[i] = True
    return out, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(SETS))
    ap.add_argument('--tag', default='fwd')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('CASMI_MAX_WORKERS', 14)))
    a = ap.parse_args()
    import rdkit
    OUT.mkdir(parents=True, exist_ok=True)
    path, col = SETS[a.set]
    smis = pd.read_parquet(path, columns=[col])[col].astype(str).tolist()
    assert len(smis) > 0
    t0 = time.time()
    chunks = [smis[i:i + 2000] for i in range(0, len(smis), 2000)]
    with Pool(a.workers, initializer=_init) as p:
        res = p.map(_work, chunks, chunksize=1)
    raw = np.concatenate([r[0] for r in res]); ok = np.concatenate([r[1] for r in res])
    assert raw.shape[0] == len(smis)
    np.save(OUT / f'raw_{a.set}_{a.tag}.npy', raw); np.save(OUT / f'ok_{a.set}_{a.tag}.npy', ok)
    meta = dict(set=a.set, tag=a.tag, rdkit=rdkit.__version__, n=len(smis), n_fail=int((~ok).sum()), secs=round(time.time() - t0, 1))
    json.dump(meta, open(OUT / f'raw_{a.set}_{a.tag}.json', 'w'))
    print(meta, flush=True)


if __name__ == '__main__':
    main()
