"""PROP-134 段 2 (c) の identity: --up1 を足した p117_feat を今の経路 (--up1 なし) で回した出力 (p134/feat117_id/<lane>_id.parquet、
--max 20) が、11-01 の p117/feat/<lane>.parquet の同じ分子の行と全列で一致するか (NaN は NaN で一致)。一致しなければ assert で落ちる。
出力: experiments/evidence/p134-feat/feat117_id.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p134/feat117_id.py
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p134-feat')


def main():
    rep = {}
    for lane in ('h', 'mm2a_0', 'mb32'):
        A = pd.read_parquet(os.path.join(PR, f'p134/feat117_id/{lane}_id.parquet'))
        B = pd.read_parquet(os.path.join(PR, f'p117/feat/{lane}.parquet'))
        mids = sorted(A.molecule_id.unique())
        B = B[B.molecule_id.isin(mids)]
        assert list(A.columns) == list(B.columns), (lane, set(A.columns) ^ set(B.columns))
        bad = []
        for m in mids:
            a = A[A.molecule_id == m].reset_index(drop=True); b = B[B.molecule_id == m].reset_index(drop=True)
            if len(a) != len(b):
                bad.append((m, 'rows', len(a), len(b))); continue
            for c in a.columns:
                x, y = a[c].values, b[c].values
                eq = (x == y) | (pd.isna(x) & pd.isna(y)) if x.dtype.kind in 'fc' else (x == y)
                if not np.all(eq):
                    bad.append((m, c)); break
        rep[lane] = dict(mols=len(mids), rows=len(A), cols=len(A.columns), mismatch=bad[:10], n_mismatch=len(bad))
        print(lane, rep[lane], flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'feat117_id.json'), 'w'), indent=1, default=str)
    assert all(v['n_mismatch'] == 0 for v in rep.values()), rep


if __name__ == '__main__':
    main()
