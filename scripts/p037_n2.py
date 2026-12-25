"""PROP-037: 2 手の近傍の一意数を標本で実測し、|N1|² の見積もりと比べる (nowhere の分子、中心は正解の構造 = 典型的な大きさの種の代わり)。
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p037_n2.py --n 8
"""
import argparse, json, os, sys
from multiprocessing import Pool

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p037_reach import prep, neighbors, ROOT, EVD, OUT  # noqa: E402
from rdkit import Chem  # noqa: E402


def n2(seed):
    b, f0 = prep(seed)
    n1 = neighbors(b, f0)
    seen = set(n1)
    for s in list(n1):
        bb, ff = prep(s)
        if bb is not None:
            seen.update(neighbors(bb, ff))
    seen.discard(Chem.MolToSmiles(Chem.MolFromSmiles(seed)))
    return len(n1), len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    a = ap.parse_args()
    from p037_reach import _init, window, _G  # noqa: F401
    d = pd.read_parquet(os.path.join(OUT, 'reach_main.parquet'))
    d = d[(d['set'] == 'jalt_nowhere') & d['n1_truth'].notna()].copy()
    # |N1(正解)| が中央値に近い n 分子。中心は正解の構造 (種と同じ大きさ・同じ式なので候補数の桁の見積もりに使う)
    sets = pd.read_parquet(os.path.join(ROOT, 'data/processed/p036/sets/jalt_nowhere.parquet')).set_index('molecule_id')
    d = d.iloc[np.argsort(np.abs(d['n1_truth'] - d['n1_truth'].median()).to_numpy())[:a.n]]
    seeds = [sets.loc[m, 'truth_smiles'].split(',')[0] for m in d['molecule_id']]
    with Pool(int(os.environ.get('CASMI_MAX_WORKERS', 4))) as p:
        res = p.map(n2, seeds)
    out = [dict(molecule_id=m, n1=x, n2=y, n1sq=x * x) for m, (x, y) in zip(d['molecule_id'], res)]
    for o in out:
        print(o, flush=True)
    json.dump(out, open(os.path.join(EVD, 'n2_sample.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
