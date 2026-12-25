"""PROP-037: 1 手で届いた分子 (nowhere・list 種 S=5) を編集の型 (move / swap / shift) ごとに分け、どの型で届くかを数える。
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p037_optype.py
"""
import json, os, sys
from multiprocessing import Pool
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p037_reach import prep, neighbors, hit_in, degsig, ROOT, EVD, OUT, S_LIST, LIST_PATH, POOL_M1C  # noqa: E402
from casmi.pubchem import skeleton  # noqa: E402
from rdkit import Chem  # noqa: E402
OPS = ('move', 'swap', 'shift')


def one(task):
    mid, tsmi, tkey, seed = task
    tm = Chem.MolFromSmiles(tsmi.split(',')[0]); Chem.RemoveStereochemistry(tm)
    can = Chem.MolToSmiles(tm)
    truth = dict(can=can, key=tkey, skel=skeleton(can), sig=degsig(tm))
    b, f = prep(seed)
    return dict(molecule_id=mid, **{o: bool(hit_in(neighbors(b, f, (o,)), truth)) for o in OPS})


def main():
    d = pd.read_parquet(os.path.join(OUT, 'reach_main.parquet'))
    d = d[d['set'] == 'jalt_nowhere'].set_index('molecule_id')
    sets = pd.read_parquet(os.path.join(ROOT, 'data/processed/p036/sets/jalt_nowhere.parquet')).set_index('molecule_id')
    lst = pd.read_parquet(LIST_PATH).sort_values(['qid', 'pos']).drop_duplicates(['qid', 'key'])
    pm = pd.read_parquet(POOL_M1C, columns=['key', 'smiles']).drop_duplicates('key').set_index('key')['smiles']
    tasks = []
    for mid, r in d.iterrows():
        ds = list(r['list_d'])[:5]
        if 1 not in ds:
            continue
        keys = lst.loc[lst['qid'] == mid, 'key'].dropna().head(S_LIST).tolist()
        seed = pm[keys[ds.index(1)]]
        tasks.append((mid, sets.loc[mid, 'truth_smiles'], sets.loc[mid, 'truth_key'], seed))
    with Pool(int(os.environ.get('CASMI_MAX_WORKERS', 4))) as p:
        res = pd.DataFrame(p.map(one, tasks))
    assert res[list(OPS)].any(axis=1).all(), '型別に分けると届かない分子がある (配線)'
    out = dict(n=len(res), **{o: int(res[o].sum()) for o in OPS},
               only={o: int((res[o] & ~res[[x for x in OPS if x != o]].any(axis=1)).sum()) for o in OPS})
    print(out)
    res.to_parquet(os.path.join(EVD, 'optype_nowhere_list5.parquet'))
    json.dump(out, open(os.path.join(EVD, 'optype.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
