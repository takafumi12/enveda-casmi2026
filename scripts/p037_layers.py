"""PROP-037 review B3・R8: nowhere の届く割合を種の出どころ・正解のライブラリで分け、1 手の move を置換基の付け替え (環外) に絞る。
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p037_layers.py
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p037_reach import prep, neighbors, hit_in, degsig, ROOT, EVD, OUT, S_LIST, LIST_PATH, POOL_M1C  # noqa: E402
from p037_summary import wilson  # noqa: E402
from casmi.pubchem import skeleton  # noqa: E402
from rdkit import Chem  # noqa: E402


def sub_hit(task):
    mid, tsmi, tkey, seed = task
    tm = Chem.MolFromSmiles(tsmi.split(',')[0]); Chem.RemoveStereochemistry(tm)
    can = Chem.MolToSmiles(tm)
    truth = dict(can=can, key=tkey, skel=skeleton(can), sig=degsig(tm))
    b, f = prep(seed)
    nb = neighbors(b, f, ('move_sub',))
    return dict(molecule_id=mid, sub_hit=bool(hit_in(nb, truth)), n1_sub=len(nb), n1_all=len(neighbors(b, f)))


def main():
    d = pd.read_parquet(os.path.join(OUT, 'reach_main.parquet'))
    d = d[d['set'] == 'jalt_nowhere'].set_index('molecule_id')
    sets = pd.read_parquet(os.path.join(ROOT, 'data/processed/p036/sets/jalt_nowhere.parquet')).set_index('molecule_id')
    tp = pd.read_parquet(os.path.join(ROOT, 'data/processed/p010/truth_pc_v2/truth_pc.parquet'), columns=['qid', 'query_lib'])
    lib = tp.drop_duplicates('qid').set_index('qid')['query_lib']
    lst = pd.read_parquet(LIST_PATH).sort_values(['qid', 'pos']).drop_duplicates(['qid', 'key'])
    pm = pd.read_parquet(POOL_M1C, columns=['key', 'smiles']).drop_duplicates('key').set_index('key')['smiles']
    rows, tasks = [], []
    for mid, r in d.iterrows():
        L = lst[lst['qid'] == mid].dropna(subset=['key']).head(S_LIST)
        ds = list(r['list_d']) if r['list_d'] is not None else []
        src = L['source'].tolist()
        assert len(src) == len(ds), mid
        d5 = [(x, s) for x, s in zip(ds[:5], src[:5])]
        hit1 = [s for x, s in d5 if x == 1]
        rows.append(dict(molecule_id=mid, lib=lib.get(mid, '?'), r1=bool(hit1),
                         r1_no_train=any(x == 1 and s != 'train_folds' for x, s in d5),
                         r1_seed_src=hit1[0] if hit1 else None))
        if hit1:
            k = ds[:5].index(1)
            tasks.append((mid, sets.loc[mid, 'truth_smiles'], sets.loc[mid, 'truth_key'], pm[L['key'].iloc[k]]))
    t = pd.DataFrame(rows)
    n = len(t)
    with Pool(int(os.environ.get('CASMI_MAX_WORKERS', 4))) as p:
        sh = pd.DataFrame(p.map(sub_hit, tasks))
    out = dict(
        n=n, R1=round(t['r1'].mean(), 4),
        R1_no_train_seed=round(t['r1_no_train'].mean(), 4), R1_no_train_seed_ci=wilson(int(t['r1_no_train'].sum()), n),
        seed_src_of_hits=t['r1_seed_src'].value_counts().to_dict(),
        by_lib={k: dict(n=int(len(g)), R1=round(g['r1'].mean(), 3), R1_no_train=round(g['r1_no_train'].mean(), 3))
                for k, g in t.groupby('lib')},
        move_sub=dict(hits=int(sh['sub_hit'].sum()), of=len(sh), R1_sub=round(sh['sub_hit'].sum() / n, 4),
                      n1_sub_median_per_seed=float(sh['n1_sub'].median()), n1_all_median_per_seed=float(sh['n1_all'].median())))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    t.merge(sh, on='molecule_id', how='left').to_parquet(os.path.join(EVD, 'layers_nowhere_list5.parquet'))
    json.dump(out, open(os.path.join(EVD, 'layers.json'), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
