"""PROP-120 段 0c: H2(b) の lane の基準。v5 の e1 の上位 60 (p114/base_v5、RANKER_9C の点 + 0.15·知名度) が正解を持つ割合と、
それが生成物 (forms の '|gen') か pool の行かを層ごとに数える (一致は casmi.metric.metric_key(SMILES))。H の C2b (51/327、全部生成物) と比べる。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p120_h2blane.py experiments/evidence/p120-s0c/h2b_lane.json
"""
import json, os, pickle, sys
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402
from casmi.metric import metric_key  # noqa: E402

mk = lru_cache(maxsize=None)(metric_key)


def main(out):
    L = pd.read_parquet(os.path.join(SP.PR, 'p119/s1_per_mol_final.parquet'))
    res = {}
    for lane in SP.SPECS:
        tr = SP.truth(lane)
        B = pickle.load(open(os.path.join(SP.PR, 'p114/base_v5', f'{lane}.pkl'), 'rb'))
        lay = L[L.lane == lane].set_index('molecule_id').layer
        R = []
        for m, (smis, keys, lib_max, scs, forms) in B.items():
            if m not in tr:
                continue
            tk = mk(tr[m][1])
            hit = [i for i, s in enumerate(smis) if mk(s) == tk]
            gen = bool(hit) and '|gen' in str(forms[hit[0]])
            R.append(dict(layer=lay.get(m, '?'), n_top=len(smis), top_has=bool(hit), top_gen=gen, rank1=bool(hit) and hit[0] == 0))
        R = pd.DataFrame(R)
        assert len(R) > 0, lane
        res[lane] = {ly: dict(n=int(len(g)), top_has=int(g.top_has.sum()), top_pool=int((g.top_has & ~g.top_gen).sum()),
                              top_gen=int(g.top_gen.sum()), rank1=int(g.rank1.sum()), n_top_med=float(g.n_top.median()))
                     for ly, g in R.groupby('layer')}
        print(lane, res[lane], flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(src='p114/base_v5 (v5 の e1 の上位 60)', key='metric_key(SMILES)', lanes=res), open(out, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main(sys.argv[1])
