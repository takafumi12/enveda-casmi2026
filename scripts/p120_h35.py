"""PROP-120 段 0c: H の問い (p117 h_queries) のうち a_out に居ない分子と、集合に正解が居る問いの数を層ごとに (rule の材料)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p120_h35.py"""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import p117_score as S  # noqa: E402
import p114_spec as SP  # noqa: E402
Q, _ = S.h_queries()
e1 = pickle.load(open(os.path.join(SP.PR, 'p120/e1h/e1h.pkl'), 'rb'))['res']
out = {}
for l in ('h', 'h_c1'):
    a = pd.read_parquet(os.path.join(SP.PR, 'p120/a_out', f'{l}.parquet'))
    q = Q[Q.lane == l].copy()
    q['in_aout'] = q.molecule_id.isin(set(a.molecule_id))
    pos = a[a.y.astype(bool) & a.A_a_inB].molecule_id
    q['pos_inB'] = q.molecule_id.isin(set(pos))
    q['e1_has'] = [bool(e1.get((l, m), {}).get('has')) and 'pid' in e1.get((l, m), {}) for m in q.molecule_id]
    out[l] = {ly: dict(n=int(len(g)), use=int(g.use.sum()), in_aout=int(g.in_aout.sum()), pos_inB=int(g.pos_inB.sum()),
                      pos_inB_e1none=int((g.pos_inB & ~g.e1_has).sum()), e1_none=int((~g.e1_has).sum()),
                      miss_aout_use=int((~g.in_aout & g.use).sum()))
              for ly, g in q.groupby('layer')}
    print(l, out[l], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(HERE), 'experiments/evidence/p120-s0c/h_queries.json'), 'w'), indent=1)
