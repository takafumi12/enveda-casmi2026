"""PROP-108 §6.2 の記述 (閉じた後、正解は読まない、CPU 数秒、.venv)。

段 0a の分子ごとの表 (data/processed/p108/s0a_per_molecule.parquet) と seen15.json の id の突合だけで、
狙いの型 (base の e1 の 1・2 位がどちらも同じ組成の C 行) の母集団のうち、PROP-106 で見た 15 分子が何割かを数える。
出力: experiments/evidence/p108-s0a/type_pop.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p108_type_pop.py
"""
import json, os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, 'experiments/evidence/p108-s0a')
PQ = os.path.realpath(os.path.join(ROOT, 'data/processed/p108/s0a_per_molecule.parquet'))

d = pd.read_parquet(PQ)
s = json.load(open(os.path.join(EV, 'seen15.json')))
seen = set(s['L4']) | set(s['ctrl'])
assert len(seen) == 15
out = {'note': '型 = exact_nodv_s11_top12_both_C_tol_mass_base (base の 1・2 位がどちらも同じ組成の C 行)。1 位の動き = exact、ranker p2nodv_s11'}
for sub in ['mb32', 'pep84', 'e180_400', 'jnp_c1']:
    m = d[d['sub'] == sub]
    assert len(m) > 0, sub
    typ = m.exact_nodv_s11_top12_both_C_tol_mass_base.astype(bool)
    chg = m.exact_nodv_s11_top1_changed.astype(bool)
    r = {'n': int(len(m)), 'type_n': int(typ.sum()), 'top1_changed': int(chg.sum()), 'top1_changed_in_type': int((chg & typ).sum()),
         'gap12_base_median': float(m.nodv_s11_gap12_base.median())}
    if sub == 'mb32':
        ids = set(m.molecule_id)
        assert seen <= ids
        r['type_in_seen15'] = int(m[typ].molecule_id.isin(seen).sum())
        r['type_not_seen'] = sorted(set(m[typ].molecule_id) - seen)
        r['top1_changed_ids'] = sorted(m[chg].molecule_id)
        r['top1_changed_unseen'] = int((chg & ~m.molecule_id.isin(seen)).sum())
        r['gap12_base_median_seen'] = float(m[m.molecule_id.isin(seen)].nodv_s11_gap12_base.median())
        r['gap12_base_median_unseen'] = float(m[~m.molecule_id.isin(seen)].nodv_s11_gap12_base.median())
    out[sub] = r
json.dump(out, open(os.path.join(EV, 'type_pop.json'), 'w'), ensure_ascii=False, indent=1)
print('[p108 type_pop]', json.dumps(out, ensure_ascii=False))
