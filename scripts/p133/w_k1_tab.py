"""PROP-133 段 0 K1 (表の器の分): 手を入れた scripts/p134/delta_tab.py (env P134T_DIR、lane hx) を H・h_c1・EV1 に当てて、
p134/feat/<lane>.parquet (δ@up1 の 150 列の表) とビット一致 (列・行・値、NaN の位置) を確かめる (.venv、CPU)。
入力 = data/processed/p133/k1tab/{feat120,cands,hfeat} (p134 への link)、出力 = p133/k1tab/feat/<lane>.parquet。
→ experiments/evidence/p133-s0/k1.json の 'tab'
"""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
FE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))['arms']['delta']['feats']
ev = os.path.join(ROOT, 'experiments/evidence/p133-s0/k1.json')
res = json.load(open(ev)) if os.path.exists(ev) else {}
out = {}
for l in sys.argv[1].split(','):
    a = pd.read_parquet(os.path.join(PR, 'p134/feat', f'{l}.parquet')); b = pd.read_parquet(os.path.join(PR, 'p133/k1tab/feat', f'{l}.parquet'))
    r = dict(rows=int(len(a)), cols_same=list(a.columns) == list(b.columns), rows_same=len(a) == len(b))
    if r['cols_same'] and r['rows_same']:
        ne = [c for c in a.columns if not a[c].equals(b[c])]
        r['cols_ne'] = ne
        r['delta150_ne'] = [c for c in FE if c in ne]
    r['pass'] = bool(r['cols_same'] and r['rows_same'] and not r.get('cols_ne'))
    out[l] = r
    print(l, r, flush=True)
res['tab'] = dict(what='delta_tab (P134T_DIR・lane hx を足した版) を H・h_c1・EV1 に当てた表が p134/feat とビット一致 (pandas equals、NaN の位置込み)', lanes=out)
os.makedirs(os.path.dirname(ev), exist_ok=True)
json.dump(res, open(ev, 'w'), indent=1, ensure_ascii=False)
assert all(r['pass'] for r in out.values()), out
