# PROP-147 B 起案の数え (起案の段、読むだけ)。scratchpad で回した物の写し。入力の pcreach2_m.parquet は b-probe-counts-2026-11-14 の scratchpad (bprobe/) の中間物。
"""PROP-147 B 起案の数え (読むだけ)。R_m の模擬の問いを δ の層の型に写し、既存の表 (H・HOLDX hx) との重なりと正解の知名度を数える。"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/enveda/src')
P = '/path/to/enveda/data/processed/'
OUT = '/tmp/claude-1000/-home-ubuntu-kaneko-work-space-enveda/42532971-cc77-4a42-9049-c4594c5d680c/scratchpad/b147/'
res = {}
st = pd.read_parquet(P + 'p136/work_s/train_structs.parquet', columns=['sid', 'key'])
sid2key = dict(zip(st.sid, st.key))
q = pd.read_parquet(P + 'p136/tab_m/sim_m/queries.parquet')
R = pd.read_parquet(OUT + '../bprobe/pcreach2_m.parquet')
R['key'] = R.sid.map(sid2key)
assert R.key.notna().all()
rs = pd.read_parquet(P + 'splits/roles_v2/structs.parquet', columns=['key', 'smiles_orig', 'in_coco', 'in_pubchem', 'source', 'role', 'holdout', 'in_msg', 'nlib'])
rs = rs.drop_duplicates('key').set_index('key')
R['source'] = R.key.map(rs.source)
R['in_coco'] = R.key.map(rs.in_coco).fillna(False).astype(bool)
# δ の層の型に写す
def dtype(r):
    if r.regime == 'c1': return 'C1'
    if r.regime == 'c2': return 'C2a'
    if r.inpc != 1: return 'C3'
    return 'C2b_pr' if r.in_coco else 'C2b_h'
R['dtype'] = R.apply(dtype, axis=1)
T = R[R.has_truth == 1]
res['groups_all'] = R.dtype.value_counts().to_dict()
res['groups_has_truth'] = T.dtype.value_counts().to_dict()
res['groups_has_truth_by_regime'] = T.regime.value_counts().to_dict()
res['struct_by_source'] = q.source.value_counts().to_dict()
# 既存の表との重なり (構造の単位)
hxm = pd.read_parquet(P + 'p133/hx/panel/meta.parquet', columns=['molecule_id', 'key', 'layer', 'source'])
hxk = set(hxm.key)
hfr = pd.read_parquet(P + 'p136/feat_r/h.parquet', columns=['molecule_id', 'mkey', 'y'])
hc1 = pd.read_parquet(P + 'p136/feat_r/h_c1.parquet', columns=['molecule_id', 'mkey', 'y'])
hk = set(hfr[hfr.y == 1].mkey) | set(hc1[hc1.y == 1].mkey)
qk = set(q.key)
res['rm_struct_in_hx_panel'] = len(qk & hxk)
res['rm_struct_in_H_truth_mkey'] = len(qk & hk)
res['hx_panel_layers'] = hxm.layer.value_counts().to_dict()
res['hx_panel_struct'] = int(hxm.key.nunique())
hxt = pd.read_parquet(P + 'p133/feat/hx.parquet', columns=['molecule_id', 'y', 'pop', 'key'])
use = hxt.groupby('molecule_id').y.max()
res['hx_table_queries'] = int(len(use)); res['hx_table_usable'] = int(use.sum())
lay = hxm.set_index('molecule_id').layer
res['hx_usable_by_layer'] = lay.reindex(use[use == 1].index).value_counts().to_dict()
# 層の型ごとに、R_m の群の構造が hx の表で同じ層の問いを既に持つか
for t in ['C1', 'C2a', 'C2b_h', 'C2b_pr']:
    ks = set(T[T.dtype == t].key)
    lay_t = {'C1': 'C1', 'C2a': 'C2a', 'C2b_h': 'C2b', 'C2b_pr': 'C2b'}[t]
    hk_t = set(hxm[hxm.layer == lay_t].key)
    res.setdefault('struct_overlap', {})[t] = dict(n_struct=len(ks), in_hx_same_layer=len(ks & hk_t), in_hx_any=len(ks & hxk))
# 知名度: c3 ∧ PubChem の正解 (pr / h 型) と EV1・H の C2b の正解
from casmi.popularity import PopLookup
from casmi.pubchem import PubChemIndex
pl = PopLookup(PubChemIndex(P + 'pubchem_idx'), np.load(P + 'pubchem_pop/pop.npy', mmap_mode='r'))
def qs(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return dict(n=int(len(x)), q=[round(float(v), 3) for v in np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])]) if len(x) else {}
pops = {}
for t in ['C2a', 'C2b_h', 'C2b_pr']:
    ks = sorted(set(T[T.dtype == t].key))
    if t == 'C2a':
        rng = np.random.default_rng(0); ks = list(rng.choice(ks, size=min(1500, len(ks)), replace=False))
    v = pl.many([rs.smiles_orig.get(k) for k in ks])
    pops[t] = qs(np.nan_to_num(v, nan=0.0))
for lane in ['ev1', 'h']:
    f = pd.read_parquet(P + f'p136/feat_r/{lane}.parquet', columns=['molecule_id', 'y', 'pop'])
    tp = f[f.y == 1].groupby('molecule_id')['pop'].max()
    pops[f'{lane}_truth_all'] = qs(tp.fillna(0).values)
# EV1 の層つき
from casmi import roles
try:
    ev = pd.read_parquet(P + 'p136/feat_r/ev1.parquet', columns=['molecule_id', 'y', 'pop'])
    import glob
except Exception as e:
    pass
hxp = hxt[hxt.y == 1].groupby('molecule_id')['pop'].max()
for L in ['C2a', 'C2b']:
    ids = hxm[hxm.layer == L].molecule_id
    pops[f'hx_{L}'] = qs(hxp.reindex(ids).fillna(0).values)
res['pop_truth'] = pops
json.dump(res, open(OUT + 'cnt.json', 'w'), ensure_ascii=False, indent=1, default=int)
print(json.dumps(res, ensure_ascii=False, indent=1, default=int))
