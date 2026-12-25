# PROP-147 B 起案の数え (起案の段、読むだけ)。scratchpad で回した物の写し。入力の pcreach2_m.parquet は b-probe-counts-2026-11-14 の scratchpad (bprobe/) の中間物。
"""PROP-147 B 起案の数え 2: H の器の層の規則 (COCONUT に居れば C2a、居なければ PubChem で C2b) で R_m の構造を写す・MSG の重なり・timsTOF。"""
import json
import numpy as np, pandas as pd
P = '/path/to/enveda/data/processed/'
OUT = '/tmp/claude-1000/-home-ubuntu-kaneko-work-space-enveda/42532971-cc77-4a42-9049-c4594c5d680c/scratchpad/b147/'
res = {}
st = pd.read_parquet(P + 'p136/work_s/train_structs.parquet', columns=['sid', 'key'])
sid2key = dict(zip(st.sid, st.key))
q = pd.read_parquet(P + 'p136/tab_m/sim_m/queries.parquet')
R = pd.read_parquet(OUT + '../bprobe/pcreach2_m.parquet'); R['key'] = R.sid.map(sid2key)
rs = pd.read_parquet(P + 'splits/roles_v2/structs.parquet').drop_duplicates('key').set_index('key')
pc = R.groupby('key').inpc.max()
Q = q.set_index('key')
Q['in_coco'] = rs.in_coco.reindex(Q.index)
Q['inpc'] = pc.reindex(Q.index)
Q['in_msg'] = rs.in_msg.reindex(Q.index)
Q['in_msg_tv'] = rs.in_msg_tv.reindex(Q.index)
res['rm_in_coco_na'] = int(Q.in_coco.isna().sum())
coco = Q.in_coco.fillna(False).astype(bool)
res['rm_struct_hbox_type'] = dict(C2a_coco=int(coco.sum()), C2b_pc=int((~coco & (Q.inpc == 1)).sum()), C3=int((~coco & (Q.inpc != 1)).sum()))
res['rm_struct_hbox_type_by_source'] = pd.crosstab(Q.source, np.where(coco, 'C2a', np.where(Q.inpc == 1, 'C2b', 'C3'))).to_dict()
# 群の単位: c1 は C1、c2・c3 は H の器の規則で
R['coco'] = R.key.map(coco)
R['ht'] = np.where(R.regime == 'c1', 'C1', np.where(R.coco, 'C2a', np.where(R.inpc == 1, 'C2b', 'C3')))
res['rm_groups_hbox_type'] = R.ht.value_counts().to_dict()
res['rm_groups_hbox_type_tims'] = R[R.qlib.isin([0, 9])].ht.value_counts().to_dict()
# MSG (GLACIER・ICEBERG の学習) の重なり
res['rm_struct_in_msg'] = dict(any=float(Q.in_msg.fillna(False).astype(bool).mean()), tv=float(Q.in_msg_tv.fillna(False).astype(bool).mean()))
for nm, sel in [('dev_EV1', rs.role == 'dev'), ('upstream', rs.role == 'upstream'), ('sim_all', rs.role == 'sim')]:
    x = rs[sel]
    res.setdefault('in_msg_by_role', {})[nm] = dict(n=int(len(x)), any=float(x.in_msg.fillna(False).astype(bool).mean()), tv=float(x.in_msg_tv.fillna(False).astype(bool).mean()),
        by_layer0={str(k): float(v.in_msg.fillna(False).astype(bool).mean()) for k, v in x.groupby('layer0')})
hxm = pd.read_parquet(P + 'p133/hx/panel/meta.parquet', columns=['molecule_id', 'key', 'layer', 'source'])
hxm['in_msg'] = hxm.key.map(rs.in_msg).fillna(False).astype(bool)
res['hx_in_msg_by_layer'] = hxm.groupby('layer').in_msg.mean().to_dict()
res['hx_source_by_layer'] = pd.crosstab(hxm.source, hxm.layer).to_dict()
# hx の問いの timsTOF
t = pd.read_parquet(P + 'p133/hx/panel/test.parquet', columns=['molecule_id', 'instrument_type'])
tims = t.groupby('molecule_id').instrument_type.apply(lambda s: s.astype(str).str.contains('tims', case=False).any())
hxm['tims'] = hxm.molecule_id.map(tims)
res['hx_tims_by_layer'] = hxm.groupby('layer').tims.mean().to_dict()
res['hx_tims_by_source'] = hxm.groupby('source').tims.mean().to_dict()
# R_m の構造で、H・hx の問いになっていない物
hset = set()
for lane in ['h', 'h_c1']:
    f = pd.read_parquet(P + f'p136/feat_r/{lane}.parquet', columns=['molecule_id', 'mkey', 'y'])
    hset |= set(f[f.y == 1].mkey)
new = set(Q.index) - set(hxm.key) - hset
res['rm_struct_not_in_h_or_hx'] = dict(n=len(new), by_source=Q.loc[sorted(new)].source.value_counts().to_dict(),
                                         hbox_type=pd.Series(np.where(coco.loc[sorted(new)], 'C2a', np.where(Q.loc[sorted(new)].inpc == 1, 'C2b', 'C3'))).value_counts().to_dict())
json.dump(res, open(OUT + 'cnt2.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
