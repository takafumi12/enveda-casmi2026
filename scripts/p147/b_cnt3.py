# PROP-147 B 起案の数え (起案の段、読むだけ)。scratchpad で回した物の写し。入力の pcreach2_m.parquet は b-probe-counts-2026-11-14 の scratchpad (bprobe/) の中間物。
import json, pandas as pd, numpy as np
P='/path/to/enveda/data/processed/'
ek=pd.read_parquet(P+'splits/roles_v2/excl_keys.parquet'); print(ek.why.value_counts().to_dict())
eks=set(ek.key)
q=pd.read_parquet(P+'p136/tab_m/sim_m/queries.parquet')
hx=pd.read_parquet(P+'p133/hx/panel/meta.parquet',columns=['key','layer','side'])
rs=pd.read_parquet(P+'splits/roles_v2/structs.parquet',columns=['key','role','holdout','source','group_id'])
res=dict(rm_in_excl_keys=float(q.key.isin(eks).mean()), hx_in_excl_keys=hx.groupby('side').key.apply(lambda s: float(s.isin(eks).mean())).to_dict())
h=rs[rs.source=='h']; res['h_struct_in_excl_keys']=float(h.key.isin(eks).mean()); res['h_holdout']=h.holdout.value_counts().to_dict()
print(json.dumps(res,indent=1))
