"""PROP-146 §7 の得・損の分け (量 × 1 分子あたり、腕の差と守りの効き)。読むだけ、出力は evidence/p146-s1/mece.json"""
import sys, json, importlib.util
import numpy as np, pandas as pd
import os
WT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN_DATA=os.path.realpath(os.path.join(WT,'data'))
sys.path.insert(0, WT+'/scripts/p137'); sys.path.insert(0, WT+'/scripts'); sys.path.insert(0, WT+'/src')
spec=importlib.util.spec_from_file_location('fx', WT+'/scripts/p137/fit_x.py'); FX=importlib.util.module_from_spec(spec); spec.loader.exec_module(FX)
E, ke, mk = FX.frame()
d=pd.read_parquet(os.path.join(MAIN_DATA,'processed/p146/s1/ev1_s1.parquet'))
assert list(d.molecule_id)==list(E.molecule_id), 'order'
lay=d.layer.values
W={'C1':0.2,'C2a':0.3,'C2b':0.3}; n={k:(lay==k).sum() for k in W}
cells={'np':mk['np'],'unused_test':mk['unused']&~mk['nontest'],'unused_nontest':mk['unused']&mk['nontest'],
       'C2a':lay=='C2a','C2b':lay=='C2b'}
assert sum(m.sum() for m in cells.values())==1571
eps=1e-9
out={}
for v in ('on','off','aligned'):
    dd=d[f'NPUX5_{v}'].values-d[f'NPX5_{v}'].values
    rows={}
    for c,m in cells.items():
        L='C1' if c in('np','unused_test','unused_nontest') else c
        w=W[L]/n[L]
        x=dd[m]; g=x[x>eps]; l=x[x<-eps]
        rows[c]=dict(n=int(m.sum()),n_gain=int(len(g)),sum_gain=round(float(g.sum()),2),per_gain=round(float(g.mean()) if len(g) else 0,3),
                     n_loss=int(len(l)),sum_loss=round(float(l.sum()),2),per_loss=round(float(l.mean()) if len(l) else 0,3),
                     net_mol=round(float(x.sum()),2),D_contrib=round(float(w*x.sum()),5))
    rows['D']=round(sum(r['D_contrib'] for r in rows.values()),5)
    out[v]=rows
# 守りの効き (on − off) を腕ごとに
for a in ('NPX5','NPUX5'):
    gg=d[f'{a}_on'].values-d[f'{a}_off'].values
    out['guard_'+a]={c:dict(net_mol=round(float(gg[m].sum()),2),n_up=int((gg[m]>eps).sum()),n_down=int((gg[m]<-eps).sum())) for c,m in cells.items()}
s=json.dumps(out,ensure_ascii=False,indent=1); print(s)
open(os.path.join(WT,'experiments/evidence/p146-s1/mece.json'),'w').write(s+'\n')
