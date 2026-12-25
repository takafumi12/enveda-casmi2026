"""PROP-147 ap の nb_assert (p147-rule-apnb) の外れの記述 (判定に使わない): NB の C の表で手元と pop が違う行に手元の pop を入れたら list がどう動くか。
出力は stdout の json (experiments/evidence/p147-smoke/p147ap/nb_assert_fail_impact.json に保存)。
使い方: scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p147/ap_nbassert_impact.py > experiments/evidence/p147-smoke/p147ap/nb_assert_fail_impact.json
"""
import json, sys, os, numpy as np, pandas as pd
PR='/path/to/enveda/data/processed'
out={}
for lane in ['mm2a_0','mm2a_1']:
    wk=f'{PR}/p147/smoke/p147ap/{lane}/kroot/kaggle/working'; ds=f'{PR}/p147/smoke/p147ap/{lane}/kroot/kaggle/input/casmi26-p136d-c'
    sys.path.insert(0, ds); import importlib, c127 as G; importlib.reload(G); sys.path.remove(ds)
    C=pd.read_parquet(f'{wk}/p128/ctab.parquet'); C['molecule_id']=C.molecule_id.astype(str)
    L=pd.read_parquet(f'{PR}/p147/nbassert/{lane}_full1_p117_nbz.parquet')[['molecule_id','key','pop']].rename(columns={'pop':'pop_l'})
    C=C.merge(L,on=['molecule_id','key'],how='left',validate='many_to_one')
    pl0=np.nan_to_num(C.pop_l.values.astype(np.float64),nan=0.0)
    dpop=pl0-C.pop0.values.astype(np.float64)
    ch=np.abs(dpop)>0
    seeds=json.load(open(f'{ds}/features.json'))['seeds']
    raw=np.array([C[f'raw_{s}'].values.astype(np.float64) for s in seeds])+0.15*dpop[None,:]
    def lists(s,r):
        D=pd.DataFrame(dict(m=C.molecule_id.values,s=s,r=r,a=C.A_a_rank.values,k=C.mkey.fillna('#'+C.key.astype(str)).values,
                            e1top=(C.e1_rank==1).values,smiles=C.smiles.values,_row=np.arange(len(C))))
        Gd,_=G.guard(G.ranked_table(D),2.2916126871112814); Gd=G.cut(Gd)
        return {m:list(g.smiles.values) for m,g in Gd.groupby('m',sort=False)}
    L0=lists(C.s.values,C.r.values)
    L1=lists((1/(1+np.exp(-raw))).mean(0),raw.mean(0))
    mols=sorted(set(C.molecule_id[ch]))
    pos=[]
    for m in mols:
        ks=C[(C.molecule_id==m)&ch].smiles.tolist()
        p0=[(L0[m].index(x)+1 if x in L0[m] else None) for x in ks]; p1=[(L1[m].index(x)+1 if x in L1[m] else None) for x in ks]
        pos.append(dict(m=m,rank_nb=p0,rank_localpop=p1,top1_same=L0[m][:1]==L1[m][:1]))
    out[lane]=dict(rows_changed=int(ch.sum()),mols=len(mols),mols_list_changed=sum(L0[m]!=L1[m] for m in L0),
                   mols_top1_changed=sum(L0[m][:1]!=L1[m][:1] for m in L0),detail=pos)
print(json.dumps(out,ensure_ascii=False,indent=0))
