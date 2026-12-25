"""PROP-134 段 3 (a) の診断 (11-08、使い捨てを残す): 9c′ を注入の M (δ の表の候補 = A_a_inB の行) に当てた e1 の 1 位の正解率を、旧の注入の M・δ の A の 1 位と並べる。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/e1_window_diag.py  (ROOT で)
"""
import sys, os, glob, pickle, numpy as np, pandas as pd
sys.path.insert(0,'scripts'); sys.path.insert(0,'src'); sys.path.insert(0,'scripts/p134')
import p111_score as SC, p114_spec as SP
from p100_score import order_list
rk=SC.ranker(SP.RANKER_9C); pop=SC.pop_v1()
def rate(fs, T, raw=False):
    hit=n=hit1=0
    for f in fs:
        d=pickle.load(open(f,'rb')); cols=d['meta']['cols']
        for q,r in d['rec'].items():
            q=str(q).split(':',1)[-1]
            ks=list(r['key']); s=SC.predict(r['M'],cols,rk)
            idx,_,_=order_list(np.asarray(s,np.float64),dict(key=ks,formula=['']*len(ks),pid=np.asarray(r['pid'])),pop)
            tk=set(T.key[(T.molecule_id==q)&T.y.astype(bool)])
            n+=1; hit+=int(ks[idx[0]] in tk); hit1+=int(ks[int(np.argmax(s))] in tk)
    return hit, hit1, n
for lane,old in (('mb32','lane_mb32'),('mm2a_0',None)):
    T=pd.read_parquet(f'data/processed/p134/feat/{lane}.parquet',columns=['molecule_id','key','y']); T['molecule_id']=T.molecule_id.astype(str)
    print(lane,'up1 (order_list top, raw argmax, n)', rate(sorted(glob.glob(f'data/processed/p134/hfeat/{lane}_up1/c*of*.pkl')),T))
    if old:
        T0=pd.read_parquet(f'data/processed/p128/feat/{lane}.parquet',columns=['molecule_id','key','y']); T0['molecule_id']=T0.molecule_id.astype(str)
        print(lane,'old inj', rate(sorted(glob.glob(f'data/processed/p128/hfeat/{old}/c*of*.pkl')),T0))
# δ's own top (A_a_rank==1) truth rate, for reference
for lane in ('mb32','mm2a_0'):
    T=pd.read_parquet(f'data/processed/p134/feat/{lane}.parquet',columns=['molecule_id','y','A_a_rank'] if True else None)
    t=T[T.A_a_rank==1]; print(lane,'A top1 truth', int(t.y.sum()), t.molecule_id.nunique())
