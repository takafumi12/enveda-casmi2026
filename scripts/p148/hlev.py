# PROP-148 起案の安い検査: H (練習問題) と EV1 の層の構成と router の主な特徴の水準を並べる (学習なし)
# usage: PYTHONHASHSEED=0 PYTHONPATH=src scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p148/hlev.py (main の data と scripts/p136 を読む。出力は experiments/evidence/p148-hlev/hlev.json)
import os, sys, json
os.environ['P136XR_VAR']='R'
ROOT='/path/to/enveda'
sys.path.insert(0, ROOT+'/scripts/p136'); sys.path.insert(0, ROOT+'/src')
import numpy as np, pandas as pd
import fit_xr as XR
FX=XR.FX
X,inT=FX.h_x_y()
print('H X', X.shape, 'inT', int(inT.sum()), 'cols有', [c for c in ('layer','f','qid') if c in X.columns])
hq=X[inT].drop_duplicates('qid').set_index('qid')
print('H 問い', len(hq), hq.layer.value_counts().to_dict())
E,ke,mk=FX.frame()
el=pd.Series(E.layer.values, index=E.molecule_id.astype(str).values) if 'molecule_id' in E.columns else None
def lev(name, F, Wd, layer_of):
    F=F.copy(); F['e1_raw']=Wd.e1_raw.values; F['e1_rank']=Wd.e1_rank.values
    F['molecule_id']=F.molecule_id.astype(str)
    F['layer']=F.molecule_id.map(layer_of)
    F=F[F.layer.notna()]
    out={}
    for l,g in F.groupby('layer'):
        mols=g.groupby('molecule_id',sort=False)
        r=[]
        for m,h in mols:
            t=h[h.y==1]; w=h[h.e1_raw.notna()]
            e1t=w.loc[w.e1_rank.idxmin()] if len(w) else None
            r.append(dict(cand=len(t)>0, inw=bool(len(t) and t.e1_raw.notna().any()),
                         e1top_ok=bool(e1t is not None and e1t.y==1),
                         e1t_lib=(e1t.lib if e1t is not None else np.nan), e1t_pop=(e1t['pop'] if e1t is not None else np.nan),
                         tpop=(t['pop'].max() if len(t) else np.nan), libmax=h.ctx_libmax.iat[0], inpc_t=bool(len(t) and t.pc_rank.notna().any())))
        R=pd.DataFrame(r)
        out[l]=dict(n=len(R), truth_in_set=float(round(R.cand.mean(),3)), truth_in_e1win=float(round(R.inw.mean(),3)), e1_top1_ok=float(round(R.e1top_ok.mean(),3)),
                    med_e1top_lib=float(round(R.e1t_lib.median(),3)), med_e1top_pop=float(round(R.e1t_pop.median(),2)), med_truth_pop=float(round(R.tpop.median(),2)),
                    med_ctx_libmax=float(round(R.libmax.median(),3)), truth_in_pc=float(round(R.inpc_t.mean(),3)))
    print(name, json.dumps(out, ensure_ascii=False,default=float)); return out
D='/path/to/enveda/data/processed/p136/'
res={}
print('qid の接頭辞', sorted(set(q.split(':')[0] for q in hq.index.astype(str))))
pre={'h':'h:','h_c1':None}
pfx=sorted(set(q.split(':')[0] for q in hq.index.astype(str)))
Fs=[]
for n in ('h','h_c1'):
    F=pd.read_parquet(D+f'feat_r/{n}.parquet',columns=['molecule_id','key','y','pop','lib','ctx_libmax','pc_rank'])
    Wd=pd.read_parquet(D+f'e1_up1_m/{n}_w.parquet'); assert (Wd.key.values==F.key.values).all() and (Wd.molecule_id.values==F.molecule_id.values).all()
    F['e1_raw']=Wd.e1_raw.values; F['e1_rank']=Wd.e1_rank.values; F['src']=n; Fs.append(F)
F=pd.concat(Fs,ignore_index=True)
X2=X[['qid','key']].copy(); assert len(X2)==len(F) and (X2.key.values==F.key.values).all()
F['molecule_id']=X2.qid.astype(str).values
class _W: pass
Wh=_W(); Wh.e1_raw=F.e1_raw; Wh.e1_rank=F.e1_rank
lay_h=hq.layer.astype(str); lay_h.index=lay_h.index.astype(str)
res['H']=lev('H', F.drop(columns=['e1_raw','e1_rank']), Wh, lay_h)
F=pd.read_parquet(D+'feat_r/ev1.parquet',columns=['molecule_id','key','y','pop','lib','ctx_libmax','pc_rank'])
Wd=pd.read_parquet(D+'e1_up1_m/ev1_w.parquet'); assert (Wd.key.values==F.key.values).all()
L=pd.read_parquet(D+'s3_e1alone/ev1_e1alone.parquet'); lay_e=pd.Series(L.layer.values,index=L.molecule_id.astype(str).values)
res['ev1']=lev('ev1',F,Wd,lay_e)
json.dump(res,open(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/experiments/evidence/p148-hlev/hlev.json','w'),ensure_ascii=False,indent=1,default=float)
