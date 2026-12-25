# PROP-149 起案の検査の入力 (設計レビュー B4): 偵察 scout-dynamic-2026-11-13 §1・§6 の script を写した物。出力は data/processed/p149/ (git 外)
# 案3: 「正解が自前の DB に居るか」を分子の特徴で当て、engine 1 の list と δ (C+守り) を使い分けたときの D (EV1 の中の 5 分割、粗い)
SP=__import__('os').path.join(__import__('os').path.realpath('data'),'processed','p149')+'/'
import pickle, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
F=pd.read_parquet('data/processed/p136/feat_r/ev1.parquet',columns=['molecule_id','key','y','pop','lib','fz','gl','ice','frag','ctx_logwin','ctx_lay','ctx_nq','ctx_libmax','pc_rank','A_a'])
W_=pd.read_parquet('data/processed/p136/e1_up1_m/ev1_w.parquet'); assert (W_.molecule_id.values==F.molecule_id.values).all() and (W_.key.values==F.key.values).all()
F['e1_raw']=W_.e1_raw.values; F['e1_rank']=W_.e1_rank.values; F['inw']=F.e1_raw.notna(); F['inpc']=F.pc_rank.notna()
o=pickle.load(open('data/processed/p136/fit_xr/R/arms/NPX_r1_h0/pred.pkl','rb')); p=o['pred']['ev1']
F['s']=np.column_stack([np.asarray(p[k])[0] for k in o['seeds']]).mean(1)
L=pd.read_parquet('data/processed/p136/s3_e1alone/ev1_e1alone.parquet')
rows=[]
for mid,g in F.groupby('molecule_id',sort=False):
    gs=g.sort_values('s',ascending=False); top=gs.iloc[0]; s2=gs.s.iloc[1] if len(gs)>1 else np.nan
    w=g[g.inw]; e1t=w.loc[w.e1_rank.idxmin()] if len(w) else None
    we=w.sort_values('e1_raw',ascending=False)
    pcs=g[g.inpc]; ws=w
    rows.append(dict(molecule_id=mid,
        n=len(g), n_inw=len(w), n_pc=len(pcs), frac_inw=len(w)/len(g),
        s_top=top.s, s_gap=top.s-s2, top_inw=float(top.inw), top_inpc=float(top.inpc), top_pop=top['pop'], top_lib=top.lib, top_fz=top.fz,
        s_best_inw=ws.s.max() if len(ws) else -1, s_best_pc=pcs.s.max() if len(pcs) else -1,
        e1_top_raw=we.e1_raw.iloc[0] if len(we) else np.nan, e1_gap=(we.e1_raw.iloc[0]-we.e1_raw.iloc[1]) if len(we)>1 else np.nan,
        e1t_s=e1t.s if e1t is not None else np.nan, e1t_pop=e1t['pop'] if e1t is not None else np.nan, e1t_lib=e1t.lib if e1t is not None else np.nan,
        e1t_is_ctop=float(e1t is not None and e1t.key==top.key), e1t_rank_in_C=(1+(g.s>e1t.s).sum()) if e1t is not None else np.nan,
        libmax=g.ctx_libmax.iat[0], logwin=g.ctx_logwin.iat[0], lay=g.ctx_lay.iat[0], nq=g.ctx_nq.iat[0],
        fz_best_inw=w.fz.max() if len(w) else np.nan, fz_best_out=g[~g.inw].fz.max() if (~g.inw).any() else np.nan,
        gl_best_inw=w.gl.max() if len(w) else np.nan, gl_best_out=g[~g.inw].gl.max() if (~g.inw).any() else np.nan,
        tpop=g[g.y==1]['pop'].max() if (g.y==1).any() else np.nan))
X=pd.DataFrame(rows)
X['ds']=X.s_top-X.e1t_s; X['d_inw_pc']=X.s_best_inw-X.s_best_pc; X['dfz']=X.fz_best_inw-X.fz_best_out; X['dgl']=X.gl_best_inw-X.gl_best_out
M=L.merge(X,on='molecule_id')
feats=[c for c in X.columns if c not in ('molecule_id','tpop')]
def cv_prob(y,seed=0,cols=feats):
    pr=np.zeros(len(M)); skf=StratifiedKFold(5,shuffle=True,random_state=seed)
    for tr,te in skf.split(M,y):
        m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=seed,n_jobs=2)
        m.fit(M.iloc[tr][cols],y[tr]); pr[te]=m.predict_proba(M.iloc[te][cols])[:,1]
    return pr
W={'C1':0.2,'C2a':0.3,'C2b':0.3}
def D(col): return sum(W[l]*M.loc[M.layer==l,col].mean() for l in W)
print('今 (δ+守り) D',round(D('R'),4),' Cだけ',round(D('R_off'),4),' e1 だけ',round(D('e1rr_R'),4))
M['orc_layer']=np.where(M.layer=='C2a',M.e1rr_R,M.R); print('層を完全に当てて C2a だけ e1 へ: D',round(D('orc_layer'),4),'(+',round(D('orc_layer')-D('R'),4),')')
M['orc_own']=np.where(M.layer!='C2b',M.e1rr_R,M.R); print('自前 DB (C1+C2a) を完全に当てて e1 へ: D',round(D('orc_own'),4),'(+',round(D('orc_own')-D('R'),4),')')
M['orc_layer_off']=np.where(M.layer=='C2a',M.e1rr_R,M.R_off); print('C2a→e1、他は守りなしの C: D',round(D('orc_layer_off'),4),'(+',round(D('orc_layer_off')-D('R'),4),')')
M['band']=pd.cut(M.tpop,[-np.inf,3.75,6.03,np.inf],labels=['pop低','pop中','pop高'])

y=(M.layer=='C2a').values.astype(int)
pr=np.mean([cv_prob(y,s_) for s_ in range(3)],0)
RW=pd.read_parquet(SP+'e1raw_rr.parquet'); M['e1raw']=M.molecule_id.map(RW.raw).fillna(0)
M['pr']=pr
M[['molecule_id','layer','source','R','R_off','e1rr_R','e1raw','pr','tpop']].to_parquet(SP+'router_pr.parquet')
for nm,col in [('list',M.e1rr_R),('raw',M.e1raw)]:
    for base in ['R','R_off']:
        M['x']=np.where(pr>0.5,col,M[base]); d=M.x-M.R
        tot=sum(W[l]*d[M.layer==l].mean() for l in W)
        band=M.assign(d=d).groupby(['band','layer'],observed=True).d.mean().unstack().round(4)
        low=sum(W[l]*band.loc['pop低',l] for l in W)
        print(f'送り先 {nm} 基 {base}: D−今 {tot:+.4f} 層',{l:round(d[M.layer==l].mean(),4) for l in W},'| 知名度の低い帯の D',round(low,4)); print(band.to_string())
