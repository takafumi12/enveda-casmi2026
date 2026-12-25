# PROP-149 起案の検査の入力 (設計レビュー B4): 偵察 scout-dynamic-2026-11-13 §1・§6 の script を写した物。出力は data/processed/p149/ (git 外)
# 案3 の派生: 送った分子で engine 1 の list (知名度 0.15 で並べ替えた後) の代わりに ranker の点の順 (e1_raw) を使うと、知名度の低い帯で損が減るか
import numpy as np, pandas as pd
SP=__import__('os').path.join(__import__('os').path.realpath('data'),'processed','p149')+'/'
F=pd.read_parquet('data/processed/p136/feat_r/ev1.parquet',columns=['molecule_id','key','y'])
W_=pd.read_parquet('data/processed/p136/e1_up1_m/ev1_w.parquet'); assert (W_.key.values==F.key.values).all()
F['e1_raw']=W_.e1_raw.values; F['e1_rank']=W_.e1_rank.values
w=F[F.e1_raw.notna()]
out={}
for mid,g in w.groupby('molecule_id',sort=False):
    t=g[g.y==1]
    if len(t)==0: out[mid]=(0.0,0.0); continue
    r=1+(g.e1_raw>t.e1_raw.max()).sum(); r2=1+(g.e1_rank<t.e1_rank.min()).sum()
    out[mid]=(1/r if r<=25 else 0.0, 1/r2 if r2<=25 else 0.0)
R=pd.DataFrame(out,index=['raw','list']).T
L=pd.read_parquet('data/processed/p136/s3_e1alone/ev1_e1alone.parquet').set_index('molecule_id')
R=R.reindex(L.index).fillna(0); R['e1rr_R']=L.e1rr_R; R['layer']=L.layer
print('window 内の list の RR と保存の e1rr_R の一致 (層ごとの平均)'); print(R.groupby('layer')[['list','e1rr_R','raw']].mean().round(4).to_string())
R[['raw','list']].to_parquet(SP+'e1raw_rr.parquet')
