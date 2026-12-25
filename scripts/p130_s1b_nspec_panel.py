import pandas as pd, numpy as np, pickle
PR='/path/to/enveda/data/processed'
K=pickle.load(open(f'{PR}/p130/pred/ranks.pkl','rb')); rk=K['rk']; seeds=K['seeds']
rr=lambda r: np.where(np.asarray(r)>0,1/np.maximum(np.asarray(r),1),0)
for l,src in (('jnp_c1','p128/feat/jnp_c1'),('j_c1np','p128/feat/j_c1np'),('j_c1x','p128/feat/j_c1x'),('mm2a_0','p128/feat/mm2a_0')):
    F=pd.read_parquet(f'{PR}/{src}.parquet'); F['molecule_id']=F.molecule_id.astype(str)
    t=F[F.y].groupby('molecule_id').e1__lib_nspec.max()
    q=np.percentile(t,[10,25,50,75,90]).round(2)
    mids=t.index
    d=np.mean([rr([rk[('delta_J',s)].get((l,m),0) for m in mids])-rr([rk[('delta',s)].get((l,m),0) for m in mids]) for s in seeds],0)
    bins=pd.cut(t.values,[-1,0.01,1.5,2.5,3.5,99])
    g=pd.DataFrame(dict(b=bins,d=d)).groupby('b',observed=True).d.agg(['size','mean']).round(3)
    print(l,'truth lib_nspec q10..90',q,'max',round(t.max(),2)); print(g.T.to_string())
