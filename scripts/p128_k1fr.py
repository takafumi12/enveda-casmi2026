"""PROP-128 段 0 K1: identity (e180_400) の断片の列のずれの診断 — ずれる行が電荷の fallback の行か・SMILES は同じか (.venv、CPU 1 分)"""
import pickle, glob, numpy as np, collections
P='/path/to/enveda/data/processed/'
ld=lambda p: pickle.load(open(glob.glob(p+'/**/p111_feats.pkl',recursive=True)[0],'rb'))
A=ld(P+'p112/e1/dprime/e180_400'); B=ld(P+'p128/k1/id_e180_400')
cols=A['cols']; j=cols.index('fr_cnt'); ji=cols.index('fr_int')
n=0; ch=0; mol=collections.Counter(); ex=[]
tot_ch=0
for m,a in A['mol'].items():
    b=B['mol'][m]; pa=np.asarray(a['pid']); npool=int((pa>=0).sum())
    Ma,Mb=np.asarray(a['M'])[:npool],np.asarray(b['M'])[:npool]
    d=(np.abs(Ma[:,j]-Mb[:,j])>1e-5)|(np.abs(Ma[:,ji]-Mb[:,ji])>1e-5)
    sm=list(b['smiles'])[:npool]
    chg=np.array(['+' in s for s in sm]); tot_ch+=chg.sum()
    n+=d.sum(); ch+=(d&chg).sum(); mol[m]+=d.sum()
    for i in np.where(d)[0][:1]:
        if len(ex)<5: ex.append((m, sm[i][:80], a['smiles'][i][:80] if 'smiles' in a else None, Ma[i,j],Mb[i,j]))
print('rows frag differ',n,'of which charged',ch,'charged rows total',tot_ch,'mols',len([k for k,v in mol.items() if v]))
for e in ex: print(e)
