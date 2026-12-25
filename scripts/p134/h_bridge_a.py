"""PROP-134 段 3 (b) の橋の分解 (記述): H の base の問いで A の順位だけの MRR を新旧で (δ@up1 の H の OOF の橋のうち上流の A の動き)。
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/h_bridge_a.py → experiments/evidence/p134-base/h_bridge_A.json"""
import os,sys,json
R_=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(R_); sys.path[:0]=['scripts/p134','scripts','src']
import fit as F
import pandas as pd, numpy as np
P=F.P
out={}
Xn,bn,_=F.h_table(F.FEAT); Xo,bo,_=F.h_table(F.FEAT_OLD)
qn=P.qrr(Xn,pd.Series(-Xn.A_a_rank.values.astype(float),index=Xn.index),bn); qo=P.qrr(Xo,pd.Series(-Xo.A_a_rank.values.astype(float),index=Xo.index),bo)
ln=Xn[bn].drop_duplicates('qid').set_index('qid').layer; com=ln.index.intersection(qo.index)
for ly in ('C1','C2a','C2b'):
    qs=com[ln[com]==ly]; out[ly]=dict(n=int(len(qs)),A_new=float(qn[qs].mean()),A_old=float(qo[qs].mean()),dA=float((qn[qs]-qo[qs]).mean()),
        rows_new=float(Xn[bn&Xn.qid.isin(qs)].groupby('qid').size().median()),rows_old=float(Xo[bo&Xo.qid.isin(qs)].groupby('qid').size().median()))
print(json.dumps(out,indent=1))
json.dump(out,open('experiments/evidence/p134-base/h_bridge_A.json','w'),indent=1)
