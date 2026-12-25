"""PROP-005: identity control を v2 の数え方 (同点は悲観的、0 peak だけの分子は分母から除く) で再集計する。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from casmi.spectra import Store
st=Store(); qs=pd.read_parquet(ROOT / 'data/processed/p002/query_spectra.parquet'); qs['np']=np.diff(st.off)[qs.row.to_numpy()]
allzero=qs.groupby('qid').np.max().eq(0)
res={}
for p in ['J-np','J-e180','J-alt']:
    r=pd.read_parquet(ROOT / f'experiments/evidence/p002-identity/identity_{p}.parquet').set_index('qid')
    allq=pd.read_parquet(ROOT / 'data/processed/p002/queries.parquet').query('set==@p').qid
    r=r.reindex(allq); r['rank']=r['rank'].fillna(0); r['in_window']=r['in_window'].fillna(False).astype(bool)
    z=allzero.reindex(r.index).fillna(False)
    d=r[~z]
    ok=(d['rank']==1)  # rank は同点を悲観的に数えた値
    w=d[d['in_window']]
    res[p]={"n_all":len(r),"n_zero_peak_excluded":int(z.sum()),"n_denominator":len(d),
            "rank1_pessimistic":float(ok.mean()),"rank1_pessimistic_given_window":float((w['rank']==1).mean()),
            "n_fail":int((~ok).sum()),"n_out_of_window":int((~d['in_window']).sum()),
            "pass_0.99":bool(ok.mean()>=0.99),"pass_0.99_given_window":bool((w['rank']==1).mean()>=0.99)}
print(json.dumps(res,ensure_ascii=False,indent=1))
json.dump(res,open(ROOT / 'experiments/evidence/p005-identity/identity_v2.json', 'w'),ensure_ascii=False,indent=1)
