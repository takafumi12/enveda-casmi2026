"""PROP-049 (記述): p049_patch_test.py の PubChem runner の出力 (元 / A-pos) を E180 の正解で採点する (Ahmed の FPNet の学習外)。
出力: experiments/evidence/p049-nb/pc_truth_e180.csv
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p049_pc_truth.py
"""
import json, sys, os, pandas as pd
sys.path.insert(0, 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-v3-models/code')
from casmi import chem
W='data/processed/p049/patch_test'
o=json.load(open(f'{W}/orig/pc_lists.json')); p=json.load(open(f'{W}/p049/pc_lists.json'))
tr=pd.concat([pd.read_parquet(f'data/processed/p033/panels/{x}/truth.parquet') for x in ('e180_400','e180_rest1172')]).set_index('molecule_id')
rows=[]
for m in o:
    tk=chem.score_key(tr.at[m,'smiles'])
    def rk(L): return L.index(tk)+1 if tk in L else None
    rows.append(dict(m=m, x=bool(p[m].get('p049_x')), r_o=rk(o[m]['pc_keys']), r_p=rk(p[m]['pc_keys'])))
d=pd.DataFrame(rows); print(d.to_string())
rr=lambda r: 0 if r is None or pd.isna(r) else 1/r
x=d[d.x]; print('exposed', len(x), 'mrr orig', x.r_o.map(rr).mean(), 'p049', x.r_p.map(rr).mean())
d.to_csv('experiments/evidence/p049-nb/pc_truth_e180.csv', index=False)
