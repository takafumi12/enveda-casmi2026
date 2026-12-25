"""PROP-133 段 1: hx の表の key と注入 (hinj) の key の食い違い (keyne) を数える検査 (delta_tab の table が C2 の正解の行の lib で落ちた 11-09 の原因調べ)。"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import numpy as np, pandas as pd
import delta_tab as DT
T = DT.feat120('hx')
R, cols, rk, metas = DT.recs('hx')
HXM = pd.read_parquet(os.path.join(DT.PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'hide', 'kind'])
HXM['molecule_id'] = HXM.molecule_id.astype(str); HK = HXM.set_index('molecule_id')
ic = cols.index('lib_max')
out = dict(rows_ne=0, mols_ne=0, truth_rows_ne=0, truth_ne=[], truth_multi=[], c2_truth_lib=[])
for m, ii in T.groupby('molecule_id', sort=False).indices.items():
    if m not in R: continue
    ok, ks, M = R[m]; jj = ii[ok]
    tk = T.key.values[jj]; rkk = np.asarray(ks); y = T.y.values[jj].astype(bool)
    ne = tk != rkk
    out['rows_ne'] += int(ne.sum()); out['mols_ne'] += int(ne.any())
    if (ne & y).any():
        out['truth_rows_ne'] += int((ne & y).sum()); out['truth_ne'].append([m, HK.hide[m], HK.kind[m], tk[ne & y].tolist(), rkk[ne & y].tolist()])
    if y.sum() > 1:
        out['truth_multi'].append([m, HK.hide[m], tk[y].tolist()])
    if HK.hide[m] == 'h' and y.any() and np.nanmax(np.abs(M[y, ic])) > 0:
        out['c2_truth_lib'].append([m, HK.kind[m], float(np.nanmax(M[y, ic]))])
out['n_truth_multi'] = len(out['truth_multi'])
print(json.dumps(out, ensure_ascii=False, default=str)[:6000])
