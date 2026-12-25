"""PROP-143 段 2 smoke の族の突き合わせの診断 (記述): NB の ctab の族と手元の skew の qfull の族の不一致を列・分子ごとに分ける。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p143/fam_diag.py <smoke の dir> <lane>
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import smoke_final as SF  # noqa: E402
import pickle  # noqa: E402

sm, lane = sys.argv[1], sys.argv[2]
T = pd.read_parquet(os.path.join(sm, lane, 'kroot/kaggle/working/p128/ctab.parquet'))
T = T[T.e1_ok.astype(bool)].assign(molecule_id=lambda x: x.molecule_id.astype(str))
d = pickle.load(open(os.path.join(SF.PR, 'p136/skew_s/hfeat', f'{lane}_inj_s_fzq', 'c0of1.pkl'), 'rb'))
H = pd.concat([pd.DataFrame(r['FZ']['qfull'], columns=SF.FZC).assign(molecule_id=str(q), key=list(r['key'])) for q, r in d['rec'].items()], ignore_index=True)
M = T.merge(H, on=['molecule_id', 'key'], how='inner', suffixes=('', '_h'))
a, b = M['e1__fz'].values.astype(float), M['fz'].values.astype(float)
print('fz: NB の値と手元の比 (中央・分位)', np.nanmedian(a / b), np.nanpercentile(a / b, [1, 50, 99]))
print('fz: NB の値 vs 手元の値 ×100', np.nanmax(np.abs(a - b * 100) / np.maximum(1, np.abs(b * 100))))
print('fz: NB の値 vs fz_norm 等の別の列と一致するか', {c: float(np.nanmax(np.abs(a - M[c].values))) for c in ('fz', 'fz_single', 'fz_merged', 'fz_norm')})
for c in ('fz_single', 'fp_cos'):
    e = SF.rel(M['e1__' + c].values.astype(float), M[c].values.astype(float))
    bad = M.loc[e > SF.TOL, 'molecule_id']
    g = M.groupby('molecule_id').size()
    print(c, '外れの行', int((e > SF.TOL).sum()), '分子', bad.nunique(), '| 外れの分子の行の割合 (外れ/全)', (bad.value_counts() / g.reindex(bad.value_counts().index)).round(3).to_dict())
