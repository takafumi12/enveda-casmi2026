"""PROP-143 段 2 smoke の族の突き合わせの診断 2 (記述): (a) e1__fz の尺度 (NB の ctab と手元の表) が δ_R の smoke でも同じか
(b) 候補ごとの列が外れる行は SMILES が違う行か。出力は要約だけ。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p143/fam_diag2.py <lane>
"""
import os, sys, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import smoke_final as SF  # noqa: E402

lane = sys.argv[1]
PR = SF.PR
Ts = pd.read_parquet(os.path.join(PR, 'p136/skew_s/feat', f'{lane}.parquet'))
Ts = Ts.assign(molecule_id=Ts.molecule_id.astype(str))
for nm, sm in (('p136d', os.path.join(PR, 'p136/smoke_d')), ('p143', os.path.join(PR, 'p143/smoke'))):
    T = pd.read_parquet(os.path.join(sm, lane, 'kroot/kaggle/working/p128/ctab.parquet'))
    T = T[T.e1_ok.astype(bool)].assign(molecule_id=lambda x: x.molecule_id.astype(str))
    M = T.merge(Ts[['molecule_id', 'key', 'e1__fz', 'e1__fz_single', 'e1__fp_cos', 'e1__lib_max']], on=['molecule_id', 'key'], suffixes=('', '_t'))
    r = M['e1__fz'].values / M['e1__fz_t'].values
    print(nm, 'ctab の e1__fz / 手元の R_s の表の e1__fz: 分位 1・50・99', np.round(np.nanpercentile(r, [1, 50, 99]), 5),
          '| fz_single の比の中央', round(float(np.nanmedian(M['e1__fz_single'].values / M['e1__fz_single_t'].values)), 5),
          '| lib_max の一致', float(np.mean(np.isclose(M['e1__lib_max'], M['e1__lib_max_t'], equal_nan=True))), 'rows', len(M), flush=True)
    print('  ctab の列 (smiles 系):', [c for c in T.columns if 'smi' in c.lower()][:6])
# (b)
T = pd.read_parquet(os.path.join(PR, 'p143/smoke', lane, 'kroot/kaggle/working/p128/ctab.parquet'))
T = T[T.e1_ok.astype(bool)].assign(molecule_id=lambda x: x.molecule_id.astype(str))
d = pickle.load(open(os.path.join(PR, 'p136/skew_s/hfeat', f'{lane}_inj_s_fzq', 'c0of1.pkl'), 'rb'))
H = pd.concat([pd.DataFrame(r['FZ']['qfull'], columns=SF.FZC).assign(molecule_id=str(q), key=list(r['key']), smi_h=list(r['smiles'])) for q, r in d['rec'].items()], ignore_index=True)
M = T.merge(H, on=['molecule_id', 'key'], suffixes=('', '_h'))
e = SF.rel(M['e1__fp_tan'].values.astype(float), M['fp_tan'].values.astype(float)) > SF.TOL
sc = [c for c in T.columns if c.lower() in ('smiles', 'smi', 'cand_smiles')]
print('(b) fp_tan の外れ', int(e.sum()), '/', len(M), '| ctab の smiles 列', sc)
if sc:
    same = (M[sc[0]].astype(str) == M['smi_h'].astype(str)).values
    print('   外れの行で SMILES が同じ', int((e & same).sum()), '違う', int((e & ~same).sum()), '| 一致の行で SMILES が違う', int((~e & ~same).sum()))
