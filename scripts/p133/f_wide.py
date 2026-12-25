"""HOLDX の大きい版の数え (.venv、CPU 4、PROP-133 の書き直しの起案、止める線にしない)。
材料 = split_v2 の fold 0-4・H 外・MSG 外の構造。NP_Score の閾値 (0.40・0.48・0.60) ごとに:
  (1) library の数 (1 / 2 以上)・COCONUT に居るか (pool_meta の src 2・3、key は metric_key か ik14_rdkit)
  (2) 9 lane・J-c1np・J (J-alt・J-e180・J-np) の正解と key 一致か Tc >= 0.85 (ECFP4 2048) の兄弟
  (3) 問いの単位 = (構造, library)。library ごとの spectrum の ctx_lay (0 = [M+H]+ あり・1 = 負イオンだけ・2 = その他、p117_score.LAYCODE の型)
  (4) 構造ごとに外すと上流の学習から抜ける train の spectrum の割合
集計値だけを書く (構造ごとの表は書かない)。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/f_wide.py <repo root> <out dir>
"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric
import p130_g0 as G
import p116_r0 as R
assert metric.rdkit_version_ok()
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'ik14_rdkit', 'normalized_smiles'])
g = g.drop_duplicates('group_id')
r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'ionization_mode', 'instrument_type'])
rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
rc = rc[rc.num_peaks > 0]
n_train_rows = int(r.fold.astype(str).isin(list('01234')).sum())
H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'src'])
coco = set(pm.key[pm.src.isin([2, 3])])
tr = g[g.fold.astype(str).isin(list('01234')) & ~g.metric_key.isin(H) & ~g.metric_key.isin(MSG)].copy()
tr = tr[tr.group_id.isin(set(rc.group_id))]
tr['coco'] = tr.metric_key.isin(coco) | tr.ik14_rdkit.isin(coco)
nl = rc.groupby('group_id').ingest_lib.nunique()
tr['nlib'] = tr.group_id.map(nl).fillna(0).astype(int)
B = tr[tr.np_score >= 0.40].copy()
# 兄弟 (9 lane・J-c1np・J)
mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
J = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet') for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
FS = G.fps(B.normalized_smiles.astype(str).tolist())
def sibflag(ref):
    K = G.keys_of(ref)
    rk = set(v for v in K.values() if v)
    return B.metric_key.isin(rk) | (np.nan_to_num(G.maxsim(FS, G.fps(ref))) >= 0.85)
B['sib_panel'] = sibflag(list(mem.smiles.astype(str)) + list(jn.smiles.astype(str)))   # 9 lane・J-c1np (judge の正解)
B['sib_J'] = sibflag(list(J.smiles.astype(str)))                                       # J (J-alt = J-c1x の源・J-e180・J-np)
B['sib'] = B.sib_panel
B['sibx'] = B.sib_panel | B.sib_J   # brief の除外 (9 lane・J-c1np・J の全部)
B['fp_none'] = [f is None for f in FS]
# 問いの単位 (構造, library) と ctx_lay
rb = rc[rc.group_id.isin(set(B.group_id))].copy()
rb['mh'] = rb.adduct == '[M+H]+'; rb['neg'] = rb.ionization_mode != 'positive'
u = rb.groupby(['group_id', 'ingest_lib']).agg(mh=('mh', 'any'), neg=('neg', 'all'), n=('row', 'size'),
                                                 tims=('instrument_type', lambda s: (s == 'timsTOF').any())).reset_index()
u['ctx'] = np.where(u.mh, 0, np.where(u.neg, 1, 2))
nrow = rc[rc.fold.astype(str).isin(list('01234'))].groupby('group_id').size()
out = {'n_train_rows_fold04': n_train_rows, 'note': 'key は metric_key か ik14_rdkit で pool の COCONUT (src 2・3) と照合。問いの単位 = (構造, library)'}
for th in (0.40, 0.48, 0.60):
    S = B[(B.np_score >= th) & ~B.sib]
    o = {'structs': int(len(S)), 'sib_removed': int(((B.np_score >= th) & B.sib).sum()), 'sib_J_in_structs': int(S.sib_J.sum()),
         'sib_J_in_nlib_ge2': int((S.sib_J & (S.nlib >= 2)).sum()),
         'nlib_ge2': int((S.nlib >= 2).sum()), 'nlib_1': int((S.nlib == 1).sum()),
         'coco': int(S.coco.sum()), 'coco_nlib1': int((S.coco & (S.nlib == 1)).sum()), 'coco_nlib_ge2': int((S.coco & (S.nlib >= 2)).sum())}
    us = u[u.group_id.isin(set(S.group_id))]
    o['units'] = int(len(us)); o['units_per_struct'] = float(len(us) / max(len(S), 1))
    o['units_ctx'] = {str(k): int(v) for k, v in us.ctx.value_counts().sort_index().items()}
    o['units_tims'] = int(us.tims.sum())
    o['struct_any_mh'] = int(us.groupby('group_id').mh.any().sum())
    o['units_per_struct_q'] = [float(x) for x in np.percentile(us.groupby('group_id').size(), [50, 75, 90, 99])]
    o['train_rows_of_structs'] = int(nrow.reindex(S.group_id).fillna(0).sum())
    o['train_rows_frac'] = o['train_rows_of_structs'] / n_train_rows
    o['rows_per_struct_q'] = [float(x) for x in np.percentile(nrow.reindex(S.group_id).fillna(0), [50, 90, 99])]
    # J の兄弟も除いた集合 (brief の除外)。問いの単位を構造あたり 3 までで数える
    Sx = B[(B.np_score >= th) & ~B.sibx]
    ux = u[u.group_id.isin(set(Sx.group_id))].merge(Sx[['group_id', 'nlib', 'coco']], on='group_id')
    ux['cap3'] = ux.groupby('group_id').cumcount() < 3
    x = {'structs': int(len(Sx)), 'nlib_ge2': int((Sx.nlib >= 2).sum()), 'nlib_1': int((Sx.nlib == 1).sum()), 'coco': int(Sx.coco.sum()),
         'coco_nlib1': int((Sx.coco & (Sx.nlib == 1)).sum()), 'coco_nlib_ge2': int((Sx.coco & (Sx.nlib >= 2)).sum())}
    for nm, m in (('ge2', ux.nlib >= 2), ('lib1', ux.nlib == 1)):
        uu = ux[m & ux.cap3]
        x[f'units_cap3_{nm}'] = int(len(uu)); x[f'units_cap3_{nm}_coco'] = int(uu.coco.sum())
        x[f'units_cap3_{nm}_ctx'] = {str(k): int(v) for k, v in uu.ctx.value_counts().sort_index().items()}
    x['train_rows_frac'] = float(nrow.reindex(Sx.group_id).fillna(0).sum() / n_train_rows)
    o['excl_J_sib'] = x
    out[f'np{th:.2f}'] = o
out['fp_none'] = int(B.fp_none.sum())
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(f'{OUT}/wide_counts.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
