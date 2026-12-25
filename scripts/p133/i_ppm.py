"""HOLDX の問いの前駆体の誤差 (ppm) の数え (.venv、CPU 4、PROP-133 の ③ の起案、止める線にしない)。
ppm = (構造の単同位体質量 − 前駆体から出した中性質量) / 前駆体から出した中性質量 × 1e6 (符号つき)。
  = 正解の候補の e1__mass_ppm と同じ向き (p111_ppm の note: (候補の質量 − 前駆体から出した質量) / 前駆体 × 1e6)
集合: (1) 天然物型の材料 (fold 0-4・H 外・MSG 外・NP_Score >= 0.48 の構造の enveda-180 以外の行、兄弟は除かない近似) を library ごと
      (2) enveda-180 の材料 (fold 0-4・H 外・MSG 外で別の library も持つ構造の enveda-180 の行)
      (3) H の問いの行 (p096/panels/h/test.parquet)、J-e180 の問いの行、np-examples の全行 (test 型の参照)
行の値と、問いの単位 (構造, library) の中央値 (H の器の target と同じ取り方の近似: 単位の行の全部の中央値) の両方を書く。
集計値だけを書く (行・構造ごとの表は書かない)。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/i_ppm.py <repo root> <out dir>
"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.pool import neutral_mass  # 数えの近似: 器は v5 の casmi.chem.neutral_mass (同じ adduct の式の見込み、段 0 の K13 で器のもので数え直す)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'mono_mass']).drop_duplicates('group_id')
r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'precursor_mz', 'precursor_error_ppm'])
rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
rc = rc[rc.num_peaks > 0].merge(g[['group_id', 'mono_mass', 'np_score', 'metric_key']], on='group_id', how='left')
nm = neutral_mass(rc.precursor_mz.values.astype(np.float64), rc.adduct.values)
rc['ppm'] = (rc.mono_mass.values - nm) / nm * 1e6
H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
f04 = rc.fold.astype(str).isin(list('01234'))
base = rc[f04 & ~rc.metric_key.isin(H) & ~rc.metric_key.isin(MSG)]


def summ(x):
    x = np.asarray(x, np.float64); n_all = len(x); x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=n_all, n_finite=0)
    a = np.abs(x)
    return dict(n=n_all, n_finite=int(len(x)), median=round(float(np.median(x)), 3),
                q05_25_50_75_95=[round(float(v), 2) for v in np.quantile(x, [.05, .25, .5, .75, .95])],
                abs_median=round(float(np.median(a)), 3), abs_q90=round(float(np.quantile(a, .9)), 3),
                frac_abs_lt005=round(float((a < 0.05).mean()), 4), frac_abs_lt1=round(float((a < 1).mean()), 4),
                frac_abs_ge5=round(float((a >= 5).mean()), 4), frac_abs_ge10=round(float((a >= 10).mean()), 4))


def unit_med(d):
    return d.groupby(['group_id', 'ingest_lib']).ppm.median().values


out = dict(note='ppm = (構造の質量 − 前駆体から出した中性質量) / 中性質量 × 1e6 (符号つき、正解の候補の e1__mass_ppm と同じ向き)。'
                'unit = (構造, library) の行の中央値 (H の器の target の近似)。天然物型の材料は兄弟を除かない近似')
# 符号の確認: データの precursor_error_ppm との相関
s = rc[np.isfinite(rc.ppm) & np.isfinite(rc.precursor_error_ppm)].sample(200000, random_state=0) if len(rc) > 200000 else rc
out['sign_check_corr_vs_precursor_error_ppm'] = round(float(np.corrcoef(s.ppm, s.precursor_error_ppm)[0, 1]), 4)
# (1) 天然物型の材料
npm = base[(base.np_score >= 0.48) & (base.ingest_lib != 'enveda-180')]
out['np_material'] = dict(all_rows=summ(npm.ppm), all_units=summ(unit_med(npm)), n_struct=int(npm.group_id.nunique()))
out['np_material_by_lib'] = {lib: dict(rows=summ(d.ppm), units=summ(unit_med(d)), n_struct=int(d.group_id.nunique()))
                             for lib, d in npm.groupby('ingest_lib')}
# (2) enveda-180 の材料 (別の library も持つ構造)
e = base[base.group_id.isin(set(base.group_id[base.ingest_lib == 'enveda-180']))]
nl = e.groupby('group_id').ingest_lib.nunique()
eo = e[e.group_id.isin(set(nl.index[nl >= 2]))]
out['e180_otherlib'] = dict(n_struct=int(eo.group_id.nunique()),
                            e180_rows=summ(eo.ppm[eo.ingest_lib == 'enveda-180']),
                            e180_units=summ(unit_med(eo[eo.ingest_lib == 'enveda-180'])),
                            other_lib_units=summ(unit_med(eo[eo.ingest_lib != 'enveda-180'])))
# (3) H・J-e180・np-examples
byrow = rc.set_index('row')
for nmz, f in (('h', 'h'), ('j_e180', 'j_e180'), ('j_np', 'j_np')):
    t = pd.read_parquet(f'{PR}/p096/panels/{f}/test.parquet', columns=['molecule_id', 'spectrum_id'])
    rows = t.spectrum_id.astype(np.int64)
    hit = rows[rows.isin(byrow.index)]
    d = byrow.loc[hit.values]
    tm = t[t.spectrum_id.astype(np.int64).isin(byrow.index)].copy(); tm['ppm'] = d.ppm.values
    out[f'panel_{nmz}'] = dict(rows=summ(d.ppm), molecules=summ(tm.groupby('molecule_id').ppm.median().values),
                               n_rows_in=int(len(t)), n_rows_found=int(len(hit)))
npx = rc[rc.ingest_lib == 'enveda-np-examples']
out['np_examples_all'] = dict(rows=summ(npx.ppm), units=summ(unit_med(npx)), n_struct=int(npx.group_id.nunique()))
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, 'ppm_counts.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ('all_units', 'e180_units', 'molecules', 'units')}) for k, v in out.items() if k != 'np_material_by_lib'}, ensure_ascii=False)[:3000])
for lib, v in out['np_material_by_lib'].items():
    print(lib, v['n_struct'], v['units'])
