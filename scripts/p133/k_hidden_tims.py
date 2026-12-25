"""印の無い timsTOF (train[gnps] の instrument_type == 'ToF') を HOLDX の天然物型の材料で数える (.venv、CPU 4、PROP-133 改訂 5 の起案、止める線にしない)。
代理の印 = ingest_lib == 'gnps' かつ instrument_type == 'ToF' (偵察 timstof-np-scout-2026-11-06: この 26,534 行の 96.2% が timsTOF Pro 2 の
GNPS-ION-MOBILITY・GNPS-REFRAME-CCS と一致)。本番の印は段 0 の K14 で外部のメタデータとの照合 (key + 前駆体 m/z 小数 2 桁 + 上位 3 peak 0.1 Da) で付ける。
MassBank mFam MC11・MC16 (286〜429 行) は手元の列では見分けられないので数えに入らない。
材料は f_wide.py と同じ (split_v2 の fold 0-4・H 外・MSG 外・label_conflict と除外行と空の spectrum を除く・NP_Score >= 0.48・9 lane・J-c1np・J と
key 一致か Tc >= 0.85 の兄弟を除く = `p133-g1` の 12,152 構造)。数える物:
  (1) 印のある構造: 数・library の数 (1 / 2 以上)・COCONUT・gnps の外の library を持つか・gnps の中に印の無い行を持つか
  (2) 印の単位 (構造, gnps の印の行) の ctx (0 = [M+H]+ あり・1 = 負イオンだけ・2 = その他)・NP_Score の bin・極性
  (3) 層ごとの試す問いの見込み (C1 = 別の library の参照を残せる / C2a = COCONUT に居る / C2b = 居ない)
  (4) 照合の前の数 (偵察の 1,934・439 との突合) と、H・MSG・兄弟で抜けた数
  (5) 印の行の precursor_error_ppm (host の列) の中央を極性ごとに、enveda-180・np-examples と並べる
集計値だけを書く (構造ごとの表は書かない)。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/k_hidden_tims.py <repo root> <out dir>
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
meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_error_ppm'])
rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
rc = rc[rc.num_peaks > 0].copy()
rc['ht'] = (rc.ingest_lib == 'gnps') & (rc.instrument_type == 'ToF')
assert rc.ht.sum() > 20000, int(rc.ht.sum())   # 代理の印の行が読めているか (偵察 26,534 行)
n_train_rows = int(r.fold.astype(str).isin(list('01234')).sum())
H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'src'])
coco = set(pm.key[pm.src.isin([2, 3])])
g['coco'] = g.metric_key.isin(coco) | g.ik14_rdkit.isin(coco)
ht_g = set(rc.group_id[rc.ht])
out = {'note': '代理の印 = gnps かつ instrument_type == ToF (偵察で 96.2% が timsTOF Pro 2 と一致)。MassBank mFam は入らない。材料は f_wide.py (p133-g1) と同じ',
       'ht_rows_all': int(rc.ht.sum())}
# (4) 照合の前 (偵察と同じ: fold 0-4・NP >= 0.48)
f04 = g[g.fold.astype(str).isin(list('01234'))]
pre = f04[(f04.np_score >= 0.48) & f04.group_id.isin(ht_g)]
nl_all = rc.groupby('group_id').ingest_lib.nunique()
out['pre'] = {'fold04_np048_ht_structs': int(len(pre)), 'and_nlib_ge2': int((pre.group_id.map(nl_all).fillna(0) >= 2).sum()),
              'in_H': int(pre.metric_key.isin(H).sum()), 'in_MSG': int(pre.metric_key.isin(MSG).sum())}
tr = f04[~f04.metric_key.isin(H) & ~f04.metric_key.isin(MSG) & f04.group_id.isin(set(rc.group_id))].copy()
tr['nlib'] = tr.group_id.map(nl_all).fillna(0).astype(int)
B = tr[(tr.np_score >= 0.48)].copy()
mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
J = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet').assign(src=l) for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
FS = G.fps(B.normalized_smiles.astype(str).tolist())
def sibflag(ref):
    K = G.keys_of(ref)
    rk = set(v for v in K.values() if v)
    return B.metric_key.isin(rk) | (np.nan_to_num(G.maxsim(FS, G.fps(ref))) >= 0.85)
B['sib_panel'] = sibflag(list(mem.smiles.astype(str)) + list(jn.smiles.astype(str)))
B['sib_J'] = sibflag(list(J.smiles.astype(str)))
B['sib_Jnp'] = sibflag(list(J.smiles[J.src == 'j_np'].astype(str)))
B['ht'] = B.group_id.isin(ht_g)
Bh = B[B.ht]
out['after_H_MSG'] = {'ht_structs': int(len(Bh)), 'sib_panel': int(Bh.sib_panel.sum()), 'sib_J': int(Bh.sib_J.sum()),
                      'sib_Jnp': int(Bh.sib_Jnp.sum()), 'sib_any': int((Bh.sib_panel | Bh.sib_J).sum())}
S = B[~(B.sib_panel | B.sib_J)].copy()
assert len(S) == 12152, len(S)   # p133-g1 の材料と同じ
Sh = S[S.ht].copy()
assert len(Sh) > 0
# (1) 構造の性質
rs = rc[rc.group_id.isin(set(Sh.group_id))]
non_gnps = rs[rs.ingest_lib != 'gnps'].groupby('group_id').size()
gnps_nonht = rs[(rs.ingest_lib == 'gnps') & ~rs.ht].groupby('group_id').size()
Sh['other_lib'] = Sh.group_id.isin(non_gnps.index)
Sh['gnps_nonht'] = Sh.group_id.isin(gnps_nonht.index)
o1 = {'structs': int(len(Sh)), 'frac_of_material': round(len(Sh) / len(S), 4),
      'nlib_ge2': int((Sh.nlib >= 2).sum()), 'nlib_1': int((Sh.nlib == 1).sum()),
      'coco': int(Sh.coco.sum()), 'coco_nlib_ge2': int((Sh.coco & (Sh.nlib >= 2)).sum()), 'coco_nlib1': int((Sh.coco & (Sh.nlib == 1)).sum()),
      'other_lib (C1: gnps を全部隠しても参照が残る)': int(Sh.other_lib.sum()),
      'gnps_nonht_only (C1: gnps の印の無い行だけが参照)': int((~Sh.other_lib & Sh.gnps_nonht).sum()),
      'no_ref (C2 だけ)': int((~Sh.other_lib & ~Sh.gnps_nonht).sum()),
      'other_lib_coco': int((Sh.other_lib & Sh.coco).sum())}
# (2) 印の単位
hu = rs[rs.ht].copy()
hu['mh'] = hu.adduct == '[M+H]+'; hu['neg'] = hu.ionization_mode != 'positive'
u = hu.groupby('group_id').agg(mh=('mh', 'any'), neg=('neg', 'all'), n=('row', 'size'), anyneg=('neg', 'any')).reset_index()
u['ctx'] = np.where(u.mh, 0, np.where(u.neg, 1, 2))
o1['unit_ctx'] = {str(k): int(v) for k, v in u.ctx.value_counts().sort_index().items()}
o1['unit_has_neg'] = int(u.anyneg.sum())
o1['unit_rows_q'] = [float(x) for x in np.percentile(u.n, [50, 90, 99])]
bins = [-9, -1.5, -0.5, 0.48, 1.0, 1.5, 2.0, 9]
o1['np_bins (境 0.48・1.0・1.5・2.0)'] = {str(k): int(v) for k, v in pd.cut(Sh.np_score, bins).value_counts().sort_index().items() if v}
o1['np_q'] = [round(float(x), 3) for x in np.percentile(Sh.np_score, [10, 50, 90])]
o1['np_material_q'] = [round(float(x), 3) for x in np.percentile(S.np_score, [10, 50, 90])]
o1['ht_rows'] = int(len(hu)); o1['ht_rows_frac_of_train_fold04'] = round(len(hu) / n_train_rows, 5)
out['material'] = o1
# (3) 層ごとの試す問いの見込み (1 構造 1 単位 = 印の単位を先に選ぶ規則)
lay = {'C1_other_lib': int(Sh.other_lib.sum()), 'C1_incl_gnps_split': int((Sh.other_lib | Sh.gnps_nonht).sum()),
       'C2a_coco': int(Sh.coco.sum()), 'C2b_noncoco': int((~Sh.coco).sum())}
# 今の設計の天然物型の試す問い (論点 2 の見込み: C1 ~3,100・C2a ~4,550・C2b ~5,050) との比
lay['frac_vs_design'] = {'C1': round(lay['C1_other_lib'] / 3100, 3), 'C1_split': round(lay['C1_incl_gnps_split'] / 3100, 3),
                         'C2a': round(lay['C2a_coco'] / 4550, 3), 'C2b': round(lay['C2b_noncoco'] / 5050, 3)}
# 今の設計で選ばれるか: 2 library 以上は全部 HOLDX、1 library は COCONUT に居ない構造から ~3,300 を抜く
lay['in_design_nlib_ge2'] = int((Sh.nlib >= 2).sum())
lay['nlib1_noncoco'] = int(((Sh.nlib == 1) & ~Sh.coco).sum()); lay['nlib1_coco'] = int(((Sh.nlib == 1) & Sh.coco).sum())
out['layers'] = lay
# (5) 前駆体の誤差 (host の precursor_error_ppm、符号の規約は K13 (6))
def med(x):
    x = x[np.isfinite(x)]
    return {'n': int(len(x)), 'med': round(float(np.median(x)), 3) if len(x) else None,
            'abs_lt_0.05': round(float((np.abs(x) < 0.05).mean()), 4) if len(x) else None}
pe = {}
for nm, d in (('ht', hu), ('enveda180', rc[rc.ingest_lib == 'enveda-180']), ('np_examples', rc[rc.ingest_lib == 'enveda-np-examples']),
              ('gnps_qtof_other', rc[(rc.ingest_lib == 'gnps') & rc.instrument_type.isin(['qTof', 'qToF'])])):
    pos = d.ionization_mode == 'positive'
    pe[nm] = {'pos': med(d.precursor_error_ppm[pos].values.astype(float)), 'neg': med(d.precursor_error_ppm[~pos].values.astype(float))}
out['precursor_error_ppm_host'] = pe
# (6) 前駆体の誤差を i_ppm.py と同じ式で (構造の単同位体質量 − 前駆体から出した中性質量) / 中性質量 × 1e6、問いの単位の中央値
from casmi.pool import neutral_mass
mm = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'mono_mass']).drop_duplicates('group_id').set_index('group_id').mono_mass
pmz = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'precursor_mz']).set_index('row').precursor_mz
hu['pmz'] = pmz.reindex(hu.row).values
nm = neutral_mass(hu.pmz.values.astype(np.float64), hu.adduct.values)
hu['ppm'] = (mm.reindex(hu.group_id).values - nm) / nm * 1e6
um = hu.groupby('group_id').ppm.median().values
um = um[np.isfinite(um)]
out['ppm_own_units'] = {'n': int(len(um)), 'med': round(float(np.median(um)), 3), 'q05_q95': [round(float(x), 3) for x in np.percentile(um, [5, 95])],
                        'abs_lt_0.05': round(float((np.abs(um) < 0.05).mean()), 4), 'abs_ge_10': round(float((np.abs(um) >= 10).mean()), 4)}
# (7) 照合の前の 2 library 以上の内訳と、H の問いの印
pre2 = pre[pre.group_id.map(nl_all).fillna(0) >= 2]
out['pre']['nlib_ge2_in_H'] = int(pre2.metric_key.isin(H).sum()); out['pre']['nlib_ge2_in_MSG'] = int(pre2.metric_key.isin(MSG).sum())
out['pre']['nlib_ge2_not_H_MSG'] = int((~pre2.metric_key.isin(H) & ~pre2.metric_key.isin(MSG)).sum())
hq = pd.read_parquet(f'{PR}/p096/panels/h/test.parquet', columns=['molecule_id', 'spectrum_id', 'instrument_type'])
htrows = set(rc.row[rc.ht])
hq['ht'] = hq.spectrum_id.astype(np.int64).isin(htrows)
hm = hq.groupby('molecule_id').ht.agg(['any', 'all'])
out['H_queries'] = {'molecules': int(len(hm)), 'any_ht': int(hm['any'].sum()), 'all_ht': int(hm['all'].sum()),
                    'instrument_timsTOF_any': int(hq.assign(t=hq.instrument_type == 'timsTOF').groupby('molecule_id').t.any().sum()),
                    'H_structs_with_ht_rows': int(f04.metric_key.isin(H).sum() and g[g.metric_key.isin(H)].group_id.isin(ht_g).sum())}
# (8) 印の単位のうち、窓の内 (|ppm| < 10) の行を 1 本以上持つ単位 (印の行の外れは adduct の表記の +1.007 Da のずれが大半)
hu['inwin'] = np.abs(hu.ppm) < 10
w = hu.groupby('group_id').agg(inwin=('inwin', 'any'), mh_in=('mh', lambda s: bool((s & hu.loc[s.index, 'inwin']).any()))).reset_index()
w = w.merge(Sh[['group_id', 'coco', 'other_lib', 'gnps_nonht', 'nlib']], on='group_id')
out['inwin'] = {'rows_frac': round(float(hu.inwin.mean()), 4), 'units_any_inwin': int(w.inwin.sum()), 'units_mh_inwin': int(w.mh_in.sum()),
                'C1_inwin': int((w.inwin & (w.other_lib | w.gnps_nonht)).sum()), 'C2a_inwin': int((w.inwin & w.coco).sum()),
                'C2b_inwin': int((w.inwin & ~w.coco).sum()),
                'dDa_bins_out': {str(k): int(v) for k, v in pd.cut((hu.ppm * 1e-6 * nm)[~hu.inwin], [-50, -0.5, 0.5, 0.9, 1.1, 50]).value_counts().sort_index().items()}}
# (8b) 設計レビュー 5 巡目 R7: 窓の内の印の行の誤差 (mDa、極性ごと、印の行は全部正イオン) と、窓の外の行のずれの中央 (小数 4 桁) と adduct の対
hu['dDa'] = hu.ppm * 1e-6 * nm
ao = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'adduct_orig']).set_index('row').adduct_orig
hu['adduct_orig'] = ao.reindex(hu.row).values
iw = hu[hu.inwin]; ow = hu[~hu.inwin & np.isfinite(hu.dDa)]
pos = iw.ionization_mode == 'positive'
out['inwin']['mDa_median_pos_neg'] = [round(float(iw.dDa[pos].median() * 1e3), 3) if pos.any() else None,
                                      round(float(iw.dDa[~pos].median() * 1e3), 3) if (~pos).any() else None]
near1 = ow[(ow.dDa > 0.9) & (ow.dDa < 1.1)]
out['inwin']['out_rows_finite'] = int(len(ow)); out['inwin']['out_rows_nan'] = int((~hu.inwin & ~np.isfinite(hu.dDa)).sum())
out['inwin']['out_near1Da_n'] = int(len(near1))
out['inwin']['out_near1Da_median_Da'] = round(float(near1.dDa.median()), 5) if len(near1) else None
out['inwin']['out_near1Da_q10_q90_Da'] = [round(float(x), 5) for x in np.percentile(near1.dDa, [10, 90])] if len(near1) else None
out['inwin']['ref_proton_H_13C'] = [1.007276, 1.007825, 1.003355]
out['inwin']['out_near1Da_adduct_pairs_top'] = {f'{a} <- {b}': int(v) for (a, b), v in near1.groupby(['adduct', 'adduct_orig']).size().sort_values(ascending=False).head(8).items()}
out['inwin']['inwin_adduct_pairs_top'] = {f'{a} <- {b}': int(v) for (a, b), v in iw.groupby(['adduct', 'adduct_orig']).size().sort_values(ascending=False).head(6).items()}
# (9) H の印の分子の層 (COCONUT に居れば C2a の器、別の library を持てば h_c1 の材料)
ht_mol = set(hm.index[hm['all']])
ht_ = pd.read_parquet(f'{PR}/p096/panels/h/truth.parquet')
ht_ = ht_[ht_.molecule_id.isin(ht_mol)]
Hg = g[g.metric_key.isin(set(ht_.key))]
out['H_queries']['ht_coco'] = int(Hg.coco.sum()); out['H_queries']['ht_nlib_ge2'] = int((Hg.group_id.map(nl_all).fillna(0) >= 2).sum())
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(f'{OUT}/hidden_tims_counts.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
