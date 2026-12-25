"""HOLDX に enveda-180 (train の timsTOF) を足す改訂の数え (.venv、CPU 4、PROP-133 の起案の改訂、止める線にしない)。
材料 = split_v2 の fold 0-4・H 外・MSG 外で、enveda-180 の行を持つ構造。
  (1) NP_Score の分布 (enveda-180 の材料・np-examples 250・今の HOLDX の材料 (NP >= 0.48、非 enveda-180)) と閾値ごとの構造の数
  (2) 9 lane (E180 の 4 lane を含む)・J-c1np・J (J-alt・J-e180・J-np) の正解と key 一致か Tc >= 0.85 (ECFP4 2048) の兄弟
  (3) library の数 (enveda-180 だけ / 別の library もある = timsTOF の C1 の問いが作れる)・COCONUT に居るか
  (4) enveda-180 の問いの単位の ctx (0 = [M+H]+ あり・1 = 負イオンだけ・2 = その他)
  (5) 構造ごとに外すと上流の学習から抜ける train の spectrum の割合
  (6) NP_Score の bin で np-examples に寄せる重みの Kish の n_eff (重みの比の切り 10)
集計値だけを書く (構造ごとの表は書かない)。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/g_e180.py <repo root> <out dir>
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
n_e180_rows = int((r.fold.astype(str).isin(list('01234')) & (r.ingest_lib == 'enveda-180')).sum())
H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'src'])
coco = set(pm.key[pm.src.isin([2, 3])])
e180g = set(rc.group_id[rc.ingest_lib == 'enveda-180'])
tr = g[g.fold.astype(str).isin(list('01234')) & ~g.metric_key.isin(H) & ~g.metric_key.isin(MSG) & g.group_id.isin(e180g)].copy()
tr['coco'] = tr.metric_key.isin(coco) | tr.ik14_rdkit.isin(coco)
libs = rc[rc.group_id.isin(set(tr.group_id))].groupby('group_id').ingest_lib.agg(lambda s: tuple(sorted(set(s))))
tr['nlib'] = tr.group_id.map(libs.map(len)).fillna(0).astype(int)
tr['other_lib'] = tr.nlib >= 2   # enveda-180 の他に library がある = timsTOF の問いに別の library の参照を残せる
# 兄弟 (9 lane = E180 の 4 lane を含む・J-c1np・J)
mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
J = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet') for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
FS = G.fps(tr.normalized_smiles.astype(str).tolist())
def sib(ref):
    K = G.keys_of(ref)
    rk = set(v for v in K.values() if v)
    key_eq = tr.metric_key.isin(rk) | tr.ik14_rdkit.isin(rk)
    tc = np.nan_to_num(G.maxsim(FS, G.fps(ref)))
    return key_eq, tc
e180_lanes = mem[mem.lane.isin(['e180_400', 'rest_0', 'rest_1', 'rest_2'])]
k_e, tc_e = sib(list(e180_lanes.smiles.astype(str)))
k_p, tc_p = sib(list(mem.smiles.astype(str)) + list(jn.smiles.astype(str)))
k_j, tc_j = sib(list(J.smiles.astype(str)))
tr['key_e180lane'] = k_e; tr['tc_e180lane'] = tc_e
tr['sib_panel'] = k_p | (tc_p >= 0.85); tr['sib_J'] = k_j | (tc_j >= 0.85)
tr['sibx'] = tr.sib_panel | tr.sib_J
tr['fp_none'] = [f is None for f in FS]
# 問いの単位 (enveda-180 の library だけ。C1 の問いの spectrum になる単位)
rb = rc[rc.group_id.isin(set(tr.group_id)) & (rc.ingest_lib == 'enveda-180')].copy()
rb['mh'] = rb.adduct == '[M+H]+'; rb['neg'] = rb.ionization_mode != 'positive'
u = rb.groupby('group_id').agg(mh=('mh', 'any'), neg=('neg', 'all'), n=('row', 'size')).reset_index()
u['ctx'] = np.where(u.mh, 0, np.where(u.neg, 1, 2))
tr = tr.merge(u[['group_id', 'ctx', 'n']], on='group_id', how='left')
nrow = rc[rc.fold.astype(str).isin(list('01234'))].groupby('group_id').size()
add_dist = rb.adduct.value_counts(normalize=True).head(8).round(4).to_dict()
# NP_Score の分布
npx = g[g.group_id.isin(set(rc.group_id[rc.ingest_lib == 'enveda-np-examples']))].np_score.dropna().values
qs = [1, 10, 25, 50, 75, 90, 99]
out = {'n_train_rows_fold04': n_train_rows, 'n_e180_rows_fold04': n_e180_rows, 'e180_rows_frac_of_train': n_e180_rows / n_train_rows,
       'n_e180_structs_material': int(len(tr)), 'fp_none': int(tr.fp_none.sum()),
       'np_score_q': {'q': qs, 'e180_material': [float(x) for x in np.nanpercentile(tr.np_score, qs)],
                      'np_examples': [float(x) for x in np.percentile(npx, qs)]},
       'e180_lane_key_eq': int(tr.key_e180lane.sum()), 'e180_lane_tc_q': [float(x) for x in np.percentile(tr.tc_e180lane, [50, 90, 99, 99.9])],
       'e180_adduct_frac': add_dist,
       'note': '材料 = fold 0-4・H 外・MSG 外で enveda-180 の行を持つ構造。兄弟 = key 一致か Tc >= 0.85。ctx は enveda-180 の行だけで決める'}
TH = [None, -1.0, -0.7, -0.5, -0.3, 0.0, 0.3, 0.48]
bins = np.array([-np.inf, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, np.inf])
pnp = np.histogram(npx, bins)[0] / len(npx)
for th in TH:
    S = tr if th is None else tr[tr.np_score >= th]
    Sx = S[~S.sibx]
    o = {'structs': int(len(S)), 'sib_panel': int(S.sib_panel.sum()), 'sib_J': int(S.sib_J.sum()), 'after_sib': int(len(Sx)),
         'other_lib': int(Sx.other_lib.sum()), 'other_lib_coco': int((Sx.other_lib & Sx.coco).sum()),
         'coco': int(Sx.coco.sum()), 'ctx': {str(k): int(v) for k, v in Sx.ctx.value_counts().sort_index().items()},
         'other_lib_ctx': {str(k): int(v) for k, v in Sx[Sx.other_lib].ctx.value_counts().sort_index().items()},
         'train_rows': int(nrow.reindex(Sx.group_id).fillna(0).sum())}
    o['train_rows_frac'] = o['train_rows'] / n_train_rows
    o['rows_per_struct_q'] = [float(x) for x in np.percentile(nrow.reindex(Sx.group_id).fillna(0), [50, 90, 99])] if len(Sx) else []
    if len(Sx):
        h = np.histogram(Sx.np_score.values, bins)[0]; pe = h / h.sum()
        o['np_bin_e180'] = [round(float(x), 4) for x in pe]
        # np-examples の bin 構成に寄せる重み (bin に e180 が居ないと重みが置けない = 被覆の外の質量)
        o['np_examples_mass_outside_e180_support'] = float(pnp[h == 0].sum())
        w = np.where(h > 0, pnp / np.maximum(pe, 1e-12), 0.0)
        wi = w[np.digitize(Sx.np_score.values, bins[1:-1])]
        wi = wi[wi > 0]
        if len(wi):
            wi = np.minimum(wi, 10 * np.median(wi))
            o['n_eff_np_weight_cap10'] = float(wi.sum() ** 2 / (wi ** 2).sum())
            o['n_eff_frac'] = o['n_eff_np_weight_cap10'] / len(Sx)
    out['all' if th is None else f'np{th:+.2f}'] = o
out['np_bins'] = [float(b) for b in bins[1:-1]]
out['np_bin_np_examples'] = [round(float(x), 4) for x in pnp]
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(f'{OUT}/e180_counts.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
