"""HOLDX の数え直し 段 C (.venv): S (groups.parquet の行) を group_id で一意にし、段 B の結果と兄弟の旗を合わせて各段の数を出す (集計値だけ)。"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]
PR = os.path.join(ROOT, 'data/processed')
S = pd.read_parquet(f'{OUT}/S.parquet'); B = pd.read_parquet(f'{OUT}/b_holdx.parquet'); B['group_id'] = B.mid.astype(int)
tcc = [c for c in S.columns if c.startswith('tc_') or c.endswith('_tc')]
agg = {c: 'any' for c in S.columns if c.endswith('_sib') or c.endswith('_key')}
agg.update({c: 'max' for c in tcc})
agg.update(dict(metric_key='first', fold='first', qlib='first', any_mh='first', any_tims='first', q_mh_any='first', q_tims='first',
                q_n='first', q_mh_frac='first', nlib='first'))
U = S.groupby('group_id').agg(agg).reset_index()
U = U.merge(B, on='group_id', how='left', validate='1:1')
assert U.n_cand.notna().all()
U['task'] = U.n_cand > 0; U['kept'] = U.n_noncopy > 0
U['cl'] = U.kept & ~U.lane_sib & ~U.jc1np_sib
pn = pd.read_parquet(f'{PR}/splits/split_v2/panels.parquet')
tiso = set(pn[pn.panel == 'T-iso'].group_id)
U['tiso'] = U.group_id.isin(tiso)
o = {}
o['s5_rows'] = int(len(S)); o['groups'] = int(len(U)); o['metric_keys'] = int(U.metric_key.nunique())
o['other_lib_any'] = int((U.n_other_lib > 0).sum()); o['other_lib_mode'] = int((U.n_other_lib_mode > 0).sum())
o['task'] = int(U.task.sum()); o['kept_r95'] = int(U.kept.sum())
k = U[U.kept]
o['lane_sib_in_kept'] = int(k.lane_sib.sum()); o['lane_key_in_kept'] = int(k.lane_key.sum()); o['jc1np_sib_in_kept'] = int(k.jc1np_sib.sum())
o['lane_or_jc1np_in_kept'] = int((k.lane_sib | k.jc1np_sib).sum())
o['lane_sib_by_lane_tc085_in_kept'] = {c[3:]: int((k[c] >= 0.85).sum()) for c in tcc if c.startswith('tc_')}
c = U[U.cl]
o['clean'] = int(len(c)); o['clean_keys'] = int(c.metric_key.nunique())
o['J_key_in_clean'] = int(c.J_key.sum()); o['J_tc085_in_clean'] = int(c.J_sib.sum()); o['J_tc07_in_clean'] = int((c.J_tc >= 0.7).sum())
o['J_tc_median_clean'] = float(c.J_tc.median())
o['tiso_in_clean'] = int(c.tiso.sum())
o['clean_any_mh'] = float(c.any_mh.mean()); o['clean_q_mh_any'] = float(c.q_mh_any.mean()); o['clean_q_mh_frac_mean'] = float(c.q_mh_frac.mean())
o['clean_any_tims'] = float(c.any_tims.mean()); o['clean_q_tims'] = float(c.q_tims.mean())
o['clean_qlib_top'] = c.qlib.value_counts().head(8).astype(int).to_dict()
o['clean_noncopy_refs_q'] = [float(x) for x in np.percentile(c.n_noncopy, [10, 25, 50, 75, 90])]
o['clean_nc_libs_ge2'] = int((c.nc_libs >= 2).sum())
o['clean_truthlib_q'] = [float(x) for x in np.nanpercentile(c.truth_lib_max_nc, [25, 50, 75])]
o['clean_q_n_median'] = float(c.q_n.median())
o['clean_fold'] = c.fold.astype(str).value_counts().sort_index().astype(int).to_dict()
o['lost_copy_q_tims'] = float(U[U.task & ~U.kept].q_tims.mean())
o['task_q_tims'] = float(U[U.task].q_tims.mean())
print(json.dumps(o, ensure_ascii=False, indent=1))
json.dump(o, open(f'{OUT}/c_counts.json', 'w'), ensure_ascii=False, indent=1)
