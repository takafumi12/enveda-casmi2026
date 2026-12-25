"""HOLDX の数え直し 段 A (.venv、CPU 2): 4,091 の材料集合 S を作り直し (ahmed-training-code §5 と同じ定義)、
(1) H と同じ規則で問いの spectrum を引く (p096_panels の H 分岐: 行の最も多い ingest_lib、k は J-alt の k_target から seed 0)
(2) 9 lane (p114/member) ・J-np (= J-c1np の正解) と key 一致か Tc >= 0.85 (ECFP4 2048、p130_g0.fps と同じ) の旗
(3) J (J-alt・J-e180・J-np の 3,250 構造) と key 一致・Tc >= 0.85 の旗
出力 (scratchpad、git 外): S.parquet・queries.parquet
"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric
import p130_g0 as G
PR = os.path.join(ROOT, 'data/processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
assert metric.rdkit_version_ok()
g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'normalized_smiles'])
r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
rc = r[~r.label_conflict.fillna(False).astype(bool)]
g['nlib'] = g.group_id.map(rc.groupby('group_id').ingest_lib.nunique()).fillna(0).astype(int)
H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
tr = g[g.fold.astype(str).isin(list('01234'))]
S = tr[(tr.np_score >= 0.48) & (tr.nlib >= 2) & ~tr.metric_key.isin(H) & ~tr.metric_key.isin(MSG)].copy()
S = S.sort_values('group_id').reset_index(drop=True)
print('S', len(S), 'unique key', S.metric_key.nunique(), flush=True)
assert len(S) == 4091, len(S)
# 問いの spectrum (p096_panels の H 分岐の写し)
ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
rr = r[r.group_id.isin(S.group_id) & ~r.row.isin(ex)]
meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'instrument_type', 'ionization_mode'])
rr = rr.merge(meta, on='row'); rr = rr[rr.num_peaks > 0]
pan = pd.read_parquet(f'{SPLIT}/panels.parquet')
ks = pan[pan.panel == 'J-alt'].k_target.dropna().astype(int).clip(1, 16).values
rng = np.random.default_rng(0)
by = {k: d for k, d in rr.groupby('group_id')}
pick, qlib = [], {}
for gid in S.group_id:
    d = by.get(gid)
    if d is None or not len(d):
        continue
    lib = d.ingest_lib.value_counts().index[0]
    d2 = d[d.ingest_lib == lib]
    kk = int(min(len(d2), rng.choice(ks)))
    sel = d2.row.values[np.sort(rng.choice(len(d2), kk, replace=False))]
    pick += [(int(gid), int(x)) for x in sel]; qlib[gid] = lib
Q = pd.DataFrame(pick, columns=['group_id', 'row'])
S['qlib'] = S.group_id.map(qlib)
# 構造の行の性質 (全 library、label_conflict 除外の前の H と同じ rr)
S['any_mh'] = S.group_id.map(rr.assign(m=rr.adduct == '[M+H]+').groupby('group_id').m.any()).fillna(False)
S['any_tims'] = S.group_id.map(rr.assign(t=rr.instrument_type == 'timsTOF').groupby('group_id').t.any()).fillna(False)
qm = Q.merge(meta, on='row')
S['q_mh_any'] = S.group_id.map(qm.assign(m=qm.adduct == '[M+H]+').groupby('group_id').m.any()).fillna(False)
S['q_tims'] = S.group_id.map(qm.assign(t=qm.instrument_type == 'timsTOF').groupby('group_id').t.all()).fillna(False)
S['q_n'] = S.group_id.map(qm.groupby('group_id').size()).fillna(0).astype(int)
S['q_mh_frac'] = S.group_id.map(qm.assign(m=qm.adduct == '[M+H]+').groupby('group_id').m.mean())
# 兄弟の旗
mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
J = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet') for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
K = G.keys_of(list(mem.smiles.astype(str)) + list(jn.smiles.astype(str)) + list(J.smiles.astype(str)))
FS = G.fps(S.normalized_smiles.astype(str).tolist())
assert sum(f is None for f in FS) < 5
def flag(smis, name):
    keys = set(K[s] for s in smis if K.get(s))
    S[f'{name}_key'] = S.metric_key.isin(keys)
    mx = G.maxsim(FS, G.fps(list(smis)))
    S[f'{name}_tc'] = mx
    S[f'{name}_sib'] = S[f'{name}_key'] | (np.nan_to_num(mx) >= 0.85)
flag(mem.smiles.astype(str).tolist(), 'lane')
flag(jn.smiles.astype(str).tolist(), 'jc1np')
flag(J.smiles.astype(str).tolist(), 'J')
for ln in sorted(mem.lane.unique()):
    mx = G.maxsim(FS, G.fps(mem[mem.lane == ln].smiles.astype(str).tolist()))
    S[f'tc_{ln}'] = mx
S.to_parquet(f'{OUT}/S.parquet'); Q.to_parquet(f'{OUT}/queries.parquet')
print(json.dumps(dict(n=len(S), n_q=len(Q), lane_sib=int(S.lane_sib.sum()), jc1np_sib=int(S.jc1np_sib.sum()), J_sib=int(S.J_sib.sum()),
                      J_key=int(S.J_key.sum()), lane_key=int(S.lane_key.sum())), ensure_ascii=False), flush=True)
