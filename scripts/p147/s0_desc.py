"""PROP-147 段 0 の記述の数え (止めない): K-gen と B3m_n・B3m_e の分け方。
K-gen: δ の A の集合 (候補の表 p134/cands/h・p133/cands/hx) に engine 1 の生成の候補 (R_m の窓の pid < 0) の key が入るか。
       窓 = data/processed/p136/hfeat_m/h_up1_e1w (H、R_m、.venv_fwd) と p147/hfeat_m/hx_up1_e1w_smoke (hx の 6 問い)
B3m: R_m の模擬の群 (data/processed/p147/b_cnt/pcreach2_m.parquet) を構造の source と群の library で数える。source h (H の構造) の群に
     enveda-180 の library の群が在るか (在れば source だけで B3m_n に入れると enveda-180 が混ざる)
→ experiments/evidence/p147-s0/s0_desc.json
"""
import glob, json, os, pickle
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
res = dict(prop='PROP-147', id='p147-s0')
kg = {}
for lane, wd, cp in (('h', 'p136/hfeat_m/h_up1_e1w', 'p134/cands/h.parquet'), ('hx_smoke', 'p147/hfeat_m/hx_up1_e1w_smoke', 'p133/cands/hx.parquet')):
    C = pd.read_parquet(os.path.join(PR, cp), columns=['molecule_id', 'key']); C['molecule_id'] = C.molecule_id.astype(str)
    CK = C.groupby('molecule_id').key.apply(set).to_dict()
    n_q = n_gen = n_gen_in_A = n_win = n_win_in_A = q_with_gen_in_A = 0; nA = 0
    for f in sorted(glob.glob(os.path.join(PR, wd, 'c*of*.pkl'))):
        for q, r in pickle.load(open(f, 'rb'))['rec'].items():
            if q not in CK:
                continue
            A = CK[q]; pid = np.asarray(r['pid']); ks = np.asarray(r['key'])
            g = ks[pid < 0]; w = ks[pid >= 0]
            gi = int(np.isin(g, list(A)).sum())
            n_q += 1; n_gen += len(g); n_gen_in_A += gi; n_win += len(w); n_win_in_A += int(np.isin(w, list(A)).sum()); nA += len(A)
            q_with_gen_in_A += int(gi > 0)
    kg[lane] = dict(queries=n_q, A_rows=nA, e1_gen=n_gen, e1_gen_key_in_A=n_gen_in_A, q_with_gen_in_A=q_with_gen_in_A, e1_win=n_win, e1_win_key_in_A=n_win_in_A)
res['K-gen'] = kg
R = pd.read_parquet(os.path.join(PR, 'p147/b_cnt/pcreach2_m.parquet'))
Q = pd.read_parquet(os.path.join(PR, 'p136/tab_m/sim_m/queries.parquet'), columns=['sid', 'key', 'source'])
R['source'] = R.sid.map(dict(zip(Q.sid, Q.source)))
assert R.source.notna().all()
R['e180_lib'] = R.qlib.astype(str).str.contains('180|enveda', case=False)
res['B3m'] = dict(qlib=R.qlib.astype(str).value_counts().to_dict(),
                  groups_by_source_regime=R.groupby(['source', 'regime']).size().astype(int).unstack(fill_value=0).to_dict('index'),
                  e180_lib_groups_by_source=R[R.e180_lib].source.value_counts().to_dict(),
                  source_h_groups_by_qlib=R[R.source == 'h'].qlib.astype(str).value_counts().to_dict())
json.dump(res, open(os.path.join(ROOT, 'experiments/evidence/p147-s0/s0_desc.json'), 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(res, ensure_ascii=False, default=str)[:2500])
