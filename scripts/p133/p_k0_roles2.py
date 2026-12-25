"""PROP-133 段 0 K0 (.venv): 構造の台帳 roles_v1 から roles_v2 を作る (論点 11 (i)、FC1 の C2b を HOLDX の印の C2b で厚くする。F1 の pool の残り 71 のうち roles_v1 で HOLDX (sim・struct) の 70 を移す)。

手順 (PROP-133 §2.1 の K0):
  1. roles_alloc.allocate を F4 (roles_v1 の取り分け) と F1 (FC1 の pool を全部取る案) で回し、F4 が roles_work/assign.parquet と一致すること、
     F1 の FC1 の C2b (fc1_pool の C2b、elig・L は同じ関数) が F4 の 33 を含むことを確かめ、差の 71 構造を確定する
  2. 71 構造のうち roles_v1 で sim (HOLDX)・holdout = struct の物 (外す行と key が変わらない) を sim → final (layer0 C2b、source fc1_ht) に移す。
     upstream に居る物 (前段 up1 がその行を学んだ) は移さず理由を記録する
  3. 同じ塊 (Graph.touch = 塊と直接の近傍) か ECFP4 の Tc ≥ 0.85 で 71 構造に触れる sim の構造に旗 q_excl = 'fc1_sib' (学習の問いから外す)
  4. excl_keys・spectra・learned は roles_v1 をそのまま写す (sha で一致を確かめる)。EV1 (dev) の集合も同じ
  5. roles_tables の K1 の対ごとの空を v2 で数え直す (FC1 と sim (旗の無い物)・EV1・守り・使った構造の塊が触れない、71 の e1_learned・MSG・used が 0)
出力: data/processed/splits/roles_v2/{structs,excl_keys,spectra,learned}.parquet・meta.json (git 外、凍結。既存なら止まる、--check で作り直して sha を比べる)
      experiments/evidence/p133-roles2/roles2.json (集計だけ。FC1 の key の一覧は roles_v2 にだけ置き、evidence には sha だけ)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p133/p_k0_roles2.py [--check]
"""
import argparse, hashlib, json, os, shutil, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'p134')); sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from roles import PR, WK, log   # noqa: E402  (PR は main の data の実体)
import roles_alloc as RA          # noqa: E402

RV1 = os.path.join(PR, 'splits/roles_v1'); RV2 = os.path.join(PR, 'splits/roles_v2')
EVD = os.path.join(ROOT, 'experiments/evidence/p133-roles2')
TABS = ('structs', 'excl_keys', 'spectra', 'learned')
N_POOL_LEFT, N_FC1_V1 = 71, 712   # F1 の C2b 104 − F4 の 33。うち roles_v1 で sim・struct の物だけを移す (前段が学んだ upstream の構造は移せない)


def sha_df(d):
    """roles_tables.sha_df と同じ式"""
    return hashlib.sha256(pd.util.hash_pandas_object(d.reset_index(drop=True), index=False).values.tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    meta1 = json.load(open(os.path.join(RV1, 'meta.json')))
    V1 = {k: pd.read_parquet(os.path.join(RV1, f'{k}.parquet')) for k in TABS}
    for k in TABS:
        assert sha_df(V1[k]) == meta1['table_sha'][k], f'roles_v1 の {k} の sha が meta と違う'
    S1 = V1['structs']
    # ---------------- 1. 取り分けの再現 (roles_alloc.main と同じ入力)
    nodes = pd.read_parquet(os.path.join(WK, 'node_smiles.parquet'))
    N0 = pd.read_parquet(os.path.join(WK, 'nodes.parquet'))
    E = np.load(os.path.join(WK, 'edges.npy'))
    R95 = pd.read_parquet(os.path.join(WK, 'r95.parquet'))
    MS = pd.read_parquet(os.path.join(WK, 'msg.parquet'))
    MSGH = {p: set(d.group_id[d.hit_tv]) for p, d in MS.groupby('pool')}
    Gr = RA.Graph(nodes, E)
    N = N0[N0.group_id >= 0].drop_duplicates('group_id').reset_index(drop=True)
    JA = RA.jalt_usable()
    A4, st4 = RA.allocate(N, Gr, R95, MSGH, JA, variant='F4')
    A1, st1 = RA.allocate(N, Gr, R95, MSGH, JA, variant='F1')
    asg = pd.read_parquet(os.path.join(WK, 'assign.parquet'))
    D4 = pd.DataFrame([dict(group_id=g, **v) for g, v in A4.items()])
    cols = ['group_id', 'role', 'holdout', 'layer', 'source']
    x = asg[cols].sort_values('group_id').reset_index(drop=True); y = D4[cols].sort_values('group_id').reset_index(drop=True)
    ident_assign = bool(x.astype(str).equals(y.astype(str)))
    assert ident_assign, 'F4 の再現が roles_work/assign.parquet と違う'
    c2b4 = {g for g, v in A4.items() if v['role'] == 'final' and v['layer'] == 'C2b'}
    c2b1 = {g for g, v in A1.items() if v['role'] == 'final' and v['layer'] == 'C2b'}
    assert len(c2b4) == 33 and c2b4 <= c2b1, (len(c2b4), len(c2b4 - c2b1))
    assert st1['fc1_pool'].get('C2b') == len(c2b1) == st4['fc1_pool'].get('C2b'), (st1['fc1_pool'], st4['fc1_pool'], len(c2b1))
    # F1 と F4 の FC1 の C1・C2a は同じ (F4 は C2b だけを crc で 1/4 に絞った)
    for L in ('C1', 'C2a'):
        assert {g for g, v in A1.items() if v['role'] == 'final' and v['layer'] == L} == \
               {g for g, v in A4.items() if v['role'] == 'final' and v['layer'] == L}, L
    left = sorted(c2b1 - c2b4)
    assert len(left) == N_POOL_LEFT, len(left)
    # ---------------- 2. roles_v1 での 71 の居場所。sim・struct (HOLDX、行と key は既に全部外してある) だけを移す。
    # upstream に居る物は前段 up1 がその行を学んだので FC1 の C2b (前段の学習の行 0) にできない (移すと up1 の excl が変わる)
    s1i = S1.set_index('group_id')
    wl = s1i.loc[left]
    where_v1 = wl.groupby(['role', 'holdout', 'source']).size().astype(int).reset_index().values.tolist()
    okm = (wl.role == 'sim') & (wl.holdout == 'struct')
    assert set(wl.role[~okm]) <= {'upstream'}, where_v1
    mv = sorted(wl.index[okm]); N_MOVE = len(mv); N_FC1_V2 = N_FC1_V1 + N_MOVE
    # 移せない物の理由: F4 の FC1・EV1 の塊と直接の近傍か (HOLDX の holdx_blocked)
    att0 = N0[N0.group_id >= 0].drop_duplicates('group_id').set_index('group_id')
    def _mk(gids):
        mm = np.zeros(Gr.n, bool); mm[att0.node.reindex(list(gids)).dropna().astype(int).values] = True; return mm
    m_f4 = _mk([g for g, v in A4.items() if v['role'] == 'final']); m_dev = _mk([g for g, v in A4.items() if v['role'] == 'dev'])
    not_moved = [dict(role_v1=str(wl.role[g]), touch_fc1_f4=bool(Gr.touch(att0.unit[g], m_f4)), touch_ev1=bool(Gr.touch(att0.unit[g], m_dev)),
                      learn_rows=int(((V1['spectra'].group_id == g) & (V1['spectra'].excl == '')).sum())) for g in wl.index[~okm]]
    w = wl.loc[mv]
    sp = V1['spectra']
    rows_mv = sp[sp.group_id.isin(mv)]
    assert (rows_mv.excl == 'struct').all(), rows_mv.excl.value_counts().to_dict()
    ek = set(V1['excl_keys'].key)
    assert set(w.key.dropna()) <= ek
    assert int(w.e1_learned.fillna(True).sum()) == 0 and int(w.in_msg_tv.fillna(True).sum()) == 0
    assert int(w.used_sets.fillna('').ne('').sum()) == 0
    assert (w.ht_win == True).all()   # FC1 は窓の内の印 (ht_win) の構造だけ
    S2 = S1.copy()
    m = S2.group_id.isin(mv)
    S2.loc[m, 'role'] = 'final'; S2.loc[m, 'holdout'] = 'struct'; S2.loc[m, 'layer0'] = 'C2b'; S2.loc[m, 'source'] = 'fc1_ht'
    S2['moved_v2'] = m
    # ---------------- 3. 71 の兄弟 (sim の構造) に旗
    att = N0[N0.group_id >= 0].drop_duplicates('group_id').set_index('group_id')
    nd = att.node
    def mark(gids):
        mm = np.zeros(Gr.n, bool); mm[nd.reindex(list(gids)).dropna().astype(int).values] = True; return mm
    mmv = mark(mv)
    sim = S2[S2.role == 'sim']
    tch_unit = {u: Gr.touch(u, mmv) for u in sim.cluster.dropna().unique()}
    sib_touch = sim.cluster.map(tch_unit).fillna(False).astype(bool)
    import casmi.roles as CR
    from rdkit import DataStructs
    ref = CR._fps(S2.smiles_orig[m].tolist())
    simf = CR._fps(sim.smiles_orig.tolist())
    tcmax = np.array([max(DataStructs.BulkTanimotoSimilarity(f, ref)) for f in simf])
    sib_tc = tcmax >= CR.TC_SIB
    flag = sib_touch.values | sib_tc
    S2['q_excl'] = ''
    S2.loc[sim.index[flag], 'q_excl'] = 'fc1_sib'
    sib = sim[flag]
    sib_tab = dict(n=int(flag.sum()), by_touch=int(sib_touch.sum()), by_tc=int(sib_tc.sum()), tc_only=int((sib_tc & ~sib_touch.values).sum()),
                   by_source_holdout=sib.groupby(['source', 'holdout']).size().astype(int).reset_index().values.tolist(),
                   sim_no_cluster=int(sim.cluster.isna().sum()))
    assert int((sib.source == 'h').sum()) == 0, 'H の構造が 71 の兄弟 (FC1 の elig と矛盾)'
    # ---------------- 4. 同じでなければならない物
    S2 = S2[list(S1.columns) + ['moved_v2', 'q_excl']]
    dev1 = set(S1.group_id[S1.role == 'dev']); dev2 = set(S2.group_id[S2.role == 'dev'])
    assert dev1 == dev2
    fin2 = S2[S2.role == 'final']
    assert len(fin2) == N_FC1_V2 and int((S1.role == 'final').sum()) == N_FC1_V1
    assert set(S1.group_id[S1.role == 'final']) <= set(fin2.group_id)
    lay = fin2.layer0.value_counts().astype(int).to_dict()
    assert lay == {'C1': 556, 'C2a': 123, 'C2b': 33 + N_MOVE}, lay
    # ---------------- 5. K1 の対ごとの空 (roles_tables と同じ Graph の式)
    used = np.zeros(Gr.n, bool); used[N0.node[N0.used].values] = True
    guard = np.zeros(Gr.n, bool); guard[N0.node[N0.used_sets.str.contains('MM2-A|MB32|E180', regex=True)].values] = True
    dev = S2[S2.role == 'dev']; simu = S2[(S2.role == 'sim') & (S2.q_excl == '')]
    msimu, mdev = mark(simu.group_id), mark(dev.group_id)
    def viol(D_, mk):
        return int(sum(Gr.touch(u, mk) for u in D_.cluster.dropna().unique()))
    K1 = dict(pair_ev1_sim=viol(dev, mark(S2.group_id[S2.role == 'sim'])), pair_ev1_guard=viol(dev, guard),
              pair_fc1_simunflagged_ev1_guard_used=viol(fin2, msimu | mdev | guard | used),
              pair_moved_ev1=viol(S2[m], mdev), moved_no_cluster=int(S2.cluster[m].isna().sum()),
              fc1_e1_learned=int(fin2.e1_learned.sum()), fc1_c2_in_msg_tv=int(fin2.in_msg_tv[fin2.layer0 != 'C1'].fillna(True).sum()),
              fc1_used=int(fin2.used_sets.fillna('').ne('').sum()))
    assert all(v == 0 for v in K1.values()), K1
    # FC1 の C2 は上流に行が残らない (K2 の FC1.C2b)
    lr = sp[sp.excl == ''].groupby('group_id').size()
    K1['fc1_c2_groups_with_learn_rows'] = int(fin2.group_id[fin2.layer0 != 'C1'].isin(lr.index).sum())
    assert K1['fc1_c2_groups_with_learn_rows'] == 0
    # ---------------- 6. 封印の器を v2 に向けた予行 (正式の負の assert は ROLES_VERSION を替えて rebase した後)
    tabs2 = dict(structs=S2, excl_keys=V1['excl_keys'], spectra=V1['spectra'], learned=V1['learned'])
    shas = {k: sha_df(v) for k, v in tabs2.items()}
    same = {k: shas[k] == meta1['table_sha'][k] for k in ('excl_keys', 'spectra', 'learned')}
    assert all(same.values()), same
    fc1_sha = hashlib.sha256('\n'.join(sorted(fin2.key.astype(str))).encode()).hexdigest()
    meta2 = dict(version='roles_v2', rule='p133-roles2 (PROP-133 論点 11 (i)、p134-rule の改訂の記録)', base='roles_v1',
                 base_table_sha=meta1['table_sha'], table_sha=shas, fc1_key_list_sha256=fc1_sha, n_fc1=int(len(fin2)),
                 n_moved_sim_to_final=N_MOVE, n_q_excl_fc1_sib=int(flag.sum()),
                 unchanged=['excl_keys', 'spectra', 'learned', 'EV1 (role dev)'])
    if a.check:
        old = json.load(open(os.path.join(RV2, 'meta.json')))
        ok = old['table_sha'] == shas and old['fc1_key_list_sha256'] == fc1_sha
        log('rebuild sha same:', ok); assert ok, (old['table_sha'], shas)
        return
    assert not os.path.exists(RV2), 'roles_v2 は凍結済み (作り直しは --check で比べる)'
    TMP = RV2 + '.tmp'   # 予行の assert を通してから RV2 へ rename (落ちたら凍結の場所に何も残さない)
    shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
    for k, v in tabs2.items():
        v.to_parquet(os.path.join(TMP, f'{k}.parquet'), index=False)
    json.dump(meta2, open(os.path.join(TMP, 'meta.json'), 'w'), indent=1, ensure_ascii=False)
    # 予行: casmi.roles を v2 の表に向けて負の assert を当てる (正式は ROLES_VERSION の切り替えの後に k0_neg)
    CR.RV = __import__('pathlib').Path(TMP)
    for f in (CR._structs, CR.final_keys, CR.final_clusters, CR._all_structs, CR._sealed_fps, CR.final_struct_keys):
        f.cache_clear()
    pre = {}
    pre['final_keys'] = len(CR.final_keys())
    try:
        CR.assert_sealed_queries(S2.key[m].tolist(), where='k0 preflight')
        pre['moved_sealed_error'] = False
    except CR.SealedError:
        pre['moved_sealed_error'] = True
    simk = S2[(S2.role == 'sim') & (S2.q_excl == '') & (S2.source != 'h')]
    try:
        CR.assert_sealed_queries(simk.key.dropna().tolist(), where='k0 preflight HOLDX (旗なし)')
        pre['holdx_unflagged_pass'] = True
    except CR.SealedError as e:
        pre['holdx_unflagged_pass'] = str(e)
    learn_rows = sp.row[sp.excl == ''].to_numpy()
    CR.assert_upstream_sealed(rows=learn_rows, where='k0 preflight up1 の学習の行 (train − excl)')
    pre['upstream_rows_pass'] = int(len(learn_rows))
    assert pre['final_keys'] == N_FC1_V2 and pre['moved_sealed_error'] is True and pre['holdx_unflagged_pass'] is True, pre
    os.rename(TMP, RV2)
    # ---------------- evidence (集計だけ)
    hx2 = S2[(S2.role == 'sim') & (S2.source != 'h')]
    out = dict(meta=meta2, identity=dict(f4_equals_assign=ident_assign, fc1_pool=st1['fc1_pool'], f4_c2b=len(c2b4), f1_c2b=len(c2b1)),
               moved=dict(n=N_MOVE, pool_left=N_POOL_LEFT, where_v1=where_v1, not_moved=not_moved, nlib=w.nlib.value_counts().astype(int).to_dict(),
                          e1_sib=int(w.e1_sib.fillna(False).sum()), in_pubchem=int((w.in_pubchem == True).sum()),
                          n_clusters=int(w.cluster.nunique()), np_score_median=round(float(w.np_score.median()), 3)),
               siblings=sib_tab, K1=K1, preflight=pre, fc1_layers=lay,
               roles={f'{ro}|{ho}': int(v) for (ro, ho), v in S2.groupby(['role', 'holdout']).size().items()},
               holdx_after=dict(n=int(len(hx2)), n_q_usable=int((hx2.q_excl == '').sum()),
                                by_source_holdout=hx2.groupby(['source', 'holdout']).size().astype(int).reset_index().values.tolist()))
    os.makedirs(EVD, exist_ok=True)
    json.dump(out, open(os.path.join(EVD, 'roles2.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    log('written', json.dumps(dict(moved=out['moved'], siblings=sib_tab, K1=K1, preflight=pre), ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
