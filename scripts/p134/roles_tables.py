"""PROP-134 段 0 (.venv): roles_alloc.py の取り分け (roles_work/assign.parquet) から台帳 roles_v1 の表を書き、K1〜K3 と交差の行数を数える。
出力: data/processed/splits/roles_v1/{structs,excl_keys,spectra,learned}.parquet・meta.json (git 外、既存なら止まる。--force で作り直して sha を比べる)
      experiments/evidence/p134-roles/tables.json (集計だけ。FC1 は key の一覧の sha だけ)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/roles_tables.py [--check]
  --check: 表を書かずに作り直し、既存の meta.json の sha と一致するかだけを見る (K1 の「作り直しで sha が同じ」)
"""
import hashlib, json, os, sys, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from roles import PR, SPLIT, WK, RV, EV, ROOT, log

POOL_OF = {('final', 'fc1_ht'): 'fc1', ('dev', 'np_examples'): 'npex', ('dev', 'dev_np_c1'): 'ev1'}


def sha_df(d):
    return hashlib.sha256(pd.util.hash_pandas_object(d.reset_index(drop=True), index=False).values.tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    import roles_alloc as RA
    D = pd.read_parquet(os.path.join(WK, 'assign.parquet'))
    N0 = pd.read_parquet(os.path.join(WK, 'nodes.parquet'))
    R95 = pd.read_parquet(os.path.join(WK, 'r95.parquet'))
    us = pd.read_parquet(os.path.join(PR, 'p134/audit/usage.parquet'))
    g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'metric_key', 'normalized_smiles', 'np_score', 'fold'])
    gk = g.groupby('group_id').metric_key.agg(lambda x: sorted(set(x.dropna())))
    g1 = g.drop_duplicates('group_id').set_index('group_id')
    # ---------------- structs
    S = pd.DataFrame({'group_id': g1.index.values, 'key': g1.metric_key.values, 'smiles_orig': g1.normalized_smiles.values,
                      'np_score': g1.np_score.values, 'fold': g1.fold.astype(str).values})
    att = N0[N0.group_id >= 0].drop_duplicates('group_id').set_index('group_id')
    for c in ('unit', 'comp', 'comp_size', 'coco', 'in_pubchem', 'in_msg', 'in_msg_tv', 'ht', 'ht_win', 'used_sets', 'e1_learned', 'e1_sib', 'nlib'):
        S[c] = att[c].reindex(S.group_id).values
    S = S.rename(columns={'unit': 'cluster', 'coco': 'in_coco'})
    import p116_r0 as R
    pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key'])
    S['in_pool'] = S.key.isin(set(pm.key))
    A = D.set_index('group_id')
    S['role'] = A.role.reindex(S.group_id).fillna('upstream').values
    S['holdout'] = A.holdout.reindex(S.group_id).fillna('none').values
    S['layer0'] = A.layer.reindex(S.group_id).values
    S['source'] = A.source.reindex(S.group_id).values
    # H は練習問題・構造ごと (今のまま)
    H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
    hm = S.key.isin(H)
    assert (S.role[hm] == 'upstream').all()
    S.loc[hm, 'role'] = 'sim'; S.loc[hm, 'holdout'] = 'struct'; S.loc[hm, 'source'] = 'h'
    S.loc[S.role == 'upstream', 'source'] = 'upstream'
    assert S.group_id.is_unique
    # ---------------- 外す key
    guard_ext = set(us.key[us['in_E180'] | us['in_MB32'] | us['in_MB116']])
    mm2a = set(us.key[us['in_MM2-A']])
    st = S[S.holdout == 'struct']
    xk = set(k for gid in st.group_id for k in gk.get(gid, [])) | set(st.key.dropna())
    EK = pd.DataFrame({'key': sorted(xk | guard_ext)})
    EK['why'] = np.where(EK.key.isin(xk), 'holdout_struct', 'guard_external')
    qg = S[S.holdout == 'query']
    qkeys = set(k for gid in qg.group_id for k in gk.get(gid, []))
    K1 = {}
    K1['mm2a_keys_in_excl'] = len(mm2a & set(EK.key)); K1['query_keys_in_excl'] = len(qkeys & set(EK.key))
    assert K1['query_keys_in_excl'] == 0, K1
    assert K1['mm2a_keys_in_excl'] == 0, K1
    # ---------------- spectra
    r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'ingest_lib'])
    tm = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz'])
    assert (tm.row.values == np.arange(len(tm))).all()
    r = r.sort_values('row').reset_index(drop=True)
    assert (r.row.values == tm.row.values).all()
    sp = pd.DataFrame({'row': r.row.values, 'group_id': r.group_id.values, 'library': r.ingest_lib.values, 'instrument_type': tm.instrument_type.values})
    sp['tims'] = (sp.library == 'gnps') & (sp.instrument_type == 'ToF')
    sp['meas'] = pd.factorize(pd.MultiIndex.from_frame(pd.DataFrame({'a': tm.adduct.astype(str), 'm': tm.ionization_mode.astype(str),
                               'i': tm.instrument_type.astype(str), 'p': np.round(tm.precursor_mz.values.astype(float), 2)})))[0]
    # 構造ごと: 構造の key のどれかが外す key に入る group の行は全部
    gx = set(gid for gid, ks in gk.items() if set(ks) & xk)
    sp['excl'] = np.where(sp.group_id.isin(gx), 'struct', '')
    sp['q_unit'] = pd.array([pd.NA] * len(sp), dtype='Int64'); sp['copy_grp'] = pd.array([pd.NA] * len(sp), dtype='Int64')
    rq = qg.assign(pool=[POOL_OF.get((ro, so), 'holdx') for ro, so in zip(qg.role, qg.source)])
    rr = R95.merge(rq[['group_id', 'pool']], on=['group_id', 'pool'], validate='1:1')
    assert len(rr) == len(rq), (len(rr), len(rq))
    assert ((rr.n_nc_other + rr.n_nc_same) > 0).all()
    qrow = np.concatenate([np.asarray(x, np.int64) for x in rr.qrows]); qgid = np.repeat(rr.group_id.values, rr.qrows.map(len))
    crow = np.concatenate([np.asarray(x, np.int64) for x in rr.copy_rows]) if len(rr) else np.zeros(0, np.int64)
    cgid = np.repeat(rr.group_id.values, rr.copy_rows.map(len))
    assert (sp.excl.values[qrow] == '').all() and (sp.excl.values[crow] == '').all()
    ex = sp.excl.values.copy(); ex[qrow] = 'query'; ex[crow] = np.where(ex[crow] == 'query', 'query', 'copy'); sp['excl'] = ex
    sp.loc[qrow, 'q_unit'] = qgid; sp.loc[qrow, 'copy_grp'] = qgid; sp.loc[crow, 'copy_grp'] = cgid
    # 写しの行と問いの行は同じ構造の行 (他の構造の行を外していない)
    assert (sp.group_id.values[qrow] == qgid).all()
    K1['copy_rows_other_group'] = int((sp.group_id.values[crow] != cgid).sum())
    # MM2-A (守り、C1 のマス): 問いの spectrum の train の写し (p110 の mm2_spec の best_row で max_cos >= 0.95) を copy に
    ms = pd.read_parquet(f'{PR}/p110/mm2_spec.parquet', columns=['ri', 'metric_key', 'best_row', 'max_cos', 'in_train'])
    te = pd.read_parquet(f'{PR}/p110/panels/mm2a/test.parquet', columns=['spectrum_id', 'molecule_id'])
    m2 = ms[(90_000_000 + ms.ri.astype('int64')).isin(set(te.spectrum_id.astype('int64')))]  # p110_panel: spectrum_id = 90,000,000 + ri
    K1['mm2a_query_matched'] = [int(len(m2)), int(len(te))]
    cp = m2[(m2.max_cos >= 0.95) & m2.best_row.notna()].best_row.astype(np.int64).values
    cp = cp[sp.excl.values[cp] == '']
    sp.loc[cp, 'excl'] = 'copy'
    K1['mm2a_copy_rows'] = int(len(cp))
    assert K1['mm2a_query_matched'][0] == len(te), K1['mm2a_query_matched']
    # ---------------- K1
    # 1 構造に役割 1 つ (structs は group で一意)・構造ごとの行が上流に 0
    K1['struct_rows_left'] = int(((sp.excl == '') & sp.group_id.isin(set(st.group_id))).sum()); assert K1['struct_rows_left'] == 0
    keep_keys = set(k for gid in set(sp.group_id[sp.excl == '']) for k in gk.get(gid, []))
    K1['excl_keys_in_learn_rows'] = len(keep_keys & set(EK.key)); assert K1['excl_keys_in_learn_rows'] == 0
    # 問いだけ: 問いと写しが 0、写しでない別の行が上流に >= 1
    left = sp[(sp.excl == '') & sp.group_id.isin(set(qg.group_id))].groupby('group_id').size()
    K1['query_groups_no_left_rows'] = int((~qg.group_id.isin(left.index)).sum()); assert K1['query_groups_no_left_rows'] == 0
    # 対ごとの空 (塊と直接の近傍): roles_alloc の Graph で
    nodes = pd.read_parquet(os.path.join(WK, 'node_smiles.parquet')); E = np.load(os.path.join(WK, 'edges.npy'))
    Gr = RA.Graph(nodes, E)
    nd = att.node
    def mark(gids):
        m = np.zeros(Gr.n, bool); m[nd.reindex(list(gids)).dropna().astype(int).values] = True; return m
    used = np.zeros(Gr.n, bool); used[N0.node[N0.used].values] = True
    guard = np.zeros(Gr.n, bool); guard[N0.node[N0.used_sets.str.contains('MM2-A|MB32|E180', regex=True)].values] = True
    dev = S[S.role == 'dev']; fin = S[S.role == 'final']; sim = S[S.role == 'sim']
    msim, mdev, mfin = mark(sim.group_id), mark(dev.group_id), mark(fin.group_id)
    def viol(D_, m):
        return int(sum(Gr.touch(u, m) for u in D_.cluster.dropna().unique()))
    K1['pair_ev1_sim'] = viol(dev, msim); K1['pair_ev1_guard'] = viol(dev, guard)
    K1['pair_fc1_sim_ev1_guard_used'] = viol(fin, msim | mdev | guard | used)
    assert K1['pair_ev1_sim'] == 0 and K1['pair_ev1_guard'] == 0 and K1['pair_fc1_sim_ev1_guard_used'] == 0, K1
    K1['ev1_fc1_e1_learned'] = int(S.e1_learned[S.role.isin(['dev', 'final'])].sum()); assert K1['ev1_fc1_e1_learned'] == 0
    c2 = S[S.role.isin(['dev', 'final']) & S.layer0.isin(['C2a', 'C2b'])]
    # GL/ICE の学習 = MSG 1.5 の train ∪ val (p130-g0 の J-alt の usable と同じ定義)。MSG の test の fold だけに居る構造は数を記す
    K1['c2_in_msg_trainval'] = int(c2.in_msg_tv.fillna(True).sum()); assert K1['c2_in_msg_trainval'] == 0
    K1['c2_in_msg_any_fold'] = c2[c2.in_msg.fillna(True)].source.value_counts().astype(int).to_dict()
    K1['fc1_used'] = int(fin.used_sets.fillna('').ne('').sum()); assert K1['fc1_used'] == 0
    # ---------------- K2 (処理 × 部品の学習の状態、構造の単位)
    lr = sp[sp.excl == ''].groupby('group_id').size()
    K2 = {}
    for nm, d in (('EV1', dev), ('FC1', fin)):
        for L in ('C1', 'C2a', 'C2b'):
            x = d[d.layer0 == L]
            K2[f'{nm}.{L}'] = dict(n=int(len(x)), groups_with_learn_rows=int(x.group_id.isin(lr.index).sum()),
                                   learn_rows_median=float(lr.reindex(x.group_id).fillna(0).median()) if len(x) else None,
                                   e1_key=int(x.e1_learned.sum()), msg_struct=int(x.in_msg.fillna(False).sum()))
            if L != 'C1':
                assert K2[f'{nm}.{L}']['groups_with_learn_rows'] == 0, (nm, L)
            elif len(x):
                assert K2[f'{nm}.{L}']['groups_with_learn_rows'] == len(x), (nm, L)
    # ---------------- K3 (test への近さ、記述)
    meta = tm.set_index('row')
    def ctx(rows):
        ad = meta.adduct.reindex(rows).astype(str); md = meta.ionization_mode.reindex(rows).astype(str)
        return dict(mh=round(float((ad == '[M+H]+').mean()), 3), neg=round(float((md == 'negative').mean()), 3)) if len(rows) else None
    K3 = {}
    for (ro, L, so), d in S[S.role.isin(['dev', 'final', 'sim']) & S.source.ne('h')].groupby(['role', 'layer0', 'source'], dropna=False):
        x = dict(n=int(len(d)), ht=round(float(d.ht.fillna(False).mean()), 3), np_med=round(float(d.np_score.median()), 3),
                 in_msg=round(float(d.in_msg.fillna(False).mean()), 3), coco=round(float(d.in_coco.fillna(False).mean()), 3))
        q = rr[rr.group_id.isin(d.group_id)]
        if len(q):
            qr = np.concatenate([np.asarray(z, np.int64) for z in q.qrows])
            x['q_ctx'] = ctx(qr)
            ref = (q.n_nc_other + q.n_nc_same).values
            x['noncopy_refs_q'] = [float(v) for v in np.percentile(ref, [10, 50, 90])]
            x['refs_le10'] = round(float((ref <= 10).mean()), 3)
        K3[f'{ro}|{L}|{so}'] = x
    # ---------------- 交差の行数 (E = EV1 ∪ FC1 で外す行、P = 練習問題の行)
    nrow = len(sp)
    ev_g = set(S.group_id[S.role.isin(['dev', 'final'])]); pr_g = set(S.group_id[S.role == 'sim'])
    exm = sp.excl != ''
    Ef = float((exm & sp.group_id.isin(ev_g)).sum() / nrow); Pf = float((exm & sp.group_id.isin(pr_g)).sum() / nrow)
    xfit = dict(E=round(Ef, 4), P=round(Pf, 4), up1_learn=round(1 - float(exm.sum()) / nrow, 4), K2_learn=round(1 - Ef - Pf / 2, 4),
                excl_rows=sp.excl.value_counts().astype(int).to_dict())
    # ---------------- learned (部品 × 版)
    rule_sha = hashlib.sha256((sha_df(sp[['row', 'excl']]) + sha_df(EK)).encode()).hexdigest()[:16]
    t9 = pd.read_parquet(os.path.join(PR, 'p134/audit/train9c_structs.parquet'))
    LN = pd.DataFrame([
        dict(part=p_, version='up1', pop_sha=rule_sha, rule='train − spectra.excl (行) / 正例・decoy・負例・pool・親・found から excl_keys')
        for p_ in ('Q_up1_s7_single', 'Q_up1_s7_merged', 'Q_up1_s17_single', 'Q_up1_s17_merged', 'D_up1', 'fn_up1')] + [
        dict(part='H_prime_up1', version='up1', pop_sha=sha_df(S[S.source == 'h'][['group_id']]), rule='H の問いの 5 割りの OOF、特徴は up1'),
        dict(part='delta_up1', version='up1', pop_sha=sha_df(S[S.source == 'h'][['group_id']]), rule='H の問い (正解が A の集合)、δ の規則'),
        dict(part='e1_9c_prime', version='p112', pop_sha=sha_df(t9[['key']]), rule='学び直さない (H 1,640・J-e180 1,500・MM2-B 1,180)'),
        dict(part='GL_ICE', version='MSG1.5', pop_sha='MassSpecGym1.5 train∪val', rule='学び直さない')])
    # ---------------- 書き出し
    tabs = dict(structs=S, excl_keys=EK, spectra=sp, learned=LN)
    shas = {k: sha_df(v) for k, v in tabs.items()}
    fc1_sha = hashlib.sha256('\n'.join(sorted(fin.key.astype(str))).encode()).hexdigest()
    meta_j = dict(version='roles_v1', rule='p134-rule', table_sha=shas, fc1_key_list_sha256=fc1_sha, n_fc1=int(len(fin)))
    os.makedirs(RV, exist_ok=True)
    if a.check:
        old = json.load(open(os.path.join(RV, 'meta.json')))
        same = old['table_sha'] == shas and old['fc1_key_list_sha256'] == fc1_sha
        log('rebuild sha same:', same); assert same, (old['table_sha'], shas)
        return
    assert not os.path.exists(os.path.join(RV, 'meta.json')), 'roles_v1 は凍結済み (作り直しは --check で比べる)'
    for k, v in tabs.items():
        v.to_parquet(os.path.join(RV, f'{k}.parquet'), index=False)
    json.dump(meta_j, open(os.path.join(RV, 'meta.json'), 'w'), indent=1)
    out = dict(meta=meta_j, K1=K1, K2=K2, K3=K3, xfit=xfit,
               roles={f'{ro}|{ho}': int(v) for (ro, ho), v in S.groupby(['role', 'holdout']).size().items()},
               excl_keys=EK.why.value_counts().astype(int).to_dict())
    json.dump(out, open(os.path.join(EV, 'tables.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    log('written', json.dumps(dict(K1=K1, xfit=xfit), default=str))


if __name__ == '__main__':
    main()
