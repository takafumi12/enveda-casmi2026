"""PROP-147 段 3 (§2.5): lane rm (R_m の模擬の群、表 data/processed/p147/rm/feat_r/rm.parquet の 10,989 問い) を C の学習の行にする (.venv・CPU)。

  --stage hprime : §2.1 の H′ の行 (scripts/p147/hprime_fold.py の rm 版)。rm の A の頭 (a_out) は全部の H で学んだ T 組の点なので、
                   H′ の学習の問いの構造と key・roles の塊・ECFP4 Tc ≥ 0.85 で当たる rm の分子の A_a を、兄弟を学んでいない H′ の点に替える
                   (1 つの割りだけの兄弟 → 割り k の H′、複数 → 兄弟の塊を外して学び直し、4 seed・木の数は T 組の n_a)。集合 (A_a_inB) は替えない。
                   identity: (1) 割り k の H′ を H の割り k に当てた点 = p134/a_out/h.parquet (|差| < 1e-6) (2) 保存の rm の a_out から
                   A_a_rank を作り直すと一致、表の A_a = a_out の A_a、A_a_gap の式が表と一致
                   → data/processed/p147/fit_b/hprime_fold_rm.parquet、experiments/evidence/p147-s3/hprime_fold_rm.json
  --stage rows   : 学習の行の表 (hx の hx_rows.parquet と同じ列) → data/processed/p147/fit_b/rm_rows.parquet、evidence p147-s3/rm_rows.json
                   使う問い = y_mk (候補の metric key ∈ 正解の SMILES の metric key) の行が在る ∧ e1_ok の行が在る (p133 fit_arms の hx と同じ規則)。
                   grp = e の側 (addenda の B3m_e_side: 群の構造の source が holdx_e180 か問いの library が enveda-180 = qlib 0)。
                   wq = 種類 (kind) ごとの ctx の重み (p133 fit_arms.ctx_w、u_k4.weights と目標 ctx_target、CAP 10)。種類ごとなので腕に依らない。
                   sib0〜4 = C の H の割り k の正解の構造と key・塊・Tc ≥ 0.85 で当たる rm の分子 (fit_b.stage_sib と同じ式)。f = −1 (検証に入れない)
  --stage e1w    : 段 2 の形 (B2) の列 stk の源: rm の窓 (p147/rm/hfeat_m/rm_up1_e1w) に B の割りの OOF の ranker_m_b{k} (k = 正解の key の
                   b_split の割り) を当てた e1_raw → data/processed/p147/e1w_b/rm_w.parquet (列 bfold)。W1′ (配線): 同じ経路で全部の ranker_m を
                   当てた点が、表の e1_raw (tab_r_rm の窓の列) と同じ並び・同じ欠け
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/rm_rows.py --stage ...
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
for p in (os.path.join(SC, 'p134'), os.path.join(SC, 'p133'), os.path.join(SC, 'p136'), SC, HERE, os.path.join(ROOT, 'src')):
    sys.path.insert(0, p)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
RM = os.path.join(PR, 'p147/rm')
OUTB = os.path.join(PR, 'p147/fit_b')
EV3 = os.path.join(ROOT, 'experiments/evidence/p147-s3')
P133T = os.path.join(PR, 'p133/fit/train.parquet')
HPF_RM = os.path.join(OUTB, 'hprime_fold_rm.parquet')
RMROWS = os.path.join(OUTB, 'rm_rows.parquet')
RMK = ('rmc1n', 'rmc1e', 'rmc2an', 'rmc2bn', 'rmc2be')
KIND_LAYER = {'rmc1n': 'C1', 'rmc1e': 'C1', 'rmc2an': 'C2a', 'rmc2bn': 'C2b', 'rmc2be': 'C2b'}
T0 = time.time()


def log(*a):
    print(f'[p147 rm_rows {time.time() - T0:.0f}s]', *a, flush=True)


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rm_meta():
    Mt = pd.read_parquet(os.path.join(RM, 'panel/meta.parquet'))
    Mt['molecule_id'] = Mt.molecule_id.astype(str)
    tr = pd.read_parquet(os.path.join(RM, 'panel/truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    assert tr.molecule_id.is_unique and (tr.set_index('molecule_id').key.reindex(Mt.molecule_id).values == Mt.key.values).all(), 'truth と meta の key'
    Mt['smiles'] = Mt.molecule_id.map(dict(zip(tr.molecule_id, tr.smiles)))
    assert set(Mt.kind) == set(RMK) and (Mt.layer == Mt.kind.map(KIND_LAYER)).all()
    e = (Mt.source == 'holdx_e180') | (Mt.qlib == 0)
    assert (e.values == Mt.kind.str.endswith('e').values).all(), ('e の側の規則と kind の末尾が違う', int((e.values != Mt.kind.str.endswith('e').values).sum()))
    Mt['grp'] = e.astype(int)
    return Mt


# ---------------------------------------------------------------- H′ の兄弟の差し替え (hprime_fold.py の rm 版)
def stage_hprime():
    import lightgbm as lgb
    from rdkit import DataStructs
    from casmi import metric, roles as RO
    import hprime as HP
    import hprime_fold as HPF
    assert metric.rdkit_version_ok()
    M, S, P134 = HP.M, HP.S, HP.P134
    HP.set_dirs({'h': os.path.join(P134, 'feat117'), 'h_c1': os.path.join(P134, 'feat117_hc1raw'),
                 'ev1': os.path.join(P134, 'feat117'), 'rm': (os.path.join(RM, 'feat117'), 'rm')})
    HP.prefill_lay()
    te = pd.read_parquet(os.path.join(RM, 'panel/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    S._LAY['rm'] = S.lay_from_test(te)
    S.H3_UP1 = True
    Q, rep = S.h_queries()
    ref = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-feat/hprime.json')))
    NA = {int(k): int(v) for k, v in ref['n_a'].items()}
    res = dict(prop='PROP-147', id='p147-s3 H′ の兄弟の差し替え (rm)', n_a=NA, queries=rep)
    fq, _ = M.folds(Q)
    Q = Q.assign(fold=fq)
    Qu = Q[Q.use].copy(); Qu['molecule_id'] = Qu.molecule_id.astype(str)
    tr_h = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet')); tr_h['molecule_id'] = tr_h.molecule_id.astype(str)
    tk, ts = dict(zip(tr_h.molecule_id, tr_h.key)), dict(zip(tr_h.molecule_id, tr_h.smiles))
    Qu['key'] = Qu.molecule_id.map(tk)
    TT = pd.read_parquet(P133T, columns=['molecule_id', 'kind', 'f'])
    fh = TT[TT.kind == 'H'].assign(molecule_id=lambda d: d.molecule_id.astype(str)).groupby('molecule_id').f.first()
    qf = dict(zip(Q.molecule_id.astype(str), Q.fold))
    assert sum(qf.get(m, -9) != f for m, f in fh.items()) == 0, 'C の H の割りと H′ の割りが違う'
    R = RO
    st = R._all_structs(); cl_of = dict(zip(st.key, st.cluster))
    Mt = rm_meta()
    F = pd.read_parquet(os.path.join(RM, 'feat_r/rm.parquet'), columns=['molecule_id', 'key', 'A_a', 'A_a_rank', 'A_a_gap', 'y'])
    F['molecule_id'] = F.molecule_id.astype(str)
    mt = Mt[Mt.molecule_id.isin(set(F.molecule_id))]
    ux = mt.drop_duplicates('key')
    fx = R._fps(ux.smiles.astype(str).tolist())
    fq_fp = R._fps([ts[m] for m in Qu.molecule_id])
    qkey, qcl, qcid = Qu.key.values, np.array([cl_of.get(k) for k in Qu.key]), Qu.cid.values
    qcl_set = {}
    for c, cid in zip(qcl, qcid):
        if isinstance(c, str):
            qcl_set.setdefault(c, set()).add(cid)
    key2idx = {}
    for i, k in enumerate(qkey):
        key2idx.setdefault(k, []).append(i)
    hit_cid = {}
    for key, f in zip(ux.key, fx):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, fq_fp))
        idx = set(np.flatnonzero(sims >= R.TC_SIB)) | set(key2idx.get(key, []))
        cids = {qcid[i] for i in idx}
        c = cl_of.get(key)
        if isinstance(c, str):
            cids |= qcl_set.get(c, set())
        if cids:
            hit_cid[key] = cids
    cid_fold = dict(zip(Q.cid, Q.fold))
    mkey = dict(zip(mt.molecule_id, mt.key))
    sib_cid = {m: hit_cid[k] for m, k in mkey.items() if k in hit_cid}
    sib_f = {m: tuple(sorted({int(cid_fold[c]) for c in cs})) for m, cs in sib_cid.items()}
    res['sib_hprime'] = dict(n_mols=len(sib_f), n_structs=len({mkey[m] for m in sib_f}), n_rm_mols=len(mkey),
                             n_by_nfold={str(n): int(sum(len(v) == n for v in sib_f.values())) for n in range(1, 6)},
                             by_kind=mt[mt.molecule_id.isin(set(sib_f))].kind.value_counts().to_dict())
    log('兄弟 (H′ の問い)', res['sib_hprime'])
    groups = {}
    for m, fs in sib_f.items():
        groups.setdefault(fs if len(fs) == 1 else ('x',) + fs, []).append(m)

    def fit4(Qk):
        Xk, _ = M.train_table(Qk)
        trn = Xk[~Xk.valid]
        bs = {}
        for sd in M.SEEDS4:
            p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
            bst = lgb.train(p, lgb.Dataset(trn[M.FEATS], trn.y.astype(int), weight=trn['w']), num_boost_round=NA[sd])
            assert bst.current_iteration() == NA[sd]
            bs[sd] = bst
        return bs, int(len(trn)), set(trn.molecule_id.astype(str))

    def pred4(bs, X):
        return np.mean([bs[sd].predict(X[M.FEATS]) for sd in M.SEEDS4], 0).astype(np.float32)
    TH, _ = HP.load('h')
    aoh = pd.read_parquet(os.path.join(P134, 'a_out/h.parquet'))
    assert (aoh.key.values == TH.key.values).all()
    THr, _ = HP.load('rm')
    THr['molecule_id'] = THr.molecule_id.astype(str)
    newA = np.full(len(THr), np.nan, np.float32)
    res['models'] = {}
    for g, mols in sorted(groups.items(), key=lambda x: str(x[0])):
        if g[0] != 'x':
            Qk, evq = M.fold_Q(Q, g[0]); excl = set(evq.cid)
        else:
            excl = set().union(*[sib_cid[m] for m in mols])
            Qk = Q[~Q.cid.isin(excl)].copy(); _, es = M.folds(Qk); Qk['valid'] = es
        bs, ntr, trm = fit4(Qk)
        leak = sum(bool(sib_cid[m] & set(Qu[Qu.molecule_id.isin(trm)].cid)) for m in mols)
        assert leak == 0, ('兄弟の塊が学習に残った', g, leak)
        info = dict(n_mols=len(mols), n_excl_cid=len(excl), n_train_rows=ntr)
        if g[0] != 'x':
            rk = np.where(TH.molecule_id.astype(str).isin(set(evq.molecule_id.astype(str))).values)[0]
            info['ident_h_oof_max_abs'] = float(np.max(np.abs(pred4(bs, TH.iloc[rk]) - aoh.A_a.values[rk])))
            assert info['ident_h_oof_max_abs'] < 1e-6, ('identity (1)', g, info)
        rx = np.where(THr.molecule_id.isin(set(mols)).values)[0]
        newA[rx] = pred4(bs, THr.iloc[rx])
        res['models'][str(g)] = info
        log('模型', g, info)
    # ---- 列の作り直し (identity (2) を先に)
    aor = pd.read_parquet(os.path.join(RM, 'a_out/rm.parquet')); aor['molecule_id'] = aor.molecule_id.astype(str)
    assert (aor.key.values == THr.key.values).all() and (aor.molecule_id.values == THr.molecule_id.values).all()
    br = M.bnd(THr)
    assert (HP.ranks(aor.A_a.values, br) == aor.A_a_rank.values).all(), 'identity (2): A_a_rank の式'
    h = F.merge(aor[['molecule_id', 'key', 'A_a', 'A_a_rank']].rename(columns={'A_a': 'A0', 'A_a_rank': 'R0'}),
                on=['molecule_id', 'key'], how='left', validate='1:1')
    assert h.A0.notna().all() and np.allclose(h.A0.values, h.A_a.values, atol=1e-7, rtol=0) and (h.R0.values == h.A_a_rank.values).all(), \
        'identity (2): 表の rm の行 ≠ a_out'
    gap0 = h.A_a - h.groupby('molecule_id').A_a.transform('max')
    res['ident_gap_max_abs'] = float(np.max(np.abs(gap0.values - h.A_a_gap.values)))
    assert res['ident_gap_max_abs'] < 1e-6, ('identity (2): A_a_gap の式', res['ident_gap_max_abs'])
    rep_m = set(sib_f)
    a2 = aor.copy()
    msk = a2.molecule_id.isin(rep_m).values
    assert not np.isnan(newA[msk]).any() and np.isnan(newA[~msk]).all()
    a2.loc[msk, 'A_a'] = newA[msk]
    a2['A_a_rank'] = HP.ranks(a2.A_a.values, br)
    a2['inB_new'] = a2.A_a_rank.values <= a2.n_B.values
    o = h[h.molecule_id.isin(rep_m)][['molecule_id', 'key', 'A_a']].rename(columns={'A_a': 'A_a_old'}).merge(
        a2[['molecule_id', 'key', 'A_a', 'A_a_rank', 'inB_new']], on=['molecule_id', 'key'], how='left', validate='1:1')
    o['A_a_gap'] = (o.A_a - o.groupby('molecule_id').A_a.transform('max')).astype(np.float32)
    sub = a2[msk]
    res['set_change'] = dict(n_mols=len(rep_m), rows_in_set=int(len(o)), rows_leave=int((~o.inB_new).sum()),
                             rows_enter=int((sub.inB_new & ~aor.A_a_inB[msk]).sum()))
    log('集合の出入り (記述、集合は替えない)', res['set_change'])
    os.makedirs(OUTB, exist_ok=True)
    assert not os.path.exists(HPF_RM), HPF_RM
    o[['molecule_id', 'key', 'A_a', 'A_a_rank', 'A_a_gap', 'inB_new', 'A_a_old']].to_parquet(HPF_RM, index=False)
    pos = h[h.y.astype(bool)][['molecule_id', 'key', 'A_a']].copy()
    pos['layer'] = pos.molecule_id.map(dict(zip(Mt.molecule_id, Mt.layer)))
    pos = pos.merge(o[['molecule_id', 'key', 'A_a']].rename(columns={'A_a': 'A_new'}), on=['molecule_id', 'key'], how='left')
    pos['A_new'] = pos.A_new.fillna(pos.A_a)
    res['smd'] = {'before': HPF.smd_tab(pos, 'A_a', rep_m), 'after': HPF.smd_tab(pos, 'A_new', rep_m)}
    for k, v in res['smd'].items():
        log('SMD', k, {l: (x['n_sib'], None if x['smd'] is None else round(x['smd'], 3)) for l, x in v.items()})
    res['out'] = os.path.relpath(HPF_RM, PR); res['sha'] = sha(HPF_RM); res['secs'] = round(time.time() - T0, 1)
    os.makedirs(EV3, exist_ok=True)
    json.dump(res, open(os.path.join(EV3, 'hprime_fold_rm.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('done hprime')


# ---------------------------------------------------------------- 学習の行の表
def mkey_sets(pairs):
    from multiprocessing import Pool
    from casmi import metric
    cp = os.path.join(PR, 'p147/fit_b/rm_truth_mkey_cache.pkl')
    cache = pickle.load(open(cp, 'rb')) if os.path.exists(cp) else {}
    todo = sorted({s for _, s in pairs if s not in cache})
    if todo:
        with Pool(int(os.environ.get('CASMI_MAX_WORKERS', 8))) as pool:
            cache.update(dict(zip(todo, pool.map(metric.metric_key, todo, chunksize=50))))
        pickle.dump(cache, open(cp, 'wb'))
    out = {}
    for m, s in pairs:
        assert cache[s], ('正解の SMILES に metric key が付かない', m, s)
        out.setdefault(m, set()).add(cache[s])
    return out


def stage_rows():
    import fit_arms as FAR
    import u_k4
    from rdkit import DataStructs
    from casmi import metric, roles as RO
    assert metric.rdkit_version_ok()
    Mt = rm_meta()
    F = pd.read_parquet(os.path.join(RM, 'feat_r/rm.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    res = dict(prop='PROP-147', id='p147-s3 rm の学習の行', table_rows=int(len(F)), table_q=int(F.molecule_id.nunique()))
    # ---- H′ の兄弟の差し替え
    hp = pd.read_parquet(HPF_RM)
    j = F[['molecule_id', 'key']].merge(hp[['molecule_id', 'key', 'A_a', 'A_a_rank', 'A_a_gap']], on=['molecule_id', 'key'], how='left', validate='1:1')
    msk = j.A_a.notna().values
    assert int(msk.sum()) == len(hp), ('H′ の差し替えの行が表と合わない', int(msk.sum()), len(hp))
    for c in ('A_a', 'A_a_rank', 'A_a_gap'):
        F.loc[msk, c] = j.loc[msk, c].values.astype(F[c].dtype)
    res['hprime_fold'] = dict(rows=int(msk.sum()), mols=int(F.molecule_id[msk].nunique()), sha=sha(HPF_RM))
    # ---- 問いの列
    te = pd.read_parquet(os.path.join(RM, 'panel/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    te['molecule_id'] = te.molecule_id.astype(str)
    C = u_k4.ctx_tab(te)
    Mt = Mt.merge(C[['molecule_id', 'ctx_q']], on='molecule_id', how='left', validate='1:1')
    assert Mt.ctx_q.notna().all()
    st = RO._all_structs(); cl_of = dict(zip(st.key, st.cluster))
    Mt['cluster'] = [cl_of.get(k) if isinstance(cl_of.get(k), str) else f'k{k}' for k in Mt.key]
    res['cluster_missing_structs'] = int(sum(not isinstance(cl_of.get(k), str) for k in set(Mt.key)))
    F = F.merge(Mt[['molecule_id', 'kind', 'layer', 'grp', 'group_id', 'cluster', 'ctx_q']], on='molecule_id', how='left', validate='many_to_one')
    assert F.kind.notna().all()
    TS = mkey_sets(list(zip(Mt.molecule_id, Mt.smiles.astype(str))))
    F['y_mk'] = [isinstance(k, str) and k in TS[m] for m, k in zip(F.molecule_id.values, F.mkey.values)]
    F['qid'] = 'rm:' + F.molecule_id
    qq = F.groupby('qid').agg(pos=('y_mk', 'any'), pos_old=('y', 'any'), e1=('e1_ok', 'any'), kind=('kind', 'first'))
    use = qq.pos & qq.e1
    res['usable'] = {k: int(v) for k, v in qq[use].kind.value_counts().items()}
    res['not_usable'] = {k: dict(no_truth_row=int((~g.pos).sum()), no_e1=int((g.pos & ~g.e1).sum()), n=int(len(g))) for k, g in qq.groupby('kind')}
    res['pos_old_ne_mk'] = dict(old_only=int((qq.pos_old & ~qq.pos).sum()), mk_only=int((qq.pos & ~qq.pos_old).sum()))
    res['rows_y_ne_ymk'] = int((F.y.values.astype(bool) != F.y_mk.values).sum())
    log('usable', res['usable'], res['not_usable'])
    F = F[F.qid.isin(set(qq.index[use]))].reset_index(drop=True)
    F['lane'] = 'rm'; F['f'] = -1; F['r3'] = False
    F['e1__mass_ppm_r3'] = F.e1__mass_ppm; F['e1__mass_ppm_rank_r3'] = F.e1__mass_ppm_rank
    # ---- wq (種類ごとの ctx の重み、p133 fit_arms.ctx_w と同じ関数)
    uq = F.drop_duplicates('qid')
    wq = {}
    for k, g in uq.groupby('kind'):
        u_k4.CAP = 10.0
        ww, _, _ = u_k4.weights(g.ctx_q.values.astype(int), FAR.CTX_T)
        wq.update(dict(zip(g.qid, ww)))
    F['wq'] = F.qid.map(wq).astype(float)
    assert F.wq.notna().all() and (F.wq > 0).all()
    res['wq_by_kind'] = {k: dict(mean=round(float(g.wq.mean()), 4), min=round(float(g.wq.min()), 4), max=round(float(g.wq.max()), 4))
                         for k, g in F.drop_duplicates('qid').groupby('kind')}
    # ---- 兄弟 (C の H の割り、fit_b.stage_sib と同じ式)
    import fit_b as FB
    tr = FB.h_truth_by_fold()
    fh = RO._fps(tr.smiles.astype(str).tolist())
    um = Mt[Mt.molecule_id.isin(set(F.molecule_id))]
    ux = um.drop_duplicates('key'); fx = RO._fps(ux.smiles.astype(str).tolist())
    res['sib'] = {}
    for k in range(5):
        hk = tr[tr.f == k]
        ks, cs = set(hk.key), {c for c in (cl_of.get(x) for x in hk.key) if isinstance(c, str)}
        ref = [fh[i] for i in np.flatnonzero(tr.f.values == k)]
        bad = {key for key, f in zip(ux.key, fx) if key in ks or cl_of.get(key) in cs or max(DataStructs.BulkTanimotoSimilarity(f, ref), default=0.0) >= RO.TC_SIB}
        sm = set(um.molecule_id[um.key.isin(bad) | um.cluster.isin(cs)])
        F[f'sib{k}'] = F.molecule_id.isin(sm).values
        res['sib'][k] = dict(structs=len(bad), mols=len(sm), q_by_kind=F[F[f'sib{k}']].drop_duplicates('qid').kind.value_counts().to_dict())
        log('sib', k, res['sib'][k])
    # ---- 列を hx の行の表と揃える
    Hc = list(pd.read_parquet(os.path.join(OUTB, 'hx_rows.parquet')).columns)
    miss = [c for c in Hc if c not in F.columns]
    assert not miss, miss
    keep = Hc + ['wq'] + [f'sib{k}' for k in range(5)]
    F = F[keep]
    v = {c: float(np.nanvar(F[c].values.astype(float))) for c in ('e1__C', 'e1__H', 'e1__N', 'e1__O', 'e1__S') if c in F.columns}
    res['el_var'] = v
    res['n_rows'] = int(len(F)); res['n_q'] = int(F.qid.nunique())
    res['by_kind_q'] = F.drop_duplicates('qid').kind.value_counts().to_dict()
    assert not os.path.exists(RMROWS), RMROWS
    F.to_parquet(RMROWS, index=False)
    res['sha'] = sha(RMROWS)
    json.dump(res, open(os.path.join(EV3, 'rm_rows.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    log('done rows', res['by_kind_q'], res['n_rows'])


# ---------------------------------------------------------------- stk の源 (rm の窓に ranker_m_b)
def stage_e1w():
    import e1_up1 as E
    import e1_up1_m as M1
    import e1w_b as EW
    import p111_score as SC
    pop = SC.pop_v1()
    b = pd.read_parquet(EW.SPLIT); fk = dict(zip(b.key, b.fold.astype(int)))
    tr = pd.read_parquet(os.path.join(RM, 'panel/truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    fold = {m: fk[k] for m, k in zip(tr.molecule_id, tr.key)}
    assert len(fold) == len(tr), 'rm の正解の key が b_split に無い'
    rks = EW.rk_b()
    T = pd.read_parquet(os.path.join(RM, 'feat_r/rm.parquet'), columns=['molecule_id', 'key', 'mkey', 'y', 'e1_raw', 'e1_rank'])
    T['molecule_id'] = T.molecule_id.astype(str)
    R, cols, _ = EW.recs_at(os.path.join(RM, 'hfeat_m'), 'rm_up1_e1w')
    res = dict(prop='PROP-147', id='p147-s3 rm の stk の源', rankers={k: sha(EW.RKB.format(k)) for k in range(5)})
    # W1′ (配線): 全部の ranker_m で作り直した窓の点と、表の e1_raw (同じ窓を tab_r_rm が付けた列) の欠けと値
    rkm = M1.ranker(M1.RK_M)
    Om, _ = E.window_w(T[['molecule_id', 'key', 'mkey', 'y']], R, cols, lambda m, Mx: M1.predict(Mx, cols, rkm), pop)
    assert (Om.molecule_id.astype(str).values == T.molecule_id.values).all() and (Om.key.values == T.key.values).all(), '行の並び'
    a, c = T.e1_raw.values.astype(float), Om.e1_raw.values.astype(float)
    both = ~np.isnan(a) & ~np.isnan(c)
    res['W1p'] = dict(nan_same=bool((np.isnan(a) == np.isnan(c)).all()), frac_nan_table=float(np.isnan(a).mean()), frac_nan_new=float(np.isnan(c).mean()),
                      maxabs=float(np.abs(a - c)[both].max()) if both.any() else None)
    log('W1′', res['W1p'])
    O, ws = E.window_w(T[['molecule_id', 'key', 'mkey', 'y']], R, cols, lambda m, Mx: M1.predict(Mx, cols, rks[fold[m]]), pop)
    O['bfold'] = O.molecule_id.map(fold).astype(int).values
    has = O.groupby('molecule_id').e1_raw.apply(lambda s: s.notna().any())
    res['set'] = dict(rows=int(len(O)), mols=int(O.molecule_id.nunique()), mols_with_win=int(has.sum()), frac_rows_e1=float(O.e1_raw.notna().mean()),
                      win=ws, by_fold={int(k): int(v) for k, v in O.drop_duplicates('molecule_id').bfold.value_counts().sort_index().items()})
    out = os.path.join(EW.OUT, 'rm_w.parquet')
    assert not os.path.exists(out), out
    O.to_parquet(out, index=False)
    res['out'] = os.path.relpath(out, PR); res['sha'] = sha(out)
    y = T.y.values.astype(bool)
    yt = y & both & ~np.isnan(O.e1_raw.values.astype(float))
    b_ = O.e1_raw.values.astype(float)
    res['W5_truth'] = dict(n=int(yt.sum()), mean_full=float(c[yt].mean()), mean_b=float(b_[yt].mean()), smd=float((b_[yt].mean() - c[yt].mean()) / c[yt].std()))
    json.dump(res, open(os.path.join(EV3, 'e1w_rm.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('done e1w', res['set'], res['W5_truth'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    dict(hprime=stage_hprime, rows=stage_rows, e1w=stage_e1w)[a.stage]()
