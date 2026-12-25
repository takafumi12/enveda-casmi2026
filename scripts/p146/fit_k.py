"""PROP-146 の交差の器 (.venv、CPU): 136 の fit_xr (R の列) → 137 の fit_x → 133 の fit_arms を包み、491 構造 (np 241 + 未使用 250) の
問いを K5-split の割りで C の学習に入れる (§2.3)。136・137 の保存物は書かない (出力は data/processed/p146/fit/<BASE>、evidence p146-s0/fit/<BASE>)。
土台は P146_BASE (今は R = δ_R(NPf) の列 155、fit_xr の P136XR_VAR=R)。143・145 で土台の C の作りが替わったら BASE を足す (段 1-1 の前、p146-rule)。

  --stage prep  : 未使用の 250 の問いの行を 137 の fit_x.stage_prep と同じ定義 (正解の行 ∧ e1_ok の行、y は lanes_ymk の ev1) で作り、
                  e1 の 126 列を feat_r の ev1 から差し替える (136 の np の行と同じ作り)。136 の np の行 (p136/fit_xr/R/np_rows) と合わせて
                  pool_rows.parquet (列 f137 = 137 の早期停止の割り、es_f = 146 の割り sha256('p146-es-fold' + 群)、src)。
                  identity (2): 未使用の行の 155 列が feat_r/ev1 の行と、e1 以外の列が p134/feat/ev1 の行と全列一致、y が lanes_ymk の ev1 と一致
  --stage arm --arm NAME [--nseed 8] [--no-oof] : NAME = NPX_r<n>_h<0|1> (137 の割り、identity 用) | NPX5_r<1|2>_f<0..4> (np の学習側だけ) |
                  NPUX5_r<1|2>_f<0..4> (np と未使用の学習側) | NPU_full (491 全部)。学習の入口で casmi.roles の例外 (137 は assert_sealed_queries_x、
                  146 は assert_sealed_queries_k)。p146-rule の前 (CASMI_P146_PRE_RULE=1) は試し: 重みを台帳に足さない
  --stage ident : identity (1): NPX_r2_h0 の pred・oof・木の数が 136 の NPX_r2_h0@R (p136/fit_xr/R/arms) と全桁一致
  --stage level --arm NPX5_r1_f0 : 予言 (iv) の配線の確かめ。採点側の fold の np の分子で、NPX5 のまとめた C+守り (相手 R_m、θ は H の OOF の規則) の
                  RR の平均 ≥ 136 の NPX@R+守り (p136/s3_4/ev1_s3_4 の R) の同じ分子の平均 − 床 (137 の K-floor の np の floor_rms.on)
usage: CASMI_P146_PRE_RULE=1 PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p146/fit_k.py --stage ...
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.environ.get('P146_BASE', 'R')
assert BASE == 'R', ('土台 R だけ実装済み (143・145 の採否の後に足す)', BASE)
os.environ['P136XR_VAR'] = 'R'
os.environ.pop('P136XR_REG', None)
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX, FA, R = XR.FX, XR.FX.FA, XR.FX.R
assert os.path.dirname(R.__file__).startswith(os.path.join(ROOT, 'src')), ('branch の casmi を読んでいない', R.__file__)
MAIN = XR.MAIN
OUTK = os.path.join(MAIN, 'processed/p146/fit', BASE)
P136R = os.path.join(MAIN, 'processed/p136/fit_xr/R')
PRE_RULE = R._ledger_row(R.SEAL_RULE_ID_P146) is None
EVK0 = os.path.join(ROOT, 'experiments/evidence/p146-s0/fit', BASE)          # 段 1-0 (prep・ident・level・試しの腕)
EVK = EVK0 if PRE_RULE else os.path.join(ROOT, 'experiments/evidence/p146-s1/fit', BASE)   # p146-rule の後の腕
FX.OUT, FX.EV = OUTK, EVK            # stage_arm 以外の fit_x の関数 (load_pred 等) もこの dir を見る
FX.TRY = True                        # 137 の register_weight は呼ばせない (146 の重みは stage_arm_k が register_weight_p146 で)
K5 = os.path.join(MAIN, 'processed/p146/k5_split.parquet')
T0 = time.time()


def log(*a):
    print(f'[p146 fit_k {BASE} {time.time() - T0:.0f}s]', *a, flush=True)


def k5():
    return pd.read_parquet(K5)


def k5_near():
    return json.load(open(os.path.join(MAIN, 'processed/p146/k5_seal_sets.json')))


# ---------------------------------------------------------------- prep
def stage_prep():
    os.makedirs(OUTK, exist_ok=True); os.makedirs(EVK0, exist_ok=True)
    ks = k5()
    assert frozenset(ks.key) == R.learnable_keys_p146()
    M = FX.ev1_meta()
    Mu = M[M.source == 'dev_np_c1'].merge(ks[['key', 'grp', 'es_f']], on='key', how='left', validate='1:1')
    assert len(Mu) == 250 and Mu.grp.notna().all() and Mu.molecule_id.is_unique
    LY = pickle.load(open(os.path.join(XR.P133_REAL, 'lanes_ymk.pkl'), 'rb'))
    F = pd.read_parquet(os.path.join(XR.FEAT_O, 'ev1.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    assert len(LY['ev1']) == len(F)
    F['y_mk'] = LY['ev1']
    F = F[F.molecule_id.isin(set(Mu.molecule_id))].copy()
    assert F.molecule_id.nunique() == 250, F.molecule_id.nunique()
    g = F.groupby('molecule_id').agg(n=('key', 'size'), pos=('y_mk', 'any'), e1=('e1_ok', 'any'), npos=('y_mk', 'sum'))
    rep = dict(prop='PROP-146', stage='段 1-0 prep (未使用の問いの行)', base=BASE, n_mol=250, n_rows=int(len(F)),
               no_cand=int((g.n == 0).sum()), no_truth=int((~g.pos).sum()), no_e1=int((~g.e1).sum()), two_truth_rows=int((g.npos > 1).sum()),
               rows_y_ne_ymk=int((F.y.astype(bool) != F.y_mk).sum()), cand_per_q=g.n.describe().round(2).to_dict())
    use = set(g.index[g.pos & g.e1])
    rep['usable'] = len(use)
    assert len(use) == 248, ('使える問いが gate 0 の 248 と違う', len(use))
    F = F[F.molecule_id.isin(use)].copy()
    gm = dict(zip(Mu.molecule_id, Mu.grp)); gid = dict(zip(Mu.molecule_id, Mu.group_id)); kk = dict(zip(Mu.molecule_id, Mu.key))
    ef = dict(zip(Mu.molecule_id, Mu.es_f))
    NPR = pd.read_parquet(os.path.join(P136R, 'np_rows.parquet'))
    F['qid'] = 'npu:' + F.molecule_id
    F['lane'] = 'np'; F['kind'] = 'npu'; F['layer'] = 'C1'; F['grp'] = 0
    F['group_id'] = F.molecule_id.map(gid).astype('int64')
    F['cluster'] = 'np:' + F.molecule_id.map(gm).astype(str)
    F['f'] = F.molecule_id.map(ef).astype(int)
    F['ctx_q'] = -1; F['r3'] = False
    F['np_key'] = F.molecule_id.map(kk)
    # e1 の 126 列を feat_r の ev1 から (136 の np の行と同じ作り、r3 の 2 列は e1__mass_ppm の写し)
    U = XR.swap(F, np.array(['ev1'] * len(F)), XR.FEAT_R, XR.E1C)
    for c in NPR.columns:
        assert c in U.columns, ('未使用の行に無い列', c)
    U = U[list(NPR.columns)].reset_index(drop=True)
    for c in NPR.columns:
        if U[c].dtype != NPR[c].dtype:
            U[c] = U[c].astype(NPR[c].dtype)
    feats = FX.FA.feats_mono()[0]
    assert len(feats) == 155
    for c in feats:
        assert np.isfinite(U[c].fillna(0).values.astype(float)).all(), ('無限の値', c)
    assert U.groupby('qid').y_mk.any().all()
    # ---- identity (2): 155 列が feat_r の行と、e1 以外の列が p134/feat の行と全列一致、y が lanes_ymk の ev1 と一致
    Fr, ixr = XR.row_index(XR.FEAT_R, 'ev1', U.molecule_id.values, U.key.values)
    bad_r = [c for c in feats if not XR._eq(U[c].values, Fr[c].values[ixr])]
    Fo, ixo = XR.row_index(XR.FEAT_O, 'ev1', U.molecule_id.values, U.key.values)
    non_e1 = [c for c in feats if not c.startswith('e1__')]
    bad_o = [c for c in non_e1 if not XR._eq(U[c].values, Fo[c].values[ixo])]
    ylab = np.asarray(LY['ev1']).astype(bool)[ixo]
    assert not bad_r and not bad_o and (U.y_mk.astype(bool).values == ylab).all(), (bad_r, bad_o)
    rep['identity_rows'] = dict(feat_r_cols_equal=len(feats), feat_o_non_e1_cols_equal=len(non_e1), y_eq_lanes_ymk=True,
                                n_rows=int(len(U)), n_q=int(U.qid.nunique()))
    # ---- pool = 136 の np の行 (並びそのまま) + 未使用の行
    kn = ks.set_index('key')
    N2 = NPR.copy()
    N2['f137'] = N2.f.values; N2['es_f'] = N2.np_key.map(kn.es_f).astype(int); N2['src'] = 'np'
    assert (N2.cluster.str[3:] == N2.np_key.map(kn.grp)).all(), 'np の行の群が K5 の群と違う'
    U['f137'] = -1; U['es_f'] = U.f.values; U['src'] = 'unused'
    P = pd.concat([N2, U], ignore_index=True)
    assert P.groupby('cluster').es_f.nunique().max() == 1 and P.qid.is_unique is False
    assert not set(P.qid[P.src == 'np']) & set(P.qid[P.src == 'unused'])
    P.to_parquet(os.path.join(OUTK, 'pool_rows.parquet'), index=False)
    rep.update(pool=dict(n_rows=int(len(P)), n_q=dict(P.drop_duplicates('qid').src.value_counts()), sha=FX.file_sha(os.path.join(OUTK, 'pool_rows.parquet'))),
               es_f_counts={s: P[P.src == s].drop_duplicates('qid').es_f.value_counts().sort_index().to_dict() for s in ('np', 'unused')},
               np_rows_src=os.path.relpath(os.path.join(P136R, 'np_rows.parquet'), MAIN), np_rows_sha=FX.file_sha(os.path.join(P136R, 'np_rows.parquet')))
    json.dump(rep, open(os.path.join(EVK0, 'prep.json'), 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('prep', rep)


# ---------------------------------------------------------------- arm
def parse(name):
    if name == 'NPU_full':
        return 'final', None, None
    a, r, x = name.split('_')
    if a == 'NPX' and x[0] == 'h':
        return '137', f'p137-npx-{r}', int(x[1:])
    assert a in ('NPX5', 'NPUX5') and r in ('r1', 'r2') and x[0] == 'f' and 0 <= int(x[1:]) < 5, name
    return a, f'p146-u5-{r}', int(x[1:])


def cross_k(split_id, fold):
    ks = k5()
    return R.CrossSplitK(split_id, 5, fold, frozenset(ks.key[ks[split_id] != fold]), frozenset(ks.key[ks[split_id] == fold]),
                         R.learnable_keys_p146())


def build_T_k(name):
    arms = pickle.load(open(os.path.join(FX.P133, 'arms.pkl'), 'rb'))
    d = arms['A_prime']
    TT = pd.read_parquet(os.path.join(FX.P133, 'train.parquet'))
    T = TT[TT.qid.isin(set(d['qids']))].reset_index(drop=True)
    assert T.qid.nunique() == len(set(d['qids'])) == 1137
    T['wq'] = T.qid.map(d['wq']).astype(float)
    assert T.wq.notna().all() and (T.wq == 1.0).all()
    P = pd.read_parquet(os.path.join(OUTK, 'pool_rows.parquet'))
    kind, sid, x = parse(name)
    if kind == '137':
        C = FX.cross_of(sid, x)
        learn, fcol = set(C.train_np), 'f137'
    elif kind == 'final':
        C = R.FinalTrainU(R.learnable_keys_p146(), R.learnable_keys_p146())
        learn, fcol = set(C.keys), 'es_f'
    else:
        C = cross_k(sid, x)
        learn = set(C.train_keys) & (set(R.np_keys()) if kind == 'NPX5' else set(R.learnable_keys_p146()))
        fcol = 'es_f'
    Nt = P[P.np_key.isin(learn)].copy()
    Nt['f'] = Nt[fcol].astype(int)
    assert (Nt.f >= 0).all()
    Nt['wq'] = 1.0
    T = pd.concat([T, Nt[T.columns]], ignore_index=True)
    lk = sorted(set(Nt.np_key))
    info = dict(n_h_q=1137, n_learn_q=int(Nt.qid.nunique()), n_learn_np_q=int(Nt[Nt.src == 'np'].qid.nunique()),
                n_learn_unused_q=int(Nt[Nt.src == 'unused'].qid.nunique()), n_learn_rows=int(len(Nt)), split_id=sid, fold_or_half=x,
                es_fold_col=fcol, ex_sha=C.sha(), pool_sha=FX.file_sha(os.path.join(OUTK, 'pool_rows.parquet')))
    return T, C, lk, info


def seal_check_k(T, C, lk, name):
    trh = pd.read_parquet(os.path.join(FX.PR, 'p096/panels/h/truth.parquet'), columns=['molecule_id', 'key', 'smiles'])
    trh = trh[trh.molecule_id.astype(str).isin(set(T.molecule_id[T.kind == 'H'].astype(str)))]
    keys = list(trh.key) + list(lk)
    sm = dict(zip(trh.key, trh.smiles))
    w = f'p146 fit_k {name} の学習の問い'
    if isinstance(C, R.CrossSplit):
        rep = R.assert_sealed_queries_x(keys, where=w, smiles=sm, cross=C)
        assert sorted(rep['near']) == sorted(FX.seal_sets()['near'][f'{C.split_id}/{C.half}']), rep['near']
        return rep, set(rep['near'])
    if isinstance(C, R.FinalTrainU):
        rep = R.assert_sealed_queries_k(keys, where=w, smiles=sm, final=C)
        reg_near = set(k5_near()['near_full'])
    else:
        rep = R.assert_sealed_queries_k(keys, where=w, smiles=sm, cross=C)
        reg_near = set(k5_near()['near'][f'{C.split_id}/f{C.fold}'])
    # 学ばない学習側の key (使えない問いの 2 構造・NPX5 の未使用) は学んだ key の near に出うる。この C の採点側の外なので害は無い
    side = set(C.train_keys) if isinstance(C, R.CrossSplitK) else set(C.universe)
    extra = set(rep['near']) - reg_near
    assert extra <= side, ('near が K5-seal の数えの外 (学習側の外)', sorted(extra - side))
    rep['near_in_train_side'] = sorted(extra)
    return rep, reg_near          # 採点から外す near は台帳の割りの全部の学習側で数えた方 (広い方)


def stage_arm_k(name, nseed, do_oof):
    import lightgbm as lgb
    feats, mv = FA.feats_mono()
    assert len(feats) == 155
    T, C, lk, info = build_T_k(name)
    srep, near = seal_check_k(T, C, lk, name)
    TRY = PRE_RULE or isinstance(C, R.CrossSplit)        # 137 の割りは identity 用 (台帳に足さない)
    if not TRY:
        assert not srep.get('pre_rule')
    seeds = FX.SEEDS16[:nseed]
    AD = os.path.join(OUTK, 'arms', name); MD = os.path.join(AD, 'models')
    os.makedirs(MD, exist_ok=True); os.makedirs(os.path.join(EVK, 'arms'), exist_ok=True)
    pj = os.path.join(EVK, 'arms', f'{name}.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    res = dict(arm=name, info=info, seal={k: v for k, v in srep.items() if k != 'near'}, near=sorted(near), near_seal=srep.get('near'),
               seeds=seeds, try_=TRY, pre_rule=PRE_RULE, threads=int(os.environ.get('CASMI_MAX_WORKERS', 0)), lightgbm=lgb.__version__)
    nb = []
    for k in range(5):
        b = FA.train(T[T.f != k], feats, mv, 7, None, {}, V=T[T.f == k])
        nb.append(int(b.best_iteration))
    n = max(1, int(np.median(nb)))
    res.update(n_trees=n, n_trees_by_fold=nb)
    log(name, 'trees', n, nb)
    if do_oof:
        hi = np.where(T.kind.values == 'H')[0]
        ni = np.where(T.kind.values != 'H')[0]
        oof, oofn = {}, {}
        for sd in FX.SEEDS8:
            pr_, rw_ = np.full(len(T), np.nan), np.full(len(T), np.nan)
            for k in range(5):
                b = FA.train(T[T.f != k], feats, mv, sd, None, {}, V=T[T.f == k])
                ev = np.where(T.f.values == k)[0]
                pr_[ev] = b.predict(T.iloc[ev][feats], num_iteration=b.best_iteration)
                rw_[ev] = b.predict(T.iloc[ev][feats], num_iteration=b.best_iteration, raw_score=True)
            oof[sd] = (pr_[hi], rw_[hi]); oofn[sd] = (pr_[ni], rw_[ni])
            log(name, 'oof', sd)
        assert all(np.isfinite(v[0]).all() for v in oof.values())
        pickle.dump(dict(oof=oof, qid=T.qid.values[hi], key=T.key.values[hi], molecule_id=T.molecule_id.values[hi]),
                    open(os.path.join(AD, 'oof.pkl'), 'wb'))
        pickle.dump(dict(oof=oofn, qid=T.qid.values[ni], key=T.key.values[ni], molecule_id=T.molecule_id.values[ni], oof_es_only=True),
                    open(os.path.join(AD, 'oof_np.pkl'), 'wb'))
        res['oof'] = dict(n_h_rows=int(len(hi)), n_learn_rows_excluded=int(len(ni)))
    FL = FA.lane_frames(feats)
    pred = {l: {} for l in FA.LANES}
    msha = {}
    FIN = isinstance(C, R.FinalTrainU)
    for sd in seeds:
        b = FA.train(T, feats, mv, sd, n, {})
        assert b.current_iteration() == n
        fn = (f'{name}_finaltrain_s{sd}.txt' if FIN else f'{name}_crossonly_s{sd}.txt')
        mp = os.path.join(MD, fn)
        b.save_model(mp)
        if TRY:
            msha[fn] = FX.file_sha(mp)
        else:
            msha[fn] = R.register_weight_p146(mp, 'final_train' if FIN else 'cross_only', learned=lk, near=near,
                                              meta=dict(prop='PROP-146', arm=name, base=BASE, split_id=info['split_id'],
                                                        fold=info['fold_or_half'], seed=sd, n_trees=n))
            assert R.weight_kind(mp)[0] == ('final_train' if FIN else 'cross_only')
        for l, F in FL.items():
            pred[l][sd] = (b.predict(F[feats]), b.predict(F[feats], raw_score=True))
        log(name, 'seed', sd)
    pickle.dump(dict(pred=pred, seeds=seeds, n_trees=n), open(os.path.join(AD, 'pred.pkl'), 'wb'))
    res['models'] = msha
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log(name, '済み', res['secs'])


# ---------------------------------------------------------------- identity (1) と予言 (iv)
def stage_ident():
    nm = 'NPX_r2_h0'
    a = pickle.load(open(os.path.join(OUTK, 'arms', nm, 'pred.pkl'), 'rb'))
    b = pickle.load(open(os.path.join(P136R, 'arms', nm, 'pred.pkl'), 'rb'))
    sd = a['seeds']
    assert a['n_trees'] == b['n_trees'] and sd == b['seeds'][:len(sd)], (a['n_trees'], b['n_trees'])
    mx = max(float(np.abs(a['pred'][l][s][k] - b['pred'][l][s][k]).max()) for l in a['pred'] for s in sd for k in (0, 1))
    oa = pickle.load(open(os.path.join(OUTK, 'arms', nm, 'oof.pkl'), 'rb')); ob = pickle.load(open(os.path.join(P136R, 'arms', nm, 'oof.pkl'), 'rb'))
    mo = max(float(np.abs(oa['oof'][s][k] - ob['oof'][s][k]).max()) for s in oa['oof'] for k in (0, 1))
    ja = json.load(open(os.path.join(EVK0, 'arms', f'{nm}.json'))); jb = json.load(open(os.path.join(XR.EVD, 'arms', f'{nm}.json')))
    rep = dict(arm=nm, ref=os.path.relpath(os.path.join(P136R, 'arms', nm), MAIN), n_trees=a['n_trees'], n_trees_ref=b['n_trees'],
               trees_by_fold=ja['n_trees_by_fold'], trees_by_fold_ref=jb['n_trees_by_fold'], seeds=sd, pred_maxabs=mx, oof_maxabs=mo,
               model_sha_equal=ja['models'] == jb['models'], ok=bool(mx == 0.0 and mo == 0.0))
    json.dump(rep, open(os.path.join(EVK0, 'ident.json'), 'w'), indent=1, ensure_ascii=False)
    log('identity (1)', rep)
    assert rep['ok'], rep


def stage_level(nm):
    kind, sid, fold = parse(nm)
    assert kind == 'NPX5', nm
    XR.S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame()
    th = FX.theta_of(os.path.join(OUTK, 'arms', nm, 'oof.pkl'))
    pr = pickle.load(open(os.path.join(OUTK, 'arms', nm, 'pred.pkl'), 'rb'))
    a = FX.agg_arm(nm, th['theta_value'], ke, pr=pr)
    C = cross_k(sid, fold)
    near = set(json.load(open(os.path.join(EVK, 'arms', f'{nm}.json')))['near'])
    ok = np.isin(E.key.values, list(C.score_keys - near)) & mk['np']
    R.assert_scorable  # cross_only の重みは台帳に無い (試し) ので、採点の key を器と同じ式で絞る
    assert not (set(E.key.values[ok]) & (set(C.train_keys) | near))
    pm = pd.read_parquet(os.path.join(MAIN, 'processed/p136/s3_4/ev1_s3_4.parquet')).set_index('molecule_id').reindex(E.molecule_id)
    flo = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/floor.json')))['floor_rms']
    v = dict(on=(float(a['on'][ok].mean()), float(pm.R.values[ok].mean())), off=(float(a['off'][ok].mean()), float(pm.R_off.values[ok].mean())))
    rep = dict(arm=nm, stage='予言 (iv) の配線の確かめ (NPX5 の np のセル ≥ NPX@R − 床)', n_mol=int(ok.sum()),
               theta=dict(sel=th['theta_sel'], value=th['theta_value'], fb=th['theta_fallback']),
               np_on=dict(NPX5=v['on'][0], NPX_R=v['on'][1], d=v['on'][0] - v['on'][1], floor=flo['on']['np']),
               np_off=dict(NPX5=v['off'][0], NPX_R=v['off'][1], d=v['off'][0] - v['off'][1], floor=flo['off']['np']),
               note='NPX@R は 137 の割り 5 通り (1/2 を学ぶ) の交差の平均、NPX5 は 4/5 を学ぶ 1 本。床 = 137 の K-floor の np の floor_rms')
    rep['pass_on'] = bool(rep['np_on']['d'] >= -rep['np_on']['floor'])
    rep['pass_off'] = bool(rep['np_off']['d'] >= -rep['np_off']['floor'])
    json.dump(rep, open(os.path.join(EVK, f'level_{nm}.json'), 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('level', rep)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prep', 'arm', 'ident', 'level'])
    ap.add_argument('--arm')
    ap.add_argument('--nseed', type=int, default=8)
    ap.add_argument('--no-oof', action='store_true')
    a = ap.parse_args()
    if a.stage == 'prep':
        stage_prep()
    elif a.stage == 'arm':
        stage_arm_k(a.arm, a.nseed, not a.no_oof)
    elif a.stage == 'ident':
        stage_ident()
    else:
        stage_level(a.arm)
