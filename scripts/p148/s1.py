"""PROP-148 段 0 の残り (identity・分布の表) と段 1 (ROUTER の腕の学習と読み)。読みの規則は
experiments/evidence/p148-rule/rule.json に値の前に固定した (ledger p148-rule)。

器は scripts/chk1113/conf_g0.py と同じ (P136XR_VAR=R の FX・GD・S2、FX.combine で NPX@R の交差 10 本を 1 本に、S2.pair_read)。
  腕ごと (NPX_<r>_h<h>): H の OOF (8 seed 平均) から分子の要約 30 列を作り LightGBM 8 seed を学ぶ → その腕の EV1 の予測 (8 seed 平均)
  の要約に当てて p ≥ 0.5 なら R_m の 60 の窓を raw の順 (data/processed/p148/win60)、他は C の list (守りなし)
  基準 = δ_R+守り (FX.agg_arm の on = p136-s3-4 の R)。stack の上の 2 セルは data/processed/chk1113/e1stack/nan の保存物で同じ器
出力: experiments/evidence/p148-s1/s1.json (上書きしない)、分子ごとの表は data/processed/p148/s1/ (git 外)
usage: PYTHONHASHSEED=0 PYTHONPATH=src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p148/s1.py
"""
import hashlib, itertools, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136')); sys.path.insert(0, os.path.join(ROOT, 'scripts/chk1113'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402
import conf_g0 as CG  # noqa: E402

FX, GD, S2 = XR.FX, XR.GD, XR.S2
MAIN = XR.MAIN
PR = os.path.join(MAIN, 'processed')
ARMS_R = os.path.join(PR, 'p136/fit_xr/R/arms')
STK = os.path.join(PR, 'chk1113/e1stack/nan')
WIN = os.path.join(PR, 'p148/win60')
E1W = os.path.join(PR, 'p136/e1_up1_m')
FEAT_R = XR.FEAT_R
EVD = os.path.join(ROOT, 'experiments/evidence/p148-s1')
OUTP = os.path.join(PR, 'p148/s1')
RULE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p148-rule/rule.json')))
SPL = list(XR.SPL)
LAY = ('C1', 'C2a', 'C2b')
W = dict(C1=0.2, C2a=0.3, C2b=0.3)
F30 = list(RULE['router']['features_main_30'])
POPC = list(RULE['router']['excluded_pop'])
PROV = list(RULE['router']['provenance_summary_cols'])
FSETS = dict(main=F30, n=[c for c in F30 if c not in PROV], s=[c for c in F30 if c != 'libmax'], p=F30 + POPC)
SEEDS = list(range(8))
THR = RULE['router']['threshold']
GLANES = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400')
FCOLS = ['lib', 'fz', 'gl', 'pop', 'pc_rank', 'ctx_libmax', 'ctx_logwin', 'ctx_lay', 'ctx_nq']
T0 = time.time()


def log(*a):
    print(f'[p148 s1 {time.time()-T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- 分子の要約 (推論時に在る物だけ。y・layer・正解の pop は渡さない)
def mol_feats(T, s, drop_nosmiles):
    """T: 行の表 (m・key・mkey・smiles・A_a_rank・FCOLS・e1_raw・e1_rank、y と layer は持たない)。s: C の確率 (8 seed 平均)"""
    assert not {'y', 'layer'} & set(T.columns), 'リークの止め: y・layer を持つ表から要約を作らない'
    D = T.assign(s=np.asarray(s, float), _k=T.mkey.fillna('#' + T.key.astype(str)).values)
    if drop_nosmiles:
        D = D[D.smiles.notna() & (D.smiles.astype(str) != '')]
    # C の list の並び (c127.guard.ranked_table と同じ: s 降順・同点 A_a_rank 昇順・(m, k) の重複除去)
    D = D.sort_values(['m', 's', 'A_a_rank'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', '_k'], keep='first')
    D = D.reset_index(drop=True)
    D['inw'] = D.e1_raw.notna(); D['inpc'] = D.pc_rank.notna()
    g = D.groupby('m', sort=False)
    first = g.head(1).set_index('m'); second = g.nth(1).set_index('m')
    O = pd.DataFrame(index=first.index)
    O['n'] = g.size(); O['n_inw'] = g.inw.sum(); O['n_pc'] = g.inpc.sum(); O['frac_inw'] = O.n_inw / O.n
    O['s_top'] = first.s; O['s_gap'] = first.s - second.s.reindex(O.index)
    O['top_inw'] = first.inw.astype(float); O['top_inpc'] = first.inpc.astype(float)
    O['top_pop'] = first['pop']; O['top_lib'] = first.lib; O['top_fz'] = first.fz
    O['s_best_inw'] = D[D.inw].groupby('m').s.max().reindex(O.index).fillna(-1)
    O['s_best_pc'] = D[D.inpc].groupby('m').s.max().reindex(O.index).fillna(-1)
    Wn = D[D.inw].sort_values(['m', 'e1_raw', 'e1_rank'], ascending=[True, False, True], kind='stable')
    gw = Wn.groupby('m', sort=False)
    e1t = gw.head(1).set_index('m'); e12 = gw.nth(1).set_index('m')
    O['e1_top_raw'] = e1t.e1_raw.reindex(O.index); O['e1_gap'] = O.e1_top_raw - e12.e1_raw.reindex(O.index)
    O['e1t_s'] = e1t.s.reindex(O.index); O['e1t_pop'] = e1t['pop'].reindex(O.index); O['e1t_lib'] = e1t.lib.reindex(O.index)
    has = O.e1t_s.notna()
    O['e1t_is_ctop'] = (has & (e1t._k.reindex(O.index) == first._k)).astype(float)
    rk = D.merge(e1t[['s']].rename(columns={'s': '_es'}), left_on='m', right_index=True, how='inner')
    O['e1t_rank_in_C'] = (1 + (rk.s > rk._es).groupby(rk.m).sum()).reindex(O.index)
    O['libmax'] = first.ctx_libmax; O['logwin'] = first.ctx_logwin; O['lay'] = first.ctx_lay; O['nq'] = first.ctx_nq
    O['fz_best_inw'] = D[D.inw].groupby('m').fz.max().reindex(O.index); O['fz_best_out'] = D[~D.inw].groupby('m').fz.max().reindex(O.index)
    O['gl_best_inw'] = D[D.inw].groupby('m').gl.max().reindex(O.index); O['gl_best_out'] = D[~D.inw].groupby('m').gl.max().reindex(O.index)
    O['ds'] = O.s_top - O.e1t_s; O['d_inw_pc'] = O.s_best_inw - O.s_best_pc
    O['dfz'] = O.fz_best_inw - O.fz_best_out; O['dgl'] = O.gl_best_inw - O.gl_best_out
    assert set(F30 + POPC) <= set(O.columns), set(F30 + POPC) - set(O.columns)
    for c in F30:
        assert O[c].notna().any(), ('特徴が全部欠け', c)
    return O


# ---------------------------------------------------------------- 60 の窓の RR (raw の順・list の順)
def win_rr(Wd, truth, mids, order):
    """Wd: win60 (molecule_id・pos60・e1_raw・mkey)。truth: 分子 → 正解の mkey の集合。order = 'raw' | 'list'。上位 25 の中の正解の最上位"""
    D = Wd[Wd.molecule_id.isin(set(mids))]
    if order == 'raw':
        D = D.sort_values(['molecule_id', 'e1_raw', 'pos60'], ascending=[True, False, True], kind='stable')
    else:
        D = D.sort_values(['molecule_id', 'pos60'], kind='stable')
    D = D.assign(p=D.groupby('molecule_id', sort=False).cumcount() + 1)
    tk = pd.Series([(m, k) in truth for m, k in zip(D.molecule_id.values, D.mkey.values)], index=D.index)
    t = D[tk.values & (D.p.values <= 25)].groupby('molecule_id').p.min()
    return CG.rrv(t.reindex(list(mids)).fillna(0).values)


def win_rr_loop(Wd, truth, mids):
    """identity 用: raw の順の RR を分子ごとの素朴な数え方で"""
    out = []
    G = {m: g for m, g in Wd.groupby('molecule_id')}
    for m in mids:
        g = G.get(m)
        if g is None:
            out.append(0.0); continue
        items = sorted(zip(-g.e1_raw.values, g.pos60.values, g.mkey.values))[:25]
        hit = [i + 1 for i, (_, _, k) in enumerate(items) if (m, k) in truth]
        out.append(1.0 / hit[0] if hit else 0.0)
    return np.array(out)


def truth_of(T, ycol='y'):
    Y = T[T[ycol].astype(bool).values & T.mkey.notna().values]
    return set(zip(Y.m.values, Y.mkey.values))


def hasF_of(T, mids):
    st = set(T.m)
    return np.array([m in st for m in mids])


def c_off_rr(T, s, y, mids, drop_nosmiles):
    """C の list (守りなし) の RR (c127.guard.ranked_table の並び、正解の最上位、25 超・居ない = 0)"""
    from c127.guard import ranked_table
    D = pd.DataFrame(dict(m=T.m.values, s=np.asarray(s, float), r=0.0, a=T.A_a_rank.values, k=T.mkey.fillna('#' + T.key.astype(str)).values,
                          e1top=False, y=np.asarray(y, bool), smiles=T.smiles.values))
    R = ranked_table(D, drop_nosmiles=drop_nosmiles).reset_index(drop=True)
    return CG.rrv(CG.tpos(R, R.pos.values.astype(int), list(mids)))


# ---------------------------------------------------------------- 学習
def fit_lgb(Xf, y, w, seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, n_jobs=2, random_state=seed, verbose=-1)
    m.fit(Xf, y, sample_weight=w)
    return m


def wts(lay):
    lay = np.asarray(lay)
    n = {c: max(int((lay == c).sum()), 1) for c in LAY}
    return np.array([W[c] / n[c] for c in lay]) * len(lay)


def fit_pred(Xtr, ytr, wtr, Xte_list, cols, seeds=SEEDS):
    """seed ごとの p (Xte_list の各表に)・gain (列ごと、seed 平均)"""
    P = [[] for _ in Xte_list]; G = np.zeros(len(cols))
    for sd in seeds:
        m = fit_lgb(Xtr[cols], ytr, wtr, sd)
        for i, Xt in enumerate(Xte_list):
            P[i].append(m.predict_proba(Xt[cols])[:, 1])
        G += m.booster_.feature_importance('gain') / len(seeds)
    return [np.array(p) for p in P], dict(zip(cols, G))


def fit_lr_pred(Xtr, ytr, wtr, Xte, cols):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    med = Xtr[cols].median()
    A = Xtr[cols].fillna(med).values; B = Xte[cols].fillna(med).fillna(0).values
    sc = StandardScaler().fit(A)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(A), ytr, sample_weight=wtr)
    return lr.predict_proba(sc.transform(B))[:, 1]


# ---------------------------------------------------------------- 表の準備
def h_tables(X, inT):
    Fs = []
    for n in ('h', 'h_c1'):
        F = pd.read_parquet(os.path.join(FEAT_R, f'{n}.parquet'), columns=['molecule_id', 'key'] + FCOLS)
        Wd = pd.read_parquet(os.path.join(E1W, f'{n}_w.parquet'))
        assert (Wd.key.values == F.key.values).all() and (Wd.molecule_id.values == F.molecule_id.values).all()
        F['e1_raw'] = Wd.e1_raw.values; F['e1_rank'] = Wd.e1_rank.values
        Fs.append(F)
    F = pd.concat(Fs, ignore_index=True)
    assert len(F) == len(X) and (F.key.values == X.key.values).all()
    pre = np.where(X.qid.astype(str).str.startswith('h_c1:'), 'h_c1:', 'h:')
    assert (pd.Series(pre + F.molecule_id.astype(str).values) == X.qid.astype(str).values).all(), 'H の qid と feat_r の行が合わない'
    T = F.drop(columns='molecule_id').assign(m=X.qid.astype(str).values, mkey=X.mkey.values, smiles=X.smiles.values,
                                             A_a_rank=X.A_a_rank.values if 'A_a_rank' in X else np.nan)
    Wh = []
    for n in ('h', 'h_c1'):
        w_ = pd.read_parquet(os.path.join(WIN, f'{n}.parquet')); w_['molecule_id'] = f'{n}:' + w_.molecule_id.astype(str); Wh.append(w_)
    return T[inT].reset_index(drop=True), pd.concat(Wh, ignore_index=True)


def lane_tables(lane):
    Fe = FX.fe_lane(lane).copy()
    FR = pd.read_parquet(os.path.join(FEAT_R, f'{lane}.parquet'), columns=['molecule_id', 'key'] + FCOLS)
    assert len(FR) == len(Fe) and (FR.molecule_id.astype(str).values == Fe.molecule_id.astype(str).values).all() and (FR.key.values == Fe.key.values).all()
    Wd = pd.read_parquet(os.path.join(E1W, f'{lane}_w.parquet'))
    assert (Wd.key.values == Fe.key.values).all()
    T = FR[['key'] + FCOLS].assign(m=Fe.molecule_id.astype(str).values, mkey=Fe.mkey.values, smiles=Fe.smiles.values,
                                    A_a_rank=Fe.A_a_rank.values, e1_raw=Wd.e1_raw.values, e1_rank=Wd.e1_rank.values)
    assert np.allclose(np.nan_to_num(Fe.e1_raw.values.astype(float), nan=-9e9), np.nan_to_num(T.e1_raw.values.astype(float), nan=-9e9))
    Wn = pd.read_parquet(os.path.join(WIN, f'{lane}.parquet')); Wn['molecule_id'] = Wn.molecule_id.astype(str)
    return T, Fe.y.values.astype(bool), Wn


def ev1_folds(E):
    """塊 (roles の cluster) と group_id を union-find でまとめ、sha256('p148#' + 代表) の先頭 8 hex % 5"""
    from casmi.roles import _structs
    S = _structs()
    cl = dict(zip(S.key, S.cluster))
    mids = E.molecule_id.astype(str).values
    par = {}

    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    for m, k, g in zip(mids, E.key.values, E.group_id.values):
        f('m:' + m)
        c = cl.get(k)
        if c is not None and not (isinstance(c, float) and np.isnan(c)):
            par[f('c:' + str(c))] = f('m:' + m)
        par[f('g:' + str(g))] = f('m:' + m)
    comp = {}
    for m in mids:
        comp.setdefault(f('m:' + m), []).append(m)
    rep = {}
    for r, ms in comp.items():
        mem = sorted(x for x in par if f(x) == r and x.startswith('c:'))
        rep[r] = mem[0] if mem else 'm:' + sorted(ms)[0]
    fold = np.array([int(hashlib.sha256(('p148#' + rep[f('m:' + m)]).encode()).hexdigest()[:8], 16) % 5 for m in mids])
    # 既存の割り (137 の K-split・146 の割り) との独立 (crc32 の連動の型、memory crc32-parity-split-collides)
    ind = {}
    for p in ('p137/k_split.parquet', 'p146/k5_split.parquet'):
        K = pd.read_parquet(os.path.join(PR, p)); km = dict(zip(E.key.values, fold))
        for c in [c for c in K.columns if c.startswith('p13') or c.startswith('p146')]:
            ff = K.key.map(km); ok = ff.notna()
            ct = pd.crosstab(ff[ok], K[c][ok]).values.astype(float)
            chi = ((ct - ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / ct.sum()) ** 2 /
                   np.maximum(ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / ct.sum(), 1e-9)).sum()
            v = float(np.sqrt(chi / (ct.sum() * (min(ct.shape) - 1))))
            ind[c] = round(v, 3)
            assert v < 0.3, ('塊の割りが既存の割りと連動', c, v)
    # 塊が割りをまたがない
    cm = pd.DataFrame(dict(c=[rep[f('m:' + m)] for m in mids], f=fold)).groupby('c').f.nunique()
    assert (cm == 1).all()
    return fold, dict(n_blocks=int(len(rep)), fold_sizes=np.bincount(fold, minlength=5).tolist(), cramers_v=ind)


# ---------------------------------------------------------------- 読み
def per_layer(v, lay, use=None):
    k = np.ones(len(v), bool) if use is None else use
    return {c: float(v[(lay == c) & k].mean()) for c in LAY}


def dw(d, lay, wa=0.3, wb=0.3):
    return float(0.2 * d[lay == 'C1'].mean() + wa * d[lay == 'C2a'].mean() + wb * d[lay == 'C2b'].mean())


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else None


def main():
    pj = os.path.join(EVD, 's1.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    os.makedirs(EVD, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values; src = E.source.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    ss = FX.seal_sets()['near']
    X, inT = FX.h_x_y()
    TH, WH = h_tables(X, inT)
    Xi = X[inT].reset_index(drop=True)
    hq = Xi.drop_duplicates('qid').set_index('qid')
    hmids = sorted(set(TH.m))
    hlay = hq.layer.reindex(hmids).astype(str).values
    assert set(hlay) <= set(LAY), set(hlay)
    htruth = truth_of(TH.assign(y=Xi.y.values))
    TH_ = TH  # y を持たない
    TE, ye, WE = lane_tables('ev1')
    etruth = truth_of(TE.assign(y=ye))
    keS = [str(m) for m in ke]
    ix_e = {m: i for i, m in enumerate(keS)}
    # ---- 60 の窓の RR (C に依らない)
    rr_raw = win_rr(WE, etruth, keS, 'raw'); rr_lst = win_rr(WE, etruth, keS, 'list')
    rr_raw_loop = win_rr_loop(WE, etruth, keS)
    L = pd.read_parquet(os.path.join(PR, 'p136/s3_e1alone/ev1_e1alone.parquet')); L['molecule_id'] = L.molecule_id.astype(str)
    assert (L.molecule_id.values == np.array(keS)).all()
    hr_raw = win_rr(WH, htruth, hmids, 'raw')
    nowin = np.array([m not in set(WE.molecule_id) for m in keS])
    # s3_e1alone は feat_r の y (IK14 の key) で正解を付けた。ここは C の採点と同じ fe_lane の y (casmi.metric の key)。
    # 窓の書き出しの identity は同じ正解の付け方 (feat_r の y) で全分子一致を見て、正解の付け方の違いで動く分子の数を別に数える
    yr = pd.read_parquet(os.path.join(FEAT_R, 'ev1.parquet'), columns=['molecule_id', 'key', 'y'])
    assert (yr.key.values == TE.key.values).all()
    rr_lst_fy = win_rr(WE, truth_of(TE.assign(y=yr.y.values.astype(bool))), keS, 'list')
    idn = dict(raw_vec_vs_loop=float(np.abs(rr_raw - rr_raw_loop).max()), list_vs_e1alone=float(np.abs(rr_lst_fy - L.e1rr_R.values).max()),
               n_truthdef_diff_list=int((np.abs(rr_lst - L.e1rr_R.values) > 1e-12).sum()),
               truthdef_diff_mols=list(np.array(keS)[np.abs(rr_lst - L.e1rr_R.values) > 1e-12]), n_nowin_ev1=int(nowin.sum()),
               n_nowin_in_table=int(sum(1 for m in np.array(keS)[nowin] if m in set(TE.m))))
    assert idn['raw_vec_vs_loop'] < 1e-12, idn
    assert idn['list_vs_e1alone'] < 1e-12, ('書き出した窓の list の順の RR が s3_e1alone の e1rr_R と違う', idn)
    log('identity (窓) 通過', idn)
    fold, fold_info = ev1_folds(E)
    TH0 = {}
    VS = ('base', 'OFF', 'RT_H', 'RT_Hn', 'RT_Hu', 'RT_Hk', 'RT_Hs', 'RT_Hp', 'RT_Hl', 'RT_Hg', 'RT_Hlr', 'RT_X', 'RT_HX',
          'ORC_list', 'ORC_raw', 'S_base', 'S_RT', 'S_OFF', 'ONE_raw',
          'dl_a', 'dl_b', 'sent_RT_H', 'sent_ORC')
    XRv = {v: {} for v in VS}
    PS = {}       # 腕 → RT_H の EV1 の seed ごとの p (ke の順)
    PA = {}       # 腕 → 腕ごとの p (ke の順、8 seed 平均) と use
    GAIN = {}; HAUC = {}; GL = {}; USE = {}; ACC = {}
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    # 守りの組の表 (腕に依らない部分)
    GT = {l: lane_tables(l) for l in GLANES}
    for r in (SPL[:1] if os.environ.get('P148_ONE') else SPL):
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            th = FX.theta_of(os.path.join(ARMS_R, nm, 'oof.pkl'))
            assert abs(th['theta_value'] - S34['theta'][nm]['R']['value']) < 1e-3, nm
            TH0[nm] = th['theta_value']
            # H: OOF の 8 seed 平均
            o = pickle.load(open(os.path.join(ARMS_R, nm, 'oof.pkl'), 'rb'))
            ixh = {(q, k): i for i, (q, k) in enumerate(zip(Xi.qid.astype(str), Xi.key))}
            pos_ = np.array([ixh[(str(q), k)] for q, k in zip(o['qid'], o['key'])])
            assert len(set(pos_)) == len(pos_) == len(Xi), (nm, 'H の OOF が inT を覆わない')
            sh = np.full(len(Xi), np.nan); rh = np.full(len(Xi), np.nan)
            sh[pos_] = np.mean([v[0] for v in o['oof'].values()], 0); rh[pos_] = np.mean([v[1] for v in o['oof'].values()], 0)
            FH = mol_feats(TH_, sh, drop_nosmiles=False).reindex(hmids)
            yh = (hlay == 'C2a').astype(int); wh = wts(hlay)
            # RT_Hk の賭け金: H の C の list (守りなし) の RR と raw の順の RR
            hr_off = c_off_rr(TH_, sh, Xi.y.values, hmids, drop_nosmiles=False)
            wk = np.abs(hr_raw - hr_off) * wh
            # EV1: 予測の 8 seed 平均
            pr = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb'))
            se = np.mean([pr['pred']['ev1'][x][0] for x in pr['seeds'][:8]], 0)
            FE = mol_feats(TE, se, drop_nosmiles=True).reindex(keS)
            a = FX.agg_arm(nm, th['theta_value'], ke, pr=pr)
            off, on = a['off'], a['on']
            my_off = c_off_rr(TE, se, ye, keS, drop_nosmiles=True)
            assert np.abs(my_off - off).max() < 1e-12, (nm, 'C の list の RR が agg_arm の off と違う', int((np.abs(my_off - off) > 1e-12).sum()))
            # 守りの組
            FG = {}
            for l in GLANES:
                Tg, yg, Wg = GT[l]
                sg = np.mean([pr['pred'][l][x][0] for x in pr['seeds'][:8]], 0)
                FG[l] = mol_feats(Tg, sg, drop_nosmiles=True)
            # ---- 学習と予測
            P = {}
            pm, g = fit_pred(FH, yh, wh, [FE] + [FG[l] for l in GLANES], F30)
            PS[nm] = pm[0]; GAIN[nm] = g
            if nm == 'NPX_r1_h0':
                _CACHE['feat_r1h0'] = (FH, FE)
            P['RT_H'] = pm[0].mean(0)
            pg = {l: pm[1 + i].mean(0) for i, l in enumerate(GLANES)}
            ph_tr, _ = fit_pred(FH, yh, wh, [FH], F30)
            HAUC[nm] = dict(in_sample=auc(yh, ph_tr[0].mean(0)))
            for k_, fs in (('RT_Hn', FSETS['n']), ('RT_Hs', FSETS['s']), ('RT_Hp', FSETS['p'])):
                P[k_] = fit_pred(FH, yh, wh, [FE], fs)[0][0].mean(0)
            P['RT_Hu'] = fit_pred(FH, yh, np.ones(len(yh)), [FE], F30)[0][0].mean(0)
            kk = wk > 0
            P['RT_Hk'] = fit_pred(FH[kk], yh[kk], wk[kk] / wk[kk].mean(), [FE], F30)[0][0].mean(0)
            P['RT_Hlr'] = fit_lr_pred(FH, yh, wh, FE, F30)
            # 記述の腕 RT_X・RT_HX (EV1 の交差、その腕の C が学んでいない分子だけ)
            Cx = C0 if h == 0 else C1_; nx = n0 if h == 0 else n1
            use = ~np.isin(E.key.values, list(Cx.train_np | set(nx)))
            elay = lay; ye_m = (elay == 'C2a').astype(int)
            pX = np.zeros(len(keS)); pHX = np.zeros(len(keS))
            hasF = FE.n.notna().values
            _CACHE[nm] = (off, rr_raw, hasF)
            for k in range(5):
                tr = use & (fold != k) & hasF; te = fold == k
                wtr = wts(elay[tr])
                pX[te] = fit_pred(FE[tr], ye_m[tr], wtr, [FE[te]], F30)[0][0].mean(0)
                FHX = pd.concat([FH, FE[tr]]); lhx = np.concatenate([hlay, elay[tr]])
                pHX[te] = fit_pred(FHX, (lhx == 'C2a').astype(int), wts(lhx), [FE[te]], F30)[0][0].mean(0)
            P['RT_X'] = pX; P['RT_HX'] = pHX
            for k_ in P:
                P[k_] = np.where(hasF, P[k_], 0.0)       # 表に行の無い分子は送らない (C の list も 0)
            send = {k_: P[k_] >= THR for k_ in P}
            RR = dict(base=on, OFF=off, ONE_raw=rr_raw)
            for k_ in ('RT_H', 'RT_Hn', 'RT_Hu', 'RT_Hk', 'RT_Hs', 'RT_Hp', 'RT_Hlr', 'RT_X', 'RT_HX'):
                RR[k_] = np.where(send[k_], rr_raw, off)
            RR['RT_Hl'] = np.where(send['RT_H'], rr_lst, off)
            RR['RT_Hg'] = np.where(send['RT_H'], rr_raw, on)
            c2a = elay == 'C2a'
            RR['ORC_list'] = np.where(c2a, rr_lst, off); RR['ORC_raw'] = np.where(c2a, rr_raw, off)
            # 見分けの損: ORC_raw − RT_H = (a) 送るべきでないのに送った + (b) 送るべきなのに送らなかった
            sH = send['RT_H']
            RR['dl_a'] = np.where(sH & ~c2a, off - rr_raw, 0.0); RR['dl_b'] = np.where(~sH & c2a, rr_raw - off, 0.0)
            RR['sent_RT_H'] = sH.astype(float); RR['sent_ORC'] = c2a.astype(float)
            assert np.allclose(RR['ORC_raw'] - RR['RT_H'], RR['dl_a'] + RR['dl_b'])
            # stack の上の 2 セル
            ps = pickle.load(open(os.path.join(STK, nm, 'pred.pkl'), 'rb'))
            Sk = pickle.load(open(os.path.join(STK, nm, 'h_es7.pkl'), 'rb'))
            shs = np.full(len(Xi), np.nan)
            for _, (ev, p_, r_) in Sk['es'].items():
                ii = np.array([ixh[(str(q), kk_)] for q, kk_ in zip(Sk['qid'][ev], Sk['key'][ev])])
                shs[ii] = p_
            assert np.isfinite(shs).all(), (nm, 'stack の H の OOF が inT を覆わない')
            FHs = mol_feats(TH_, shs, drop_nosmiles=False).reindex(hmids)
            b = FX.agg_arm(nm, th['theta_value'], ke, n=4, pr=ps)
            FEs = mol_feats(TE, b['s_bar'], drop_nosmiles=True).reindex(keS)
            pS = np.where(hasF, fit_pred(FHs, yh, wh, [FEs], F30)[0][0].mean(0), 0.0)
            RR['S_base'] = b['on']; RR['S_OFF'] = b['off']; RR['S_RT'] = np.where(pS >= THR, rr_raw, b['off'])
            rr[h] = RR
            # 送りの率と AUC (腕ごと、その腕で採点する分子)
            uu = use & hasF
            jal = uu & np.isin(elay, ['C2a', 'C2b']) & (src == 'j_alt'); dnp = uu & np.isin(elay, ['C2a', 'C2b']) & (src == 'dev_np')
            ACC[nm] = dict(auc_all=auc(ye_m[uu], P['RT_H'][uu]), auc_j_alt=auc(ye_m[jal], P['RT_H'][jal]), auc_dev_np=auc(ye_m[dnp], P['RT_H'][dnp]),
                           auc_RT_Hn=auc(ye_m[uu], P['RT_Hn'][uu]), auc_RT_X=auc(ye_m[uu], P['RT_X'][uu]),
                           auc_stack=auc(ye_m[uu], pS[uu]),
                           n_sent=int(sH.sum()), n_sent_use=int((sH & uu).sum()), n_use=int(uu.sum()),
                           n_sent_nowin=int((sH & nowin).sum()),
                           sent_rate_guard={l: float((pg[l] >= THR).mean()) for l in GLANES})
            PA[nm] = dict(p=P['RT_H'], pS=pS, use=use, send=sH)
            # 見分けの損の数 (層ごと、その腕で採点する分子)
            cnt = {}
            for v, sd_ in (('RT_H', sH), ('ORC_raw', c2a)):
                cnt[v] = {}
                for c in LAY:
                    k_ = (elay == c) & use
                    cnt[v][c] = dict(n=int(k_.sum()), sent=int((sd_ & k_).sum()),
                                     sent_gain=int((sd_ & k_ & (rr_raw > off)).sum()), sent_loss=int((sd_ & k_ & (rr_raw < off)).sum()),
                                     sent_ctop_ok=int((sd_ & k_ & (off == 1)).sum()), notsent_e1raw_ok=int((~sd_ & k_ & (rr_raw == 1)).sum()))
            GL[nm] = cnt
            # 守りの組の RR (層なし): RT_H − 基準
            gd = {}
            for l in GLANES:
              try:
                Tg, yg, Wg = GT[l]
                mids_g = list(FG[l].index)
                tr_g = truth_of(Tg.assign(y=yg))
                ag = FX.agg_arm(nm, th['theta_value'], mids_g, lane=l, pr=pr)
                rg = win_rr(Wg, tr_g, mids_g, 'raw')
                x = np.where(pg[l] >= THR, rg, ag['off'])
                gd[l] = dict(n=len(mids_g), sent=int((pg[l] >= THR).sum()), RT_minus_base=float((x - ag['on']).mean()),
                             base=float(ag['on'].mean()), off=float(ag['off'].mean()), raw=float(rg.mean()))
              except Exception as ex:  # 記述だけの併記。落ちたら「未測」と理由を残す (既定値で埋めない)
                gd[l] = dict(err=f'未測: {type(ex).__name__}: {ex}'[:300])
                log(nm, l, gd[l]['err'])
            ACC[nm]['guard_sets'] = gd
            log(nm, 'θ', round(th['theta_value'], 3), '送り', int(sH.sum()), 'AUC', round(ACC[nm]['auc_all'], 3),
                'D(RT_H−base) 腕', round(dw(RR['RT_H'] - on, elay), 4))
        for v in VS:
            XRv[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        USE[r] = (u0, u1)
    if os.environ.get('P148_ONE'):
        log('P148_ONE: 1 組だけ回して止める (配線の確かめ、書き出しなし)'); os.rmdir(EVD) if not os.listdir(EVD) else None; return
    XB = {v: np.mean([XRv[v][r] for r in SPL], 0) for v in VS}
    # ---- identity
    S = pd.read_parquet(os.path.join(PR, 'p136/s3_4/ev1_s3_4.parquet'))
    assert (S.molecule_id.astype(str).values == np.array(keS)).all()
    idn.update(theta=float(np.abs(XB['base'] - S.R.values).max()), off=float(np.abs(XB['OFF'] - S.R_off.values).max()),
               one_raw=float(np.abs(XB['ONE_raw'] - rr_raw).max()))
    assert idn['theta'] < 1e-12 and idn['off'] < 1e-12 and idn['one_raw'] < 1e-12, idn
    # ORC_list: 偵察の数え (s3_e1alone の列、層ごとの平均を重み和) で +0.0351
    orc_scout = np.where(L.layer.values == 'C2a', L.e1rr_R.values, L.R_off.values)
    idn['ORC_list_scout_formula'] = round(dw(orc_scout - L.R.values, L.layer.values), 5)
    idn['ORC_list_this'] = round(dw(XB['ORC_list'] - XB['base'], lay), 5)
    assert abs(idn['ORC_list_this'] - 0.0351) <= 0.005, ('ORC_list が偵察の +0.0351 から外れる', idn)
    idn['ORC_list_within_0p001'] = abs(idn['ORC_list_this'] - 0.0351) <= 0.001
    log('identity 通過', idn)
    # ---- 読み
    rd = {}
    pairs = [(v, 'base') for v in ('RT_H', 'RT_Hn', 'RT_Hu', 'RT_Hk', 'RT_Hs', 'RT_Hp', 'RT_Hl', 'RT_Hg', 'RT_Hlr', 'RT_X', 'RT_HX',
                                   'ORC_list', 'ORC_raw', 'OFF', 'S_base', 'S_RT')] + [('S_RT', 'S_base'), ('RT_H', 'OFF'), ('S_base', 'S_OFF')]
    for x, a_ in pairs:
        rd[f'{x}-{a_}'] = S2.pair_read(E, XB[x], XB[a_], cells, lay, XRv[x], XRv[a_], TAU)
        rd[f'{x}-{a_}']['cells'] = {c: round(v, 5) for c, v in FX.s1_points(XB[x], XB[a_], cells, lay).items() if '|' in c}
        log(x, '−', a_, {c: (rd[f'{x}-{a_}'][c]['pt'], rd[f'{x}-{a_}'][c]['lo'], rd[f'{x}-{a_}'][c]['hi']) for c in ('C1', 'C2a', 'C2b', 'D_EV1x')})
    # τ_R: 8 seed を 4/4 に分ける 35 通り
    dif = []
    for A in itertools.combinations(SEEDS, 4):
        if 0 not in A:
            continue
        B = [s_ for s_ in SEEDS if s_ not in A]
        xa = {r: {h: np.where(_CACHE[f'NPX_{r}_h{h}'][2], PS[f'NPX_{r}_h{h}'][list(A)].mean(0), 0.0) for h in (0, 1)} for r in SPL}
        xb = {r: {h: np.where(_CACHE[f'NPX_{r}_h{h}'][2], PS[f'NPX_{r}_h{h}'][B].mean(0), 0.0) for h in (0, 1)} for r in SPL}
        dif.append((A, xa, xb))
    TAU_R = tau_r(dif, E, cells, lay, ke)
    tau_used = TAU['D_EV1x'] if TAU_R <= 0.0011 else float(np.sqrt(TAU['D_EV1x'] ** 2 + TAU_R ** 2))
    main_ = S2.pair_read(E, XB['RT_H'], XB['base'], cells, lay, XRv['RT_H'], XRv['base'], dict(TAU, D_EV1x=tau_used))
    m = main_['D_EV1x']
    sent_tot = sum(ACC[nm]['n_sent_use'] for nm in ACC); n_tot = sum(ACC[nm]['n_use'] for nm in ACC)
    if sent_tot == 0 or sent_tot == n_tot:
        vk = 'invalid'
    elif m['lo'] > 0 and m['pt'] >= 0.0022:
        vk = 'positive'
    elif m['hi'] < 0:
        vk = 'stop'
    else:
        vk = 'tie'
    # 併記
    from casmi import zpopw as ZP, farband as FB
    zp = {k: ZP.read(E.molecule_id, lay, XB[k], XB[a_], extra_from=rd[f'{k}-{a_}'])
          for k, a_ in (('RT_H', 'base'), ('S_RT', 'S_base'), ('ORC_raw', 'base'), ('RT_Hn', 'base'))}
    XF = pd.DataFrame(dict(molecule_id=E.molecule_id.astype(str).values, layer=lay, RT_H=XB['RT_H'], base=XB['base']))
    fb = FB.band_contrast(XF, 'RT_H', 'base')
    # 正解の知名度の 3 帯
    tp = TE.assign(y=ye)[ye].groupby('m')['pop'].max().reindex(keS).values
    band = pd.cut(tp, [-np.inf, 3.75, 6.03, np.inf], labels=['low', 'mid', 'high'])
    popb = {}
    for k in ('RT_H', 'ORC_raw', 'S_RT'):
        a_ = 'S_base' if k == 'S_RT' else 'base'
        d = XB[k] - XB[a_]
        popb[k] = {bb: dict(n=int((band == bb).sum()), D=round(float(sum(W[c] * d[(band == bb) & (lay == c)].mean() for c in LAY)), 5),
                            **{c: round(float(d[(band == bb) & (lay == c)].mean()), 5) for c in LAY}) for bb in ('low', 'mid', 'high')}
    ratio3 = {k: {f'{wa}:{wb}': round(dw(XB[k] - XB[a_], lay, wa, wb), 5) for wa, wb in ((0.2, 0.4), (0.3, 0.3), (0.4, 0.2))}
              for k, a_ in (('RT_H', 'base'), ('ORC_raw', 'base'), ('S_RT', 'S_base'), ('RT_Hn', 'base'))}
    dl = {c: dict(total=round(float((XB['ORC_raw'] - XB['RT_H'])[lay == c].mean()), 5), a_sent_wrong=round(float(XB['dl_a'][lay == c].mean()), 5),
                  b_notsent_C2a=round(float(XB['dl_b'][lay == c].mean()), 5)) for c in LAY}
    for c in LAY:
        assert abs(dl[c]['total'] - dl[c]['a_sent_wrong'] - dl[c]['b_notsent_C2a']) < 2e-5, (c, dl[c])
    dl['D'] = dict(total=round(dw(XB['ORC_raw'] - XB['RT_H'], lay), 5), a=round(dw(XB['dl_a'], lay), 5), b=round(dw(XB['dl_b'], lay), 5))
    sent_rate = {c: round(float(XB['sent_RT_H'][m_].mean()), 4) for c, m_ in
                 (('C1', lay == 'C1'), ('C2a', lay == 'C2a'), ('C2b', lay == 'C2b'), ('np', cells['np'][0]), ('unused', cells['unused'][0]))}
    cnt_mean = {v: {c: {x: round(float(np.mean([GL[nm][v][c][x] for nm in GL])), 2) for x in GL[next(iter(GL))][v][c]} for c in LAY}
                for v in ('RT_H', 'ORC_raw')}
    guard = {l: {x: round(float(np.mean([ACC[nm]['guard_sets'][l][x] for nm in ACC])), 5) for x in ('n', 'sent', 'RT_minus_base', 'base', 'off', 'raw')}
             for l in GLANES}
    aucs = {k: round(float(np.mean([ACC[nm][k] for nm in ACC if ACC[nm][k] is not None])), 4)
            for k in ('auc_all', 'auc_j_alt', 'auc_dev_np', 'auc_RT_Hn', 'auc_RT_X', 'auc_stack')}
    gain = pd.DataFrame(GAIN).mean(1).sort_values(ascending=False)
    dist = dist_table(list(gain.index[:8]), TH_, TE, hmids, hlay, keS, lay)
    # 147 の B の上の 2 セル (保存物が出てから)
    b147 = os.path.join(PR, 'p147/keep_for_p148')
    b147_state = '未測 (p147-rule-keep-for-p148 の保存物が未着)' if not os.path.exists(b147) else '保存物あり (別の段で回す)'
    # 検出力の登録し直し (正規近似、SE = 主の s)
    from scipy.stats import norm
    sE = m['s']
    power = {f'{d_:+.3f}': dict(pass_gate=round(float(1 - norm.cdf((0 - d_) / sE - 1.96)), 4),
                                positive=round(float(1 - norm.cdf(max((0.0022 - d_) / sE, (0 - d_) / sE + 1.96))), 4))
             for d_ in (0.0, 0.0025, 0.005, 0.008)}
    # 分子ごとの表 (git 外)
    pd.DataFrame(dict(molecule_id=keS, layer=lay, source=src, fold=fold, **{v: XB[v] for v in VS})).to_parquet(os.path.join(OUTP, 'ev1_mol.parquet'), index=False)
    pickle.dump(dict(PS=PS, PA=PA), open(os.path.join(OUTP, 'p.pkl'), 'wb'))
    rep = dict(id='p148-s1', prop='PROP-148', rule='experiments/evidence/p148-rule/rule.json', pythonhashseed=os.environ.get('PYTHONHASHSEED'),
               verdict_key=vk, main=main_, tau=dict(tau_C=TAU['D_EV1x'], tau_R=round(TAU_R, 6), used=round(tau_used, 6)),
               identity=idn, folds=fold_info, reads=rd, zpopw={k: dict(D=v['D_EV1'], Dw=v['D_EV1w'], line=ZP.summary_line(v)) for k, v in zp.items()},
               farband=dict(line=FB.summary_line(fb), raw=fb), pop_bands=popb, layer_ratio_3=ratio3, disc_loss=dl, sent_rate=sent_rate,
               counts=cnt_mean, guard_sets=guard, auc=aucs, h_auc_in_sample=round(float(np.mean([v['in_sample'] for v in HAUC.values()])), 4),
               gain_top8=[[k, round(float(v), 2)] for k, v in gain.iloc[:8].items()], dist=dist, theta=TH0,
               levels={v: FX.lvx(XB[v], {c: lay == c for c in LAY}) for v in VS if not v.startswith(('dl_', 'sent_'))},
               b147=b147_state, power_reregistered=power, per_arm=ACC, secs=round(time.time() - T0, 1))
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('verdict', vk, m)


_CACHE = {}


def tau_r(dif, E, cells, lay, ke):
    """τ_R: seed の 4/4 の分け 35 通りで RT_H の EV1 の D の差の RMS / √2。腕ごとの off・raw は ev1_mol 用に保存した物を使う"""
    out = []
    for A, xa, xb in dif:
        va = {}; vb = {}
        for r in SPL:
            C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
            ss = FX.seal_sets()['near']
            n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
            ra = {}; rb = {}
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                off, raw, _ = _CACHE[nm]
                ra[h] = np.where(xa[r][h] >= THR, raw, off); rb[h] = np.where(xb[r][h] >= THR, raw, off)
            va[r] = FX.combine(E, ra[0], ra[1], C0, C1_, n0, n1)[0]; vb[r] = FX.combine(E, rb[0], rb[1], C0, C1_, n0, n1)[0]
        a_ = np.mean([va[r] for r in SPL], 0); b_ = np.mean([vb[r] for r in SPL], 0)
        out.append(FX.s1_points(a_, b_, cells, lay)['D_EV1x'])
    assert len(out) == 35, len(out)
    return float(np.sqrt(np.mean(np.square(out))) / np.sqrt(2))


def dist_table(cols, THf, TE, hmids, hlay, keS, lay):
    """gain の上位 8 列の H・EV1 の層ごとの分位 (10・50・90%) と KS (NPX_r1_h0 の C の点で作った要約)"""
    from scipy.stats import ks_2samp
    FH, FE = _CACHE['feat_r1h0']
    out = {}
    for c in cols:
        out[c] = {}
        for l in LAY:
            a = FH[c].values[hlay == l]; b = FE[c].values[lay == l]
            a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
            q = lambda v: [round(float(x), 4) for x in np.quantile(v, [0.1, 0.5, 0.9])] if len(v) else None  # noqa: E731
            ks = float(ks_2samp(a, b).statistic) if len(a) and len(b) else None
            out[c][l] = dict(H=q(a), EV1=q(b), KS=round(ks, 3) if ks is not None else None, nH=int(len(a)), nE=int(len(b)))
    out['_big_shift'] = sorted({c for c in cols for l in LAY if (out[c][l]['KS'] or 0) > 0.3})
    return out


if __name__ == '__main__':
    main()
