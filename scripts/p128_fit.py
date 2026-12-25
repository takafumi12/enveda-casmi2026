"""PROP-128 段 1 の規則の凍結と段 2 の学習・判定 (.venv、CPU)。p123_fit の h_table・weights・qrr・agg_feats・auc・boot_ci を
δ の表 (data/processed/p128/feat) に向けて再利用する (P.FEAT120・P.FEATC を差し替え、9 lane の表は既に A′ の差し替え後なので
aprime_swap を掛けない)。
  --stage freeze : panel の点 (順位・RR) を見る前に固定する物を全部 → experiments/evidence/p128-rule/rules.json (上書き禁止)
                   腕・列の一覧 (δ = 共通 23 + e1__ 121 (xs_* 8 を除く) + M6 6 = 150)・単調制約のベクトル・木の数 (H の内側の早期停止、
                   seed 7 の 5 割りの中央値、腕ごと)・δ_thin の ranker (A の集合の窓で学び直す e1 の点)・分子で一定の列 (δ_noconst)・
                   論点 5 の層の目印の読み (G0e の AUC と jnp_c1 の P(C2)、δ − β″_abs > +0.03 か)・H の 5 割りの OOF (8 seed) による
                   予測の登録し直し (論点 11、傾き p123-s0/slopes.json fixed)・θ の格子 (δ の H の OOF の raw の差の分位)・
                   行 (§3.4)・LB の腕の規則 (論点 9)・H-src ① (配線) と ② (記述) → 分子ごとの OOF は data/processed/p128/fit/ (git 外)
  --stage run    : 段 2。腕 × 8 seed を H 全体で学び 9 lane・J を採点、δ の守り (θ の格子) → experiments/evidence/p128-s1/s1.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p128_fit.py --stage freeze
"""
import argparse, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p123_fit as P  # noqa: E402
import p120_fit as FT  # noqa: E402
from p120_feat import A_FEATS, F_HP, F_GLICE, F_PATH  # noqa: E402

PR = P.PR
FEAT = os.path.join(PR, 'p128/feat')
P.FEAT120 = FEAT; P.FEATC = FEAT                 # h_table が h.parquet・h_c1.parquet を δ の表から読む
EVR = os.environ.get('P128_EVR', os.path.join(ROOT, 'experiments/evidence/p128-rule'))
OUT = os.environ.get('P128_OUT', os.path.join(PR, 'p128/fit'))
SMOKE = os.environ.get('P128_SMOKE') == '1'       # 試し: 問いを 1/8 に・seed 2 本 (P128_EVR・P128_OUT を scratchpad に)
SEEDS8 = [7, 17] if SMOKE else P.SEEDS8
THIN_SEEDS = [7] if SMOKE else [7, 17, 27, 37]
COMMON = A_FEATS + F_HP + F_GLICE                 # 源に依らない 23 列 (β″_abs と同じ値・同じ制約)
M6 = ['gl_mrank', 'gl_mgap', 'ice_mrank', 'ice_mgap', 'frag_mrank', 'frag_mz']
THIN3 = ['e1t_raw', 'e1t_rank', 'e1t_gap']
LANES9 = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1']
HSRC_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2']   # f_pool が A′ に在る 8 lane
AUC_LANES = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32']                                            # H-src ② (C1・C2a の lane)
LIBAN_PFX = ('lib_', 'ap', 'a1', 'best_tan', 'top_tan', 'mean_tan', 'top_sim', 'n_analog_hi', 'tan_zero_shift', 'agree_',
             'analog_struct__')
T0 = time.time()


def log(*a):
    print(f'[p128 fit {time.time()-T0:.0f}s]', *a, flush=True)


def e1cols(cols):
    return [c for c in cols if c.startswith('e1__') and not c.startswith('e1__xs_')]


def is_liban(c):
    b = c[4:] if c.startswith('e1__') else c
    return b.startswith(LIBAN_PFX) or b in ('lib_x_fz', 'ap_x_fz')


def mono_vec(feats):
    """共通 23 列は p123_fit.mono と同じ、他は 0 (名前の照合で決めない: 一覧の位置で作る)"""
    v = []
    for f in feats:
        v.append(P.mono([f])[0] if f in COMMON else 0)
    return v


def prm(feats, seed, mv):
    p = FT.prm(feats, seed)
    assert len(mv) == len(feats)
    p['monotone_constraints'] = list(mv)
    return p


def train(T, feats, mv, seed, n, V=None):
    import lightgbm as lgb
    dtr = lgb.Dataset(T[feats], T.y.astype(int), weight=P.weights(T), free_raw_data=False)
    if V is None:
        return lgb.train(prm(feats, seed, mv), dtr, num_boost_round=n)
    dva = lgb.Dataset(V[feats], V.y.astype(int), weight=P.weights(V), reference=dtr)
    L = FT.lgbm_rules()
    return lgb.train(prm(feats, seed, mv), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                     callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])


def thin_cols(F, raw, grp):
    F = F.copy()
    F['e1t_raw'] = raw
    g = F.groupby(grp, sort=False).e1t_raw
    F['e1t_rank'] = g.rank(ascending=False, method='min')
    F['e1t_gap'] = F.e1t_raw - g.transform('max')
    return F


def thin_ranker_oof(X, base, E1):
    """δ_thin の e1 の点: e1 の ranker を A の集合の窓の 121 列で学び直す (C と同じ割り X.f、重み・params は C と同じ、単調 0)。
    木の数 = seed 7 の 5 割りの早期停止の中央値、OOF は固定の木で 4 seed の raw の平均"""
    T = X[base].reset_index(drop=True)
    mv = [0] * len(E1)
    nb = []
    for k in range(5):
        bst = train(T[T.f != k], E1, mv, 7, None, V=T[T.f == k])
        nb.append(int(bst.best_iteration))
    n = int(np.median(nb))
    raw = np.full(len(X), np.nan)
    for k in range(5):
        tr = T[T.f != k]
        ev = np.where((X.f == k).values)[0]
        r = np.mean([train(tr, E1, mv, sd, n).predict(X.iloc[ev][E1], raw_score=True) for sd in THIN_SEEDS], axis=0)
        raw[ev] = r
    log('thin ranker', n, nb)
    return raw, dict(n_trees=n, n_trees_by_fold=nb, seeds=THIN_SEEDS, feats=E1, split='crc32(cid) % 5 (C と同じ X.f)',
                     lanes_j='H の base 全体で学んだ ranker (同じ木の数・4 seed の raw の平均) の点')


def const_cols(X, base, E1):
    """分子で一定の e1 の列: H の base の問いの 99% 以上で問いの中の値が 1 種類 (NaN は 1 つの値として数える)"""
    T = X[base]
    out = []
    for c in E1:
        nu = T[c].fillna(-9.87e9).groupby(T.qid).nunique()
        if float((nu <= 1).mean()) >= 0.99:
            out.append(c)
    return out


def ranked_oof(X, rows, prob, raw):
    from c127.guard import ranked_table, _info
    F = X[rows]
    D = pd.DataFrame(dict(m=F.qid.values, s=prob[F.index], r=raw[F.index], a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                          e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values))
    R = ranked_table(D, drop_nosmiles=False)
    return R, _info(R)


def layer_marker(X, base, feats_by_arm):
    """論点 5: G0e (H の問いの分子単位の集約で C1 vs C2 の 5 割りの AUC、3 seed) と jnp_c1 の P(C2) (H 全体で学んだ分類器、3 seed)"""
    import lightgbm as lgb
    J = pd.read_parquet(os.path.join(FEAT, 'jnp_c1.parquet'))
    J['molecule_id'] = J.molecule_id.astype(str); J['qid'] = J.molecule_id; J['layer'] = 'C1'; J['f'] = -1
    out = {}
    pr = lambda sd: dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,  # noqa: E731
                         bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1,
                         num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    for nm, cols in feats_by_arm.items():
        A, meta = P.agg_feats(X, base, cols)
        y = (meta.layer == 'C1').values
        AJ, _ = P.agg_feats(J, pd.Series(True, index=J.index), cols)
        AJ = AJ[A.columns]
        aucs, pj = [], []
        for sd in (7, 17, 27):
            p = np.full(len(A), np.nan)
            for k in range(5):
                tr, va = (meta.f != k).values, (meta.f == k).values
                m = lgb.train(pr(sd), lgb.Dataset(A[tr], y[tr].astype(int)), num_boost_round=200)
                p[va] = m.predict(A[va])
            aucs.append(P.auc(y, p))
            m = lgb.train(pr(sd), lgb.Dataset(A, y.astype(int)), num_boost_round=200)
            pj.append(1 - m.predict(AJ))
        pj = np.mean(pj, 0)
        out[nm] = dict(n_q=int(len(A)), n_c1=int(y.sum()), n_feats=int(A.shape[1]), auc_by_seed=aucs, auc=float(np.mean(aucs)),
                       jnp_c1=dict(n=int(len(AJ)), pc2_mean=float(pj.mean()), frac_pc2_gt05=float((pj > 0.5).mean())))
        log('layer marker', nm, out[nm]['auc'], out[nm]['jnp_c1'])
    return out


def hsrc(F_D, E1):
    """H-src ① (配線): lib 系・analog 系を除いた新しい列 (e1__・M6) の欠けの割合が f_pool の真偽で違わない (f_pool の両方が居る分子の中)。
    ② (記述): C1・C2a の lane の正解でない行で f_pool を当てる AUC (分子の 5 割り、小さい木) の δ の列 − 共通 23 列"""
    import lightgbm as lgb
    newc = [c for c in E1 + M6 if not is_liban(c)]
    Fs = []
    for l in HSRC_LANES:
        F = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        A = pd.read_parquet(os.path.join(PR, 'p121/a0/A', f'{l}.parquet'), columns=['molecule_id', 'key', 'f_pool'])
        A['molecule_id'] = A.molecule_id.astype(str)
        M = F[['molecule_id', 'key']].merge(A, on=['molecule_id', 'key'], how='left', validate='many_to_one')
        assert len(M) == len(F) and M.f_pool.notna().all(), (l, 'f_pool の引き当て漏れ')
        F['f_pool'] = M.f_pool.values.astype(bool); F['lane'] = l
        Fs.append(F)
    F = pd.concat(Fs, ignore_index=True)
    both = F.groupby(['lane', 'molecule_id']).f_pool.transform('nunique') == 2
    G = F[both]
    na_t = G[G.f_pool][newc].isna().mean(); na_f = G[~G.f_pool][newc].isna().mean()
    d = (na_t - na_f).abs()
    one = dict(n_rows=int(len(G)), n_mol=int(G.groupby(['lane', 'molecule_id']).ngroups), n_cols=len(newc), line=0.01,
               max_abs=float(d.max()), over=sorted([(c, round(float(na_t[c]), 4), round(float(na_f[c]), 4)) for c in d.index[d > 0.01]]),
               pass_=bool(d.max() <= 0.01))
    # M6 の欠けは共通 23 列の gl・ice・frag の欠けの写し (β″_abs も同じ欠けを持つ) か: 欠けの形が一致すれば構造の理由として記録
    src6 = dict(gl_mrank='gl', gl_mgap='gl', ice_mrank='ice', ice_mgap='ice', frag_mrank='frag', frag_mz='frag')
    one['m6_na_extra_frac'] = {c: float((F[c].isna() & F[s_].notna()).mean()) for c, s_ in src6.items()}
    one['m6_na_equal_src'] = {c: bool((F[c].notna() | F[s_].isna()).all() and one['m6_na_extra_frac'][c] <= 0.001) for c, s_ in src6.items()}
    one['src_na_diff'] = {s_: float(abs(G[G.f_pool][s_].isna().mean() - G[~G.f_pool][s_].isna().mean())) for s_ in ('gl', 'ice', 'frag')}
    e1d = d[[c for c in newc if c.startswith('e1__')]]
    one['e1_max_abs'] = float(e1d.max()); one['e1_pass'] = bool(e1d.max() <= 0.01)
    one['explained'] = bool(one['e1_pass'] and all(one['m6_na_equal_src'].values()) and all(c in M6 for c, _, _ in one['over']))
    one['note'] = ('線を超えた列が M6 だけで、その欠けが共通 23 列 (β″_abs と同じ) の gl・ice・frag の欠けと同じ形なら、'
                   'δ が足した欠けでない (構造の理由: GL/ICE/frag の点が無い候補は β″_abs でも欠け) と記録して進む')
    log('H-src ①', one['max_abs'], len(one['over']))
    # ②
    Z = F[F.lane.isin(AUC_LANES) & ~F.y.astype(bool)].reset_index(drop=True)
    fold = Z.molecule_id.map(lambda m: zlib.crc32(m.encode()) % 5).values
    y = Z.f_pool.values

    def auc_of(cols):
        p = np.full(len(Z), np.nan)
        for k in range(5):
            tr, va = fold != k, fold == k
            m = lgb.train(dict(objective='binary', num_leaves=7, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.8,
                               bagging_fraction=0.8, bagging_freq=1, seed=7, deterministic=True, force_row_wise=True, verbose=-1,
                               num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '8'))),
                          lgb.Dataset(Z.loc[tr, cols], y[tr].astype(int)), num_boost_round=200)
            p[va] = m.predict(Z.loc[va, cols])
        return P.auc(y, p)
    a0 = auc_of(COMMON)
    nolib = [c for c in F_D if c in COMMON or not is_liban(c)]
    aa, ab = auc_of(F_D), auc_of(nolib)
    two = dict(n_rows=int(len(Z)), frac_pool=float(y.mean()), auc_common23=a0, auc_delta_all=aa, auc_delta_nolib=ab,
               dauc_a=aa - a0, dauc_b=ab - a0, line=0.02, a_minus_b=aa - ab)
    two['reading'] = ('源の印は増えていない (② (b) ≤ 0.02)' if two['dauc_b'] <= 0.02 else 'δ は源の印を言い換えた (② (b) > 0.02)')
    if two['dauc_b'] > 0.02:
        bund = {}
        for nm, pf in (('fp_fz', ('e1__fz', 'e1__fp_', 'e1__model_views__')), ('frag', ('e1__fr_', 'e1__sf_', 'e1__frag2__')),
                       ('fragnet', ('e1__fragnet__',)), ('formula_mass', ('e1__formula', 'e1__n_formula', 'e1__mass_', 'e1__n_heavy')),
                       ('m6', tuple(M6))):
            cs = [c for c in nolib if not c.startswith(pf)]
            bund[nm] = dict(n_drop=len(nolib) - len(cs), dauc_drop=ab - auc_of(cs))
        two['bundles'] = bund
    log('H-src ②', two)
    return dict(one=one, two=two)


def stage_freeze():
    os.makedirs(EVR, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    p = os.path.join(EVR, 'rules.json')
    assert not os.path.exists(p), f'{p} は書き済み (上書きしない)'
    assert SMOKE or 'scratchpad' not in EVR
    X, base, cnt = P.h_table()
    t123 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-rule/trees.json')))
    assert cnt == t123['arms']['b2_abs']['queries'], ('学習の問いが β″_abs と違う', cnt)
    assert sum(cnt.values()) == 1143
    if SMOKE:
        base = base & (X.qid.map(lambda q: zlib.crc32(q.encode()) % 8) == 0)
    E1 = e1cols(X.columns)
    assert len(E1) == 121 and not any('xs_' in c for c in E1)
    F_D = COMMON + E1 + M6
    assert len(F_D) == 150 and len(set(F_D)) == 150
    assert not (set(F_D) & set(F_PATH + ['pop', 'n_B'])), 'H4: 経路の点・由来の列が特徴に入っている'
    for c in F_D:
        assert c in X.columns, c
        assert np.isfinite(X.loc[base, c].fillna(0).values).all(), ('無限の値', c)
    mv_d = mono_vec(F_D)
    assert mv_d[:23] == P.mono(COMMON) and not any(mv_d[23:])
    KC = const_cols(X, base, E1)
    F_NC = [c for c in F_D if c not in KC]
    raw_thin, thin = thin_ranker_oof(X, base, E1)
    X = thin_cols(X, raw_thin, 'qid')
    F_TH = COMMON + THIN3
    base_qp = X.use & X.in_pos
    cnt_qp = {ly: int(n) for ly, n in X[base_qp].groupby('layer').qid.nunique().items()}
    ARMS = {
        'delta': dict(feats=F_D, rows='base', role='主'),
        'delta_thin': dict(feats=F_TH, rows='base', role='記述: 欠けを埋めるだけ (e1 の点 = A の集合の窓で学び直した ranker の OOF)'),
        'delta_qp': dict(feats=F_D, rows='base_qp', role='記述: 学習の問い +noe1・gen51'),
        'delta_noconst': dict(feats=F_NC, rows='base', role='記述: 分子で一定の e1 の列を除く (層の目印の効き)'),
        'b2_abs': dict(feats=P.F_ABS, rows='base', role='主の相手 (保存の ranks を使う。ここでは H の identity と OOF の相手)'),
    }
    rowsel = dict(base=base, base_qp=base_qp)
    # 木の数 (p123 stage_rule と同じ: seed 7・5 割りの早期停止の中央値)
    trees = {}
    for a, c in ARMS.items():
        T = X[rowsel[c['rows']]].reset_index(drop=True)
        mv = mono_vec(c['feats'])
        nb = []
        for k in range(5):
            bst = train(T[T.f != k], c['feats'], mv, SEEDS8[0], None, V=T[T.f == k])
            nb.append(int(bst.best_iteration))
        trees[a] = dict(n_trees=int(np.median(nb)), n_trees_by_fold=nb, spread=float(max(nb) / max(min(nb), 1)))
        log('trees', a, trees[a])
    assert SMOKE or trees['b2_abs']['n_trees'] == t123['arms']['b2_abs']['n_trees'], ('H1: β″_abs の木の数が p123 と違う', trees['b2_abs'])
    # H の 5 割りの OOF (g0d と同じ: 割りごとの早期停止、8 seed) — δ と β″_abs
    lay = X[base].drop_duplicates('qid').set_index('qid').layer
    T = X[base].reset_index(drop=True)
    oof = {}
    for a in ('delta', 'b2_abs'):
        feats = ARMS[a]['feats']; mv = mono_vec(feats)
        oof[a] = {}
        for sd in SEEDS8:
            pr_, rw_ = np.full(len(X), np.nan), np.full(len(X), np.nan)
            for k in range(5):
                bst = train(T[T.f != k], feats, mv, sd, None, V=T[T.f == k])
                ev = X.index[base & (X.f == k)]
                pr_[ev] = bst.predict(X.loc[ev, feats], num_iteration=bst.best_iteration)
                rw_[ev] = bst.predict(X.loc[ev, feats], num_iteration=bst.best_iteration, raw_score=True)
            oof[a][sd] = (pr_, rw_)
            q = P.qrr(X, pd.Series(pr_, index=X.index), base)
            log('oof', a, sd, {ly: round(float(q[lay.index[lay == ly]].mean()), 4) for ly in ('C1', 'C2a', 'C2b')})
    pickle.dump(dict(oof=oof, qid=X.qid.values, base=base.values, raw_thin=raw_thin), open(os.path.join(OUT, 'oof.pkl'), 'wb'))
    Q = {a: {sd: P.qrr(X, pd.Series(oof[a][sd][0], index=X.index), base) for sd in SEEDS8} for a in oof}
    h_oof = {a: {ly: float(np.mean([Q[a][sd][lay.index[lay == ly]].mean() for sd in SEEDS8])) for ly in ('C1', 'C2a', 'C2b')} for a in Q}
    dl = {}
    Dm = {}
    for ly in ('C1', 'C2a', 'C2b'):
        qs = lay.index[lay == ly]
        d = np.stack([(Q['delta'][sd][qs] - Q['b2_abs'][sd][qs]).values for sd in SEEDS8])
        Dm[ly] = d
        dl[ly] = P.boot_ci(d, seed=1)
    log('H の OOF の δ − β″_abs', json.dumps(dl, default=float))
    # 層の目印 (論点 5)
    LM = layer_marker(X, base, {'delta': F_D, 'b2_abs': P.F_ABS})
    pc2_d = LM['delta']['jnp_c1']['pc2_mean'] - LM['b2_abs']['jnp_c1']['pc2_mean']
    neg = bool(pc2_d > 0.03)
    # 予測の登録し直し (論点 11)
    sl = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-s0/slopes.json')))['fixed']
    sa, sb = float(sl['C2a']), float(sl['C2b'])
    P2 = (-0.015 if neg else -0.005)
    rng = np.random.default_rng(3)
    da, db = Dm['C2a'].mean(0), Dm['C2b'].mean(0)
    ba = da[rng.integers(0, len(da), size=(2000, len(da)))].mean(1); bb = db[rng.integers(0, len(db), size=(2000, len(db)))].mean(1)
    P3, P4 = sa * float(da.mean()), sb * float(db.mean())
    P1 = 0.2 * P2 + 0.3 * P3 + 0.3 * P4
    se = float((0.3 * sa * ba + 0.3 * sb * bb).std())
    ps = 0.3 * sa * Dm['C2a'].mean(1) + 0.3 * sb * Dm['C2b'].mean(1)
    tau = float(ps.std(ddof=1) / np.sqrt(8))
    c1w = 0.2 * 0.05 / 2 / 1.96                           # C1 の幅 −0.04〜+0.01 (0.05) を s に入れる
    s_fc = float(np.sqrt(se ** 2 + tau ** 2 + c1w ** 2))
    from scipy.stats import norm
    rowp = {}
    for s in (0.008, 0.014):
        rowp[str(s)] = dict(row1=float(1 - norm.cdf((max(0.004, 1.96 * s) - P1) / s)),
                            row3=float(norm.cdf((-1.96 * s - P1) / s)))
        rowp[str(s)]['row2'] = 1 - rowp[str(s)]['row1'] - rowp[str(s)]['row3']
    fc = dict(P1=dict(d=P1, lo=P1 - 1.96 * s_fc, hi=P1 + 1.96 * s_fc, se_h=se, tau_h=tau, c1_width_s=c1w,
                      formula='0.2·P2 + 0.3·s_C2a·ΔC2a_H + 0.3·s_C2b·ΔC2b_H'),
              P2=dict(d=P2, lo=-0.04, hi=0.01, reading='負の側 (層の目印 > +0.03)' if neg else '起案の値 (層の目印 ≤ +0.03)'),
              P3=dict(d=P3, slope=sa, dH=float(da.mean())), P4=dict(d=P4, slope=sb, dH=float(db.mean())),
              P5=dict(D3=0.043 + P1, D3_tt=0.029 + 0.2 * ((-0.01 if neg else 0.005) + 0.0) / 2 + 0.3 * P3 + 0.3 * P4,
                      D3_x2a=0.017 + 0.2 * P2 + 0.3 * P4, base='β″_abs − v5 の +0.043 / +0.029 / +0.017 [実測] + δ − β″_abs の同じ層'),
              P6=dict(d=(-0.01 if neg else 0.005), lo=-0.04, hi=0.02), P7=dict(d=0.0, lo=-0.02, hi=0.02),
              P9=dl, row_prob=rowp, slopes=dict(C2a=sa, C2b=sb, src='p123-s0/slopes.json fixed'),
              agree_rate=dict(main=0.50, note='主の学習の問いと重みは β″_abs と同じ (PROP-126 §8.2 の 0.50 のまま)'))
    log('forecast', json.dumps(fc['P1'], default=float), fc['P2']['reading'])
    # θ の格子: δ の H の OOF (8 seed の確率・raw の平均 = まとめた C) の「C の 1 位 − e1 の元の 1 位」の raw の差、e の pos ≥ 2 の問い
    pm = np.mean([oof['delta'][sd][0] for sd in SEEDS8], 0); rm = np.mean([oof['delta'][sd][1] for sd in SEEDS8], 0)
    R, info = ranked_oof(X, base, pm, rm)
    g = info.gap[(info.e_pos >= 2) & info.gap.notna()]
    qv = {f'q{int(q*100)}': float(np.quantile(g, q)) for q in (0.25, 0.5, 0.75, 0.9)}
    grid = [0.0, qv['q25'], qv['q50'], qv['q75'], qv['q90'], float('inf')]
    th = dict(grid=grid, labels=['0', 'q25', 'q50', 'q75', 'q90', 'inf'], quantiles=qv, n_q_epos_ge2=int(len(g)), n_q=int(len(info)),
              n_q_no_e=int((info.e_pos == 0).sum()), gap_min=float(g.min()), source='δ の H の OOF のまとめた C (8 seed の確率・raw の平均)',
              half='正解の metric key (表の y の行の mkey、複数なら辞書順の最初) の crc32 % 2: 0 = 選ぶ半分・1 = 読む半分。'
                   '正解が集合に居ない分子 (守りで RR が動かない) は crc32(molecule_id) % 2 で数だけ揃える',
              choose='選ぶ半分の (δ+守り − δ) の D3_tt が最大の θ (同点は小さい θ = 格子の先)。D3_tt = 0.2·(J-c1np + J-c1x)/2 + 0.3·C2a + 0.3·C2b',
              guard='c127.guard (PROP-127 と同じ版) を各 seed の (確率, raw) に掛け、分子の RR を 8 seed で平均 (p126_s0 と同じ)。'
                    'LB の実物 (まとめた C = 8 seed の確率・raw の平均に守り) は記述として同じ θ で並べる')
    log('θ の格子', grid)
    # H-src
    HS = hsrc(F_D, E1)
    assert HS['one']['pass_'] or HS['one']['explained'], ('H-src ① の外れが構造の理由で説明できない → 司令へ', HS['one'])
    R_ = dict(
        smoke=SMOKE, prop='PROP-128', stage='p128-rule', frozen_before='δ の panel の点 (9 lane・J の順位・RR) を見る前', created=time.strftime('%Y-%m-%d %H:%M'),
        features=dict(common23=COMMON, e1=E1, m6=M6, delta=F_D, n=len(F_D),
                      dropped=dict(xs=[c for c in X.columns if c.startswith('e1__xs_')], reason_xs='全 set で全 0 (engine の性質、table.json)',
                                   frag_gap_to_frag_mz='分子全体の frag の差は共通 23 列の frag_gap と同じなので分子全体の z (frag_mz) に置換'),
                      mono=dict(delta=mv_d, rule='共通 23 は p123_fit.mono、他は 0 (位置のベクトル)')),
        arms={a: dict(feats=c['feats'], rows=c['rows'], role=c['role'], mono=mono_vec(c['feats']), **trees[a]) for a, c in ARMS.items()},
        b2_abs_identity=dict(n_trees=trees['b2_abs']['n_trees'], p123=t123['arms']['b2_abs']['n_trees'], lb_rank_source='p123/pred/ranks.pkl の b2_abs'),
        train=dict(queries=dict(base=cnt, base_qp=cnt_qp), weights='C1 0.25・C2a 0.375・C2b 0.375 (問いに等しく、行数で割る)', seeds=SEEDS8,
                   n_trees_rule='seed 7 の 5 割り (crc32(cid) % 5) の早期停止 (100) の best_iteration の中央値、腕ごと', params='p117-rule の lgbm'),
        thin=thin, noconst=dict(cols=KC, n=len(KC), rule='H の base の問いの 99% 以上で問いの中が 1 種類'),
        h_oof=dict(mrr=h_oof, delta_minus_b2=dl),
        layer_marker=dict(**LM, pc2_delta_minus_b2=pc2_d, line=0.03, negative_side=neg,
                          reading='> +0.03 なら P2・P6 は負の側 (−0.015・−0.01)、以下なら起案の値 (−0.005・+0.005)'),
        forecast=fc, theta=th, hsrc=HS,
        lines=dict(main='δ − β″_abs の D3 (9 lane、全分子)。s = √(SE_boot² + τ²)、τ = SD_seed(D3(δ_s) − D3(β″_abs_s)) / √8',
                   row1='点 ≥ +0.004 かつ下端 > 0 → positive (local)', row3='上端 < 0 → rejected (local)', row2='他 → tie (local)',
                   lb='どの行でも LB に出す (論点 1、lb_stage1: go(ユーザー決定))。§4.2 (4) の記録は δ − v5 の D3 の上端'),
        lb_arm=dict(rule='θ_sel = 0 → LB は δ の 1 本 (守りは NB に実装しない) / θ_sel ≠ 0 かつ読む半分の (δ+守り − δ) の D3_tt > 0 かつ '
                         'J-c1np > 0 → δ と δ+守りの 2 本 (δ が先) / θ_sel ≠ 0 でどちらかが外れ → 司令へ返す (自動で切り替えない)',
                    note='真の効きが 0 でも ~1/4 でゴーサインになる (守りの採否はこの規則でも識別できない)'),
        not_measured=dict(aout_sensitivity='9 lane の a_out 側の感度は表の作り直しが要るので未測定 (司令 11-04)'),
        second_stage=('δ と δ+守りの − v5 の D3・D3_tt・D3_x2a、G_C1、J-c1np・J-c1x の − v5_J−′ (p124/v5jp)、4 群、f*、δ − β″_abs の J-c1np、'
                      'MB32 の 1 分子抜き、P10 の救う対象の RR、LB に出す実物どうし (まとめた δ(+守り) − まとめた β″_abs + 守り θ = 1)'),
    )
    json.dump(R_, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('rules.json を書いた', p)


# ---------------------------------------------------------------- 段 2
def guard_pos(F, pr, rw, grid):
    """c127.guard を 1 seed の (確率, raw) に掛け、分子ごとの正解の位置 (25 超・居ない = 0) を θ ごとに"""
    from c127.guard import ranked_table, guard
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=pr, r=rw, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                          e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values))
    Rt = ranked_table(D, drop_nosmiles=False)
    mids = sorted(F.molecule_id.unique())
    out, fire = {}, {}
    for i, th in enumerate(grid):
        Xg, info = guard(Rt, th)
        t = Xg[Xg.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
        out[i] = np.where((t >= 1) & (t <= 25), t, 0)
        fire[i] = info.fire.reindex(mids).fillna(False).values.astype(bool)
    return mids, out, fire


def half_of(F):
    """正解の metric key (y の行の mkey、複数なら辞書順の最初) の crc32 % 2、正解が集合に居ない分子は crc32(molecule_id) % 2"""
    k = F[F.y].assign(k=lambda d: d.mkey.fillna('#' + d.key)).groupby('molecule_id').k.min()
    return {m: zlib.crc32(str(k[m] if m in k.index else m).encode()) % 2 for m in F.molecule_id.unique()}


def bdiff(d, seed, B=2000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), b


def stage_run():
    import p119_score as PS
    import p124_s0 as P124
    R = json.load(open(os.path.join(EVR, 'rules.json')))
    assert not R['smoke'], 'rules.json が smoke のもの'
    EVS = os.environ.get('P128_EVS', os.path.join(ROOT, 'experiments/evidence/p128-s1'))
    PRED = os.path.join(OUT if SMOKE else os.path.join(PR, 'p128'), 'pred')
    os.makedirs(EVS, exist_ok=True); os.makedirs(PRED, exist_ok=True)
    ps1 = os.path.join(EVS, 's1.json')
    assert not os.path.exists(ps1), f'{ps1} は書き済み (上書きしない)'
    X, base, cnt = P.h_table()
    assert cnt == R['train']['queries']['base'], ('学習の問いが rules.json と違う', cnt)
    o = pickle.load(open(os.path.join(PR, 'p128/fit/oof.pkl'), 'rb'))
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
    X = thin_cols(X, o['raw_thin'], 'qid')                 # δ_thin の学習の e1 の点 = freeze と同じ OOF
    base_qp = X.use & X.in_pos
    rowsel = dict(base=base, base_qp=base_qp)
    SETS = LANES9 + ['j_c1np', 'j_c1x']
    FL = {}
    for l in SETS:
        F = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), (l, '正解の行が 0')
        FL[l] = F
    # δ_thin の lane・J の点: H の base 全体で学んだ ranker (rules の木の数・4 seed の raw の平均)
    E1 = R['thin']['feats']; Tb = X[base].reset_index(drop=True)
    tb = [train(Tb, E1, [0] * len(E1), sd, R['thin']['n_trees']) for sd in R['thin']['seeds']]
    for l, F in FL.items():
        FL[l] = thin_cols(F, np.mean([b.predict(F[E1], raw_score=True) for b in tb], 0), 'molecule_id')
    for a in ('delta', 'delta_thin', 'delta_qp', 'delta_noconst'):
        for c in R['arms'][a]['feats']:
            for l, F in FL.items():
                assert c in F.columns, (l, a, c)
    grid = R['theta']['grid']; TL = R['theta']['labels']
    rk, GP, GF = {}, {}, {}
    seeds = SEEDS8
    for a in ('delta', 'delta_thin', 'delta_qp', 'delta_noconst'):
        c = R['arms'][a]; feats = c['feats']; mv = c['mono']; n = c['n_trees']
        assert mv == mono_vec(feats)
        T = X[rowsel[c['rows']]].reset_index(drop=True)
        for sd in seeds:
            bst = train(T, feats, mv, sd, n)
            assert bst.current_iteration() == n
            d = {}
            for l, F in FL.items():
                pr = bst.predict(F[feats])
                t = FT.ranks(F, pr)
                d.update({(l, m): int(v) for m, v in t.items()})
                if a == 'delta':
                    rw = bst.predict(F[feats], raw_score=True)
                    mids, gp, gf = guard_pos(F, pr, rw, grid)
                    t0 = t.reindex(mids).fillna(0).astype(int).values
                    assert (gp[0] == t0).all(), ('H4: θ = 0 が δ と違う', l, sd)
                    for i in range(len(grid)):
                        GP[(i, sd, l)] = dict(zip(mids, gp[i])); GF[(i, sd, l)] = dict(zip(mids, gf[i]))
            rk[(a, sd)] = d
        log(a, '8 seed 済み', 'n_trees', n)
    rk123 = pickle.load(open(os.path.join(PR, 'p123/pred/ranks.pkl'), 'rb'))
    for sd in seeds:
        rk[('b2_abs', sd)] = rk123[('b2_abs', sd)]
        assert any(k[0] == 'j_c1np' for k in rk123[('b2_abs', sd)]), 'β″_abs の J の順位が保存物に無い'
    pickle.dump(dict(rk=rk, GP=GP, GF=GF, grid=grid), open(os.path.join(PRED, 'ranks.pkl'), 'wb'))
    ARMS2 = ['delta', 'delta_thin', 'delta_qp', 'delta_noconst', 'b2_abs']
    # ---- 9 lane
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    tin = {(l, m) for l in LANES9 for m in set(FL[l].molecule_id[FL[l].y])}
    key = list(zip(S1.lane, S1.molecule_id))
    for a in ARMS2:
        per = np.array([FT.rr([rk[(a, sd)].get(k, 0) for k in key]) for sd in seeds])
        S1[a] = per.mean(0)
        for i, sd in enumerate(seeds):
            S1[f'{a}_s{sd}'] = per[i]
        S1['r_post_' + a] = np.round(np.array([[rk[(a, sd)].get(k, 0) for k in key] for sd in seeds]).mean(0), 3)
    s123 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-s1/s1.json')))['contrasts']['b2_abs']
    cb = PS.contrast(S1, 'b2_abs', 'base')
    H1 = dict(truth_in_set_mismatch=int(sum(((l, m) in tin) != bool(t) for l, m, t in zip(S1.lane, S1.molecule_id, S1.truth_in_set))),
              b2_D3=cb['D3']['d'], b2_D3_p123=s123['D3']['d'], b2_C1=cb['C1']['d'], b2_C1_p123=s123['C1']['d'])
    H1['pass_'] = bool(H1['truth_in_set_mismatch'] == 0 and abs(H1['b2_D3'] - H1['b2_D3_p123']) < 1e-9 and abs(H1['b2_C1'] - H1['b2_C1_p123']) < 1e-9)
    assert H1['pass_'] or SMOKE, ('H1', H1)   # 試しは seed 2 本なので β″_abs の平均が p123 と違う

    def cellpt(col, c, ref='base'):
        mk = PS.cell_mask(S1, c)
        return float((S1.loc[mk, col] - S1.loc[mk, ref]).mean())

    def d3pt(col, ref='base'):
        return sum(PS.W[c] * cellpt(col, c, ref) for c in PS.W)
    res = dict(prop='PROP-128', stage='p128-s1', smoke=SMOKE, H1=H1, n_trees={a: R['arms'][a]['n_trees'] for a in R['arms']},
               contrasts={}, vs={}, layers={}, j={}, guard={})
    taus = {}
    for a in ARMS2:
        c = PS.contrast(S1, a, 'base')
        ps = np.array([d3pt(f'{a}_s{sd}') for sd in seeds]); tau = float(ps.std(ddof=1) / np.sqrt(len(seeds)))
        taus[a] = ps
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2))
        c['D3'].update(tau=tau, s_total=s, lo_n=c['D3']['d'] - 1.96 * s, hi_n=c['D3']['d'] + 1.96 * s,
                       x2a=float(PS.W['C1'] * c['C1']['d'] + PS.W['C2b'] * c['C2b']['d']))
        c.pop('grid27', None)
        res['contrasts'][a] = c
        res['layers'][a] = {cc: PS.split_mrr(S1, a, cc) for cc in PS.CELLS}
    res['layers']['base'] = {cc: PS.split_mrr(S1, 'base', cc) for cc in PS.CELLS}
    for a in ('delta', 'delta_thin', 'delta_qp', 'delta_noconst'):
        c = PS.contrast(S1, a, 'b2_abs')
        tau = float((taus[a] - taus['b2_abs']).std(ddof=1) / np.sqrt(len(seeds)))
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2))
        lo, hi = c['D3']['d'] - 1.96 * s, c['D3']['d'] + 1.96 * s
        row = 1 if (c['D3']['d'] >= 0.004 and lo > 0) else 3 if hi < 0 else 2
        res['vs'][f'{a}-b2_abs'] = dict(D3=c['D3']['d'], se_boot=c['D3']['s'], tau=tau, s=s, lo=lo, hi=hi, row=row,
                                        verdict={1: 'positive (local)', 2: 'tie (local)', 3: 'rejected (local)'}[row],
                                        C1=c['C1'], C2a=c['C2a'], C2b=c['C2b'], jnp_c1=c['jnp_c1'], mb32_loo=c['mb32_loo'],
                                        x2a=float(PS.W['C1'] * c['C1']['d'] + PS.W['C2b'] * c['C2b']['d']),
                                        role='判定 (§3.4 の行)' if a == 'delta' else '記述 (同じ式)')
    # ---- J (− v5jp と δ − β″_abs)
    BJ = P124.bases()
    for l in ('j_c1np', 'j_c1x'):
        mids = sorted(FL[l].molecule_id.unique())
        ref = BJ[(l, 'v5jp')]
        miss = [m for m in mids if m not in ref.index]
        assert not miss, (l, 'v5jp に居ない分子', len(miss))
        refv = ref.reindex(mids).values
        rec = dict(n=len(mids))
        PER = {a: np.array([FT.rr([rk[(a, sd)].get((l, m), 0) for m in mids]) for sd in seeds]) for a in ARMS2}
        for a in ARMS2:
            rec[a] = P.jpair(PER[a], refv)
        for a in ('delta', 'delta_thin', 'delta_qp', 'delta_noconst'):
            rec[f'{a}-b2_abs'] = P.jpair(PER[a] - PER['b2_abs'] + PER['b2_abs'].mean(0), PER['b2_abs'].mean(0))
        res['j'][l] = rec
    # D3_tt (− v5) = 0.2·(J-c1np + J-c1x)/2 + 0.3·C2a + 0.3·C2b
    for a in ARMS2:
        c = res['contrasts'][a]
        res['contrasts'][a]['D3_tt'] = float(0.2 * (res['j']['j_c1np'][a]['d'] + res['j']['j_c1x'][a]['d']) / 2
                                             + 0.3 * c['C2a']['d'] + 0.3 * c['C2b']['d'])
    # ---- 守り (δ+守り − δ、θ ごと、選ぶ半分 0 → 読む半分 1)
    hv = {}
    for l in SETS:
        hv.update({(l, m): h for m, h in half_of(FL[l]).items()})
    cells = {c: PS.cell_mask(S1, c) for c in ('C1', 'C2a', 'C2b')}
    rr = {i: {} for i in range(len(grid))}
    for i in range(len(grid)):
        for l in SETS:
            for m in GP[(i, seeds[0], l)]:
                rr[i][(l, m)] = float(np.mean([FT.rr([GP[(i, sd, l)][m]])[0] for sd in seeds]))

    def gcell(i, hs, boot=False, bseed=20261104):
        o = {}
        for c, mk in cells.items():
            k = [kk for kk in zip(S1.lane[mk], S1.molecule_id[mk]) if hv[kk] in hs]
            o[c] = np.array([rr[i][kk] - rr[0][kk] for kk in k])
        for l in ('j_c1np', 'j_c1x'):
            k = [(l, m) for m in sorted(FL[l].molecule_id.unique()) if hv[(l, m)] in hs]
            o[l] = np.array([rr[i][kk] - rr[0][kk] for kk in k])
        m = {k: float(v.mean()) for k, v in o.items()}
        m['D3_tt'] = 0.2 * (m['j_c1np'] + m['j_c1x']) / 2 + 0.3 * m['C2a'] + 0.3 * m['C2b']
        m['D3'] = 0.2 * m['C1'] + 0.3 * m['C2a'] + 0.3 * m['C2b']
        m['n'] = {k: int(len(v)) for k, v in o.items()}
        if boot:
            rng = np.random.default_rng(bseed)
            bs = {k: np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]) for k, v in o.items()}
            for k, b in (('D3_tt', 0.2 * (bs['j_c1np'] + bs['j_c1x']) / 2 + 0.3 * bs['C2a'] + 0.3 * bs['C2b']),
                         ('j_c1np', bs['j_c1np']), ('C1', bs['C1'])):
                m[f'{k}_ci'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        return m
    curve = {TL[i]: dict(choose=gcell(i, [0]), read=gcell(i, [1]), both=gcell(i, [0, 1])) for i in range(len(grid))}
    ch = [curve[TL[i]]['choose']['D3_tt'] for i in range(len(grid))]
    isel = next(i for i in range(len(grid)) if ch[i] >= max(ch) - 1e-12)
    rd = gcell(isel, [1], boot=True)
    moved = {TL[i]: dict(j_c1np=float(np.mean([GF[(i, sd, 'j_c1np')][m] for sd in seeds for m in GF[(i, sd, 'j_c1np')]])),
                         all=float(np.mean([v for (ii, sd, l), d in GF.items() if ii == i for v in d.values()]))) for i in range(len(grid))}
    if isel == 0:
        lb = dict(arms=['delta'], outcome='θ_sel = 0 → LB は δ の 1 本 (守りは NB に実装しない)')
    elif rd['D3_tt'] > 0 and rd['j_c1np'] > 0:
        lb = dict(arms=['delta', 'delta+guard'], outcome='θ_sel ≠ 0 かつ読む半分の D3_tt > 0・J-c1np > 0 → δ と δ+守りの 2 本 (δ が先)')
    else:
        lb = dict(arms=None, outcome='外れ: θ_sel ≠ 0 だが読む半分の D3_tt > 0 かつ J-c1np > 0 を満たさない → 司令へ返す')
    res['guard'] = dict(theta_sel=TL[isel], theta_value=grid[isel], choose_D3_tt=dict(zip(TL, ch)), read=rd, curve=curve, moved_frac=moved,
                        lb=lb, H4='θ = 0 の位置が δ の FT.ranks と全分子・全 seed で一致 (assert 済み)', rule=R['lb_arm']['rule'])
    res['hsrc'] = dict(one=dict(pass_=R['hsrc']['one']['pass_'], explained=R['hsrc']['one']['explained']), two=R['hsrc']['two']['reading'])
    res['forecast_P1'] = R['forecast']['P1']
    S1[['lane', 'molecule_id', 'panel', 'layer', 'base'] + ARMS2 + ['r_post_' + a for a in ARMS2]].to_parquet(os.path.join(PRED, 's1_per_mol.parquet'))
    json.dump(res, open(ps1, 'w'), indent=1, ensure_ascii=False, default=float)
    v = res['vs']['delta-b2_abs']
    log('δ − β″_abs D3', round(v['D3'], 4), [round(v['lo'], 4), round(v['hi'], 4)], v['verdict'], '| δ − v5', round(res['contrasts']['delta']['D3']['d'], 4))
    log('守り', TL[isel], lb['outcome'])
    log('s1.json を書いた', ps1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['freeze', 'run'])
    a = ap.parse_args()
    dict(freeze=stage_freeze, run=stage_run)[a.stage]()
