"""PROP-123 (.venv、CPU): 相対化した C (C_rel) の器。段 0 の G0a・G0b・G0d・G0e と、段 1 の規則の凍結・学習・判定。
  --stage slopes : 伝わりの傾き (H の OOF の差 → lane の差) を PROP-122 の r02・r08・deny の組から原点を通る回帰で計算し直す (§10 (g))
                   → experiments/evidence/p123-s0/slopes.json
  --stage gate0  : G0a (h_c1″ の形・lib の最大の帯ごとの lib の 1 位の正解率)・G0b (C1 の主の学習の問い ≥ 150)・
                   G0d (H の 5 割りの OOF、C_rel と β″_abs、8 seed、層ごとの差と CI、ΔC1 を正解の e1_raw の帯別に、見込みの D3)・
                   G0e (H の問いの分子単位の集約特徴で C1 vs C2 を当てる 5 割りの AUC、β″_abs の列と C_rel の列)
                   → experiments/evidence/p123-s0/gate0.json (panel の点は見ない)
  --stage pctl   : G0c の陽性対照 (凍結の前)。β′_unw を p122 と同じ設定で学び直し J-c1np・J-c1x を採点 → v5_J− との paired 差、
                   identity (J-c1np の順位が p122/pred/ranks.pkl と全分子一致)、J-c1x の構成・np 型の割り・v5_J− の H12/H13 → G0c の判定
                   → experiments/evidence/p123-s0/pctl.json (入力 j_c1x・v5j が揃わなければ止まる。未測で書くなら P123_PCTL_ALLOW_MISSING=1)
  --stage freeze : 腕・特徴 (20 列と設計からの変更 2 つ)・学習の問い・重み・木の数の規則・score・線 (§3.4)・LB (案 B)・語彙・健全性・
                   G0c (pctl.json が無ければ止まる)・予測の登録し直し (G0d・G0e・pctl から式で) と行の確率 (MC 40 万回)
                   → experiments/evidence/p123-rule/rules.json (上書き禁止)
  --stage rule   : rules.json の規則どおり H だけから腕ごとの木の数と H の OOF → p123-rule/trees.json (上書き禁止。smoke は
                   P123_SMOKE=1 P123_EVR=<scratchpad> で rules.json なしに回せる)
  --stage run    : 腕 × 8 seed を H 全体で学び 9 lane・J-c1np・J-c1x を採点 → experiments/evidence/p123-s1/s1.json・data/processed/p123/pred/
                   (H1・H9・H11 を assert、J の守りは v5_J− が使えなければ「未測」)
学習の問い: h は p120_fit.h_table と同じ (h の use ∧ 集合に正解 ∧ e1 の群あり − gen51)、C1 = h_c1″ (p123/featc/h_c1 の use ∧ 集合に正解 ∧ e1 あり)。
行の重み: 層の重み C1 0.25・C2a 0.375・C2b 0.375 (r 0.5) を層の中で問いに等しく配り問いの行数で割る (帯の重みなし、論点 7)。
相対化 (論点 1・2、§2.2): 分子 (H では問い = qid) の中で、比 = 列 / 分子の最大 (欠けでない候補で取る。lib 系は最大 < 0.05 なら欠け、
  数 (nq03・nq07・nref) は最大 0 なら 0)、差 = 列 − 分子の最大。fz は符号のある無界の点 (分子の 43% で最大 < 0) で比が定義できない
  → fz_r は作らない (fz の相対は fz_z・fz_gap・rank_fz が既に持つ。p123-rule に設計からの変更として記録)。ctx_* 4 本・A_a・e1_raw・frag_z は外す。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p123_fit.py --stage slopes|gate0|pctl|freeze|rule|run
"""
import argparse, json, os, pickle, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
from p120_feat import A_FEATS, F_HP, F_GLICE, F_PATH  # noqa: E402

PR = FT.PR
EV0 = os.path.join(ROOT, 'experiments/evidence/p123-s0')
EVR = os.path.join(ROOT, 'experiments/evidence/p123-rule')
FEAT120 = os.path.join(PR, 'p120/feat')
FEATC = os.environ.get('P123_FEATC', os.path.join(PR, 'p123/featc'))       # h_c1″ の C の特徴 (smoke では p122/featc を渡す)
E1H = os.environ.get('P123_E1H', os.path.join(PR, 'p123/e1h/e1h.pkl'))
SEEDS8 = FT.SEEDS8
BASE_W = FT.BASE_W
F_ABS = A_FEATS + F_HP + F_GLICE + F_PATH                                  # β″_abs = β′_allow の 28 列
F_REL = ['fz_z', 'fz_gap', 'rank_fz', 'lib_r', 'lib_rank', 'lib_gap_r', 'nq03_r', 'nq07_r', 'nref_r', 'A_a_rank', 'A_a_gap',
         'gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'frag_gap', 'e1_rank', 'e1_gap', 'pc_zd', 'pc_rank']   # 20 本 (§2.2 の 21 から fz_r を除く)
F_REL3 = [f for f in F_ABS if f not in ('lib', 'lib_gap', 'e1_raw', 'A_a', 'ctx_libmax')] + ['lib_r', 'lib_gap_r']
ARMS = {
    'c_rel': dict(feats=F_REL, role='主 (C_rel)'),
    'b2_abs': dict(feats=F_ABS, role='記述: β″_abs (β′_allow の 28 列を h_c1″ で学び直す)'),
    'c_rel3': dict(feats=F_REL3, role='記述: lib・lib_gap・e1_raw・A_a・ctx_libmax だけ相対化 (束で効くかの確認、結果の後に選ばない)'),
}
RATIO_FLOOR = 0.05
SLOPE_ARMS = ['bp_allow_r02', 'bp_allow_r08', 'bp_deny']
D3_BASE = 0.043                                                             # β′_unw − v5 の D3 (p122-s1)


def log(*a):
    print('[p123 fit]', *a, flush=True)


def mono(f):
    """H′ と同じ単調制約 (p117_score.mono): fz・fz_z・fz_gap・lib は +、rank_fz は −。相対化した lib_r も + (分子の中の正の定数倍)"""
    return [1 if x in ('fz', 'fz_z', 'fz_gap', 'lib', 'lib_r') else (-1 if x == 'rank_fz' else 0) for x in f]


def prm(feats, seed):
    p = FT.prm(feats, seed)
    p['monotone_constraints'] = mono(feats)
    return p


def rel(F, grp):
    """分子 (grp 列) の中の相対の列を足す。欠けは欠けのまま、最大は欠けでない候補で取る"""
    g = F.groupby(grp, sort=False)
    out = F.copy()
    mx = {c: g[c].transform('max') for c in ('lib', 'nq03', 'nq07', 'nref', 'pc_z')}
    lm = mx['lib']
    ok = lm >= RATIO_FLOOR
    out['lib_r'] = np.where(ok, F.lib / lm.where(ok, 1.0), np.nan)
    out['lib_gap_r'] = np.where(ok, F.lib_gap / lm.where(ok, 1.0), np.nan)
    for c in ('nq03', 'nq07', 'nref'):
        m = mx[c]
        out[f'{c}_r'] = np.where(m > 0, F[c] / m.where(m > 0, 1.0), 0.0)
    out['pc_zd'] = F.pc_z - mx['pc_z']
    return out


def weights(T):
    lw = BASE_W
    uq = T.drop_duplicates('qid')
    nq = uq.groupby('layer').size().to_dict()
    nrow = T.groupby('qid').qid.transform('size').values
    w = np.array([lw[ly] / nq[ly] for ly in T.layer]) / nrow
    return w / w.mean()


def train(T, feats, seed, n, V=None):
    import lightgbm as lgb
    dtr = lgb.Dataset(T[feats], T.y.astype(int), weight=weights(T), free_raw_data=False)
    if V is None:
        return lgb.train(prm(feats, seed), dtr, num_boost_round=n)
    dva = lgb.Dataset(V[feats], V.y.astype(int), weight=weights(V), reference=dtr)
    L = FT.lgbm_rules()
    return lgb.train(prm(feats, seed), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                     callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])


def seal_queries(mids, where):
    """PROP-134 S4: C の学習の問い (H の分子) の正解の構造が FC1・EV1 に塊の単位 (key・塊・Tc ≥ 0.85) で触れないこと"""
    from casmi.roles import assert_sealed_queries
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
    tr = tr[tr.molecule_id.astype(str).isin(mids)]
    assert set(tr.molecule_id.astype(str)) == set(mids), ('H の正解の表に居ない学習の問い', len(set(mids) - set(tr.molecule_id.astype(str))))  # 正解の key が 2 つの分子は 2 行 (両方を検査)
    return assert_sealed_queries(tr.key, where, smiles=dict(zip(tr.key, tr.smiles)))


def h_table():
    """h (p120/feat) ∪ h_c1″ (FEATC)。問いの表・割り・use は p117_score.h_queries (旧の問い、p122_fit.h_table と同じ)"""
    import p117_score as S
    Q, _ = S.h_queries()
    Q['molecule_id'] = Q.molecule_id.astype(str)
    e = pickle.load(open(E1H, 'rb'))['res']
    Th = pd.read_parquet(os.path.join(FEAT120, 'h.parquet')); Th['lane'] = 'h'
    Tc = pd.read_parquet(os.path.join(FEATC, 'h_c1.parquet')); Tc['lane'] = 'h_c1'
    X = pd.concat([Th, Tc], ignore_index=True)
    X['molecule_id'] = X.molecule_id.astype(str)
    X['qid'] = X.lane + ':' + X.molecule_id
    q = Q.set_index(['lane', 'molecule_id'])
    ix = pd.MultiIndex.from_arrays([X.lane, X.molecule_id])
    X['layer'] = q.layer.reindex(ix).values; X['cid'] = q.cid.reindex(ix).values; X['use'] = q.use.reindex(ix).fillna(False).values.astype(bool)
    assert X.layer.notna().all() and X.cid.notna().all(), '問いの表に居ない行'
    pos_q = set(X.qid[X.y])
    gen51 = {f'h:{m}' for (l, m), r in e.items() if l == 'h' and r.get('has') and r.get('layer') == 'C2b' and bool(np.asarray(r['y'])[r['top_idx']].any())}
    noe1 = {f'{l}:{m}' for l in ('h', 'h_c1') for m in set(X.molecule_id[X.lane == l]) if not (e.get((l, m)) or {}).get('has')}
    X['in_pos'] = X.qid.isin(pos_q); X['gen51'] = X.qid.isin(gen51); X['noe1'] = X.qid.isin(noe1)
    X['f'] = X.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)
    base = X.use & X.in_pos & ~X.noe1 & ~X.gen51
    cnt = {ly: int(n) for ly, n in X[base].groupby('layer').qid.nunique().items()}
    assert X.groupby('molecule_id').f.nunique().max() == 1, '同じ構造の class 1・2 が別の割り'
    seal_queries(set(X.molecule_id[base]), 'C の学習の問い (p123_fit.h_table)')
    X = rel(X, 'qid')
    return X, base, cnt


def qrr(X, sc, rows):
    """問いごとの RR (h_oof_mrr と同じ順位の規則)。index = qid"""
    F = X[rows]
    D = pd.DataFrame(dict(q=F.qid.values, s=np.asarray(sc)[F.index] if not isinstance(sc, pd.Series) else sc[F.index].values,
                          a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values, y=F.y.values))
    D = D.sort_values(['q', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['q', 'k'], keep='first')
    D['pos'] = D.groupby('q').cumcount() + 1
    t = D[D.y & (D.pos <= 25)].groupby('q').pos.min()
    qs = F.qid.unique()
    return pd.Series(FT.rr(t.reindex(qs).fillna(0).values), index=qs)


# ---------------------------------------------------------------- slopes
def stage_slopes():
    t = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-rule/trees.json')))['arms']
    c = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-s1/s1.json')))['contrasts']
    out = dict(source='p122-rule/trees.json の h_oof (H の OOF の MRR) と p122-s1/s1.json の contrasts (lane の G_layer − v5)、bp_allow との差',
               arms=SLOPE_ARMS, method='原点を通る最小二乗 (Σxy / Σx²)', by_layer={})
    for ly in ('C1', 'C2a', 'C2b'):
        xs = [t[a]['h_oof'][ly]['mrr'] - t['bp_allow']['h_oof'][ly]['mrr'] for a in SLOPE_ARMS]
        ys = [c[a][ly]['d'] - c['bp_allow'][ly]['d'] for a in SLOPE_ARMS]
        s = float(np.dot(xs, ys) / np.dot(xs, xs))
        out['by_layer'][ly] = dict(x=xs, y=ys, slope=round(s, 3))
    out['design_prior'] = dict(C2a=1.0, C2b=0.2, note='起案時 (設計レビュー B4 がレビューの読みで置いた値)')
    out['fixed'] = dict(C2a=out['by_layer']['C2a']['slope'], C2b=out['by_layer']['C2b']['slope'],
                        C1='見込みに入れない (符号まで食い違う、論点 6)')
    os.makedirs(EV0, exist_ok=True)
    json.dump(out, open(os.path.join(EV0, 'slopes.json'), 'w'), indent=1, ensure_ascii=False)
    log(json.dumps(out['fixed'], ensure_ascii=False))
    return out


# ---------------------------------------------------------------- gate0
BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
LBL = ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95']


def g0a(X, base):
    T = X[base]
    q = T.groupby('qid').agg(layer=('layer', 'first'), lmax=('lib', 'max'))
    tl = T[T.y].sort_values('lib_rank').drop_duplicates('qid').set_index('qid')
    q['L1'] = (tl.lib_rank.reindex(q.index) == 1).values
    q['tlib'] = tl.lib.reindex(q.index).values
    q['band'] = pd.cut(q.lmax, BINS, labels=LBL)
    out = {}
    for nm, d in (('C1', q[q.layer == 'C1']), ('all', q)):
        out[nm] = {str(b): dict(n=int(len(g)), lib1=float(g.L1.mean()) if len(g) else None) for b, g in d.groupby('band', observed=False)}
    c1 = q[q.layer == 'C1']
    out['C1_truth_lib_q'] = [round(float(x), 3) for x in np.percentile(c1.tlib, [25, 50, 75])]
    out['C1_truth_lib_f_lt05'] = float((c1.tlib < 0.5).mean())
    out['C1_lib1'] = float(c1.L1.mean())
    hi = q[q.lmax >= 0.95]
    out['ge095'] = dict(n=int(len(hi)), by_layer=hi.layer.value_counts().to_dict(), c1_lib1=int(hi[hi.layer == 'C1'].L1.sum()),
                        c1_n=int((hi.layer == 'C1').sum()))
    out['ge095_c1_all_wrong'] = bool(out['ge095']['c1_n'] > 0 and out['ge095']['c1_lib1'] == 0)
    return out


def boot_ci(d_by_seed, B=2000, seed=0):
    """d_by_seed: (8, n) の問いごとの差。点 = 平均、SE = 問いの bootstrap (seed 平均の差)、τ = SD(seed ごとの平均) / √8"""
    d = d_by_seed.mean(0)
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, len(d), size=(B, len(d)))
    se = float(d[bi].mean(1).std())
    tau = float(d_by_seed.mean(1).std(ddof=1) / np.sqrt(len(d_by_seed)))
    s = float(np.sqrt(se ** 2 + tau ** 2))
    return dict(n=int(len(d)), d=float(d.mean()), se=se, tau=tau, s=s, lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s))


def g0d(X, base, slopes):
    T = X[base].reset_index(drop=True)
    Xb = X[base]
    oof = {a: {} for a in ('c_rel', 'b2_abs')}
    nb = {a: {} for a in oof}
    for a in oof:
        feats = ARMS[a]['feats']
        for sd in SEEDS8:
            sc = pd.Series(np.nan, index=X.index)
            nb[a][sd] = []
            for k in range(5):
                tr, va = T[T.f != k], T[T.f == k]
                assert not (set(tr.cid) & set(va.cid))
                bst = train(tr, feats, sd, None, V=va)
                nb[a][sd].append(int(bst.best_iteration))
                ev = Xb.index[Xb.f == k]
                sc[ev] = bst.predict(X.loc[ev, feats], num_iteration=bst.best_iteration)
            oof[a][sd] = qrr(X, sc, base)
            log('g0d', a, sd, nb[a][sd], {ly: round(float(oof[a][sd][oof[a][sd].index.isin(X.qid[base & (X.layer == ly)])].mean()), 4) for ly in ('C1', 'C2a', 'C2b')})
    lay = X[base].drop_duplicates('qid').set_index('qid').layer
    # 正解の e1_raw (集合の正解の行の最大、欠けは -inf 扱いで < 1 の帯)
    te = X[base & X.y].groupby('qid').e1_raw.max()
    eb = pd.Series(np.where(te.reindex(lay.index).fillna(-np.inf) < 1, 'lt1', 'ge1'), index=lay.index)
    out = dict(n_trees={a: dict(seed7_by_fold=nb[a][SEEDS8[0]], median_seed7=int(np.median(nb[a][SEEDS8[0]])),
                                all=nb[a]) for a in nb}, layers={})
    mrr = {a: {ly: float(np.mean([oof[a][sd][lay.index[lay == ly]].mean() for sd in SEEDS8])) for ly in ('C1', 'C2a', 'C2b')} for a in oof}
    out['oof_mrr'] = mrr
    D = {}
    for ly in ('C1', 'C2a', 'C2b'):
        qs = lay.index[lay == ly]
        d = np.stack([(oof['c_rel'][sd][qs] - oof['b2_abs'][sd][qs]).values for sd in SEEDS8])
        D[ly] = d
        out['layers'][ly] = boot_ci(d, seed=1)
    for b in ('lt1', 'ge1'):
        qs = lay.index[(lay == 'C1') & (eb == b)]
        d = np.stack([(oof['c_rel'][sd][qs] - oof['b2_abs'][sd][qs]).values for sd in SEEDS8])
        out['layers'][f'C1_e1raw_{b}'] = boot_ci(d, seed=2)
    # 見込みの D3 = D3_BASE + 0.3·s_C2a·ΔC2a + 0.3·s_C2b·ΔC2b (層は別の問い = 独立に bootstrap、τ は seed ごとの組み合わせ)
    sa, sb = slopes['C2a'], slopes['C2b']
    rng = np.random.default_rng(3)
    da, db = D['C2a'].mean(0), D['C2b'].mean(0)
    ba = da[rng.integers(0, len(da), size=(2000, len(da)))].mean(1); bb = db[rng.integers(0, len(db), size=(2000, len(db)))].mean(1)
    comb = 0.3 * sa * ba + 0.3 * sb * bb
    pt = D3_BASE + 0.3 * sa * da.mean() + 0.3 * sb * db.mean()
    ps = 0.3 * sa * D['C2a'].mean(1) + 0.3 * sb * D['C2b'].mean(1)
    se = float(comb.std()); tau = float(ps.std(ddof=1) / np.sqrt(8)); s = float(np.sqrt(se ** 2 + tau ** 2))
    out['d3_forecast'] = dict(base=D3_BASE, slope_C2a=sa, slope_C2b=sb, d=float(pt), se=se, tau=tau, lo=float(pt - 1.96 * s), hi=float(pt + 1.96 * s))
    c1 = out['layers']['C1']
    out['close'] = dict(i_c1=bool(c1['hi'] < 0 and c1['d'] < -0.010), ii_d3=bool(out['d3_forecast']['hi'] < 0))
    out['close']['closed'] = out['close']['i_c1'] or out['close']['ii_d3']
    return out


def agg_feats(X, base, cols):
    """問いごとの集約: 列ごとに分子の中の分位 (min・q50・q90・max) と欠けの割合、候補の数"""
    T = X[base]
    g = T.groupby('qid')
    parts = [g.size().rename('n_cand')]
    for c in cols:
        v = g[c]
        parts += [v.min().rename(f'{c}_min'), v.median().rename(f'{c}_q50'), v.quantile(0.9).rename(f'{c}_q90'), v.max().rename(f'{c}_max'),
                  v.apply(lambda s: float(s.isna().mean())).rename(f'{c}_na')]
    A = pd.concat(parts, axis=1)
    meta = g.agg(layer=('layer', 'first'), f=('f', 'first'))
    return A, meta


def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def g0e(X, base):
    import lightgbm as lgb
    out = {}
    for nm, cols in (('b2_abs', F_ABS), ('c_rel', F_REL)):
        A, meta = agg_feats(X, base, cols)
        y = (meta.layer == 'C1').values
        res = []
        for sd in (7, 17, 27):
            p = np.full(len(A), np.nan)
            for k in range(5):
                tr, va = (meta.f != k).values, (meta.f == k).values
                m = lgb.train(dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,
                                   bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1,
                                   num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '8'))),
                              lgb.Dataset(A[tr], y[tr].astype(int)), num_boost_round=200)
                p[va] = m.predict(A[va])
            res.append(auc(y, p))
        out[nm] = dict(n_q=int(len(A)), n_c1=int(y.sum()), n_feats=int(A.shape[1]), auc_by_seed=res, auc=float(np.mean(res)))
    out['c_rel_ge075'] = bool(out['c_rel']['auc'] >= 0.75)
    out['reading'] = ('C_rel の AUC ≥ 0.75 なら「目印は残る」と記録 (閉じない)。行 1 でも「相対化は目印を消していない」と行の読みに書き、'
                      'J の守りの通過を相対化の効きと書かない (§3.1 G0e)')
    return out


def stage_pc2():
    """司令 11-02 (iii): G0e の分類器 (H 全体で学習、G0e と同じ設定・3 seed) を jnp_c1 (記述の panel、既に開いている) の
    分子単位の集約特徴に当て、P(C2) = 1 − P(C1) の平均を β″_abs の列と C_rel の列で比べる (np の C1 が C2 側に読まれる量)。
    C_rel の点・J-c1np・J-c1x・MM2-A の段 1 の値には触れない → p123-s0/pc2.json"""
    import lightgbm as lgb
    p = os.path.join(EV0, 'pc2.json')
    assert not os.path.exists(p), f'{p} は書き済み'
    X, base, cnt = h_table()
    J = pd.read_parquet(os.path.join(FEAT120, 'jnp_c1.parquet'))
    J['molecule_id'] = J.molecule_id.astype(str)
    assert J.y.any()
    J = rel(J, 'molecule_id')
    J['qid'] = J.molecule_id; J['layer'] = 'C1'; J['f'] = -1
    te = truth_e1(J)
    out = dict(prop='PROP-123', stage='p123-s0 P(C2) の検査 (凍結の前、記述、規則は変えない)', train_queries=cnt, panel='jnp_c1', n_mol=int(J.molecule_id.nunique()),
               f_e1raw_lt1=float((te < 1).mean()), arms={})
    for nm, cols in (('b2_abs', F_ABS), ('c_rel', F_REL)):
        A, meta = agg_feats(X, base, cols)
        y = (meta.layer == 'C1').values
        AJ, _ = agg_feats(J, pd.Series(True, index=J.index), cols)
        AJ = AJ[A.columns]
        ph, pj = [], []
        for sd in (7, 17, 27):
            m = lgb.train(dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,
                               bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1,
                               num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '8'))),
                          lgb.Dataset(A, y.astype(int)), num_boost_round=200)
            pj.append(1 - m.predict(AJ)); ph.append(1 - m.predict(A))
        pj = pd.Series(np.mean(pj, 0), index=AJ.index); ph = np.mean(ph, 0)
        lt = te.reindex(pj.index) < 1
        out['arms'][nm] = dict(pc2_mean=float(pj.mean()), pc2_median=float(pj.median()), frac_pc2_gt05=float((pj > 0.5).mean()),
                               by_e1raw=dict(lt1=dict(n=int(lt.sum()), pc2_mean=float(pj[lt].mean())), ge1=dict(n=int((~lt).sum()), pc2_mean=float(pj[~lt].mean()))),
                               h_insample=dict(C1=float(ph[y].mean()), C2=float(ph[~y].mean())))
    out['diff_c_rel_minus_b2_abs'] = out['arms']['c_rel']['pc2_mean'] - out['arms']['b2_abs']['pc2_mean']
    out['reading'] = ('jnp_c1 は全分子 C1 (np 型)。P(C2) が高い = 分子単位の特徴の分布が H の C2 に似る = 層の目印で C2 側に読まれうる量。'
                      'C_rel で下がれば相対化が目印を減らした分の直接の計測 (ρ の代わり)。P4 の記述に添え、規則は変えない (司令 11-02)')
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('pc2', json.dumps({k: {kk: v[kk] for kk in ('pc2_mean', 'frac_pc2_gt05', 'by_e1raw')} for k, v in out['arms'].items()}, ensure_ascii=False))


def stage_gate0():
    X, base, cnt = h_table()
    log('学習の問い', cnt, 'FEATC', FEATC)
    for c in F_REL + F_ABS:
        assert c in X.columns, c
        assert X.loc[base, c].notna().any(), ('全欠けの列', c)
    sl = json.load(open(os.path.join(EV0, 'slopes.json')))['fixed']
    out = dict(prop='PROP-123', stage='p123-s0 gate0 (H だけ、panel の点は見ない)', featc=os.path.relpath(FEATC, PR), e1h=os.path.relpath(E1H, PR),
               train_queries=cnt, G0b=dict(c1=cnt.get('C1', 0), line=150, pass_=cnt.get('C1', 0) >= 150))
    out['G0a'] = g0a(X, base)
    log('G0a', json.dumps(out['G0a'], ensure_ascii=False)[:600])
    out['G0e'] = g0e(X, base)
    log('G0e', json.dumps(out['G0e'], ensure_ascii=False))
    out['G0d'] = g0d(X, base, sl)
    log('G0d', json.dumps({k: v for k, v in out['G0d'].items() if k != 'n_trees'}, ensure_ascii=False))
    tag = os.environ.get('P123_TAG', '')
    os.makedirs(EV0, exist_ok=True)
    json.dump(out, open(os.path.join(EV0, f'gate0{tag}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('gate0 を書いた', tag)


# ================================================================ 段 1 (pctl → freeze → rule → run)
EVS = os.environ.get('P123_EVS', os.path.join(ROOT, 'experiments/evidence/p123-s1'))
EVR = os.environ.get('P123_EVR', EVR)                                        # rule の smoke は scratchpad へ逃がす
PCTL = os.environ.get('P123_PCTL', os.path.join(EV0, 'pctl.json'))
PRED = os.environ.get('P123_PRED', os.path.join(PR, 'p123/pred'))
JC1NP = os.path.join(PR, 'p122/featc/j_c1np.parquet')                       # J-c1np (e1_J− の点つき、p122 1c)
JC1X = os.path.join(PR, 'p123/featc/j_c1x.parquet')                         # J-c1x (段 0b、在れば読む)
JC1X_NP = os.path.join(EV0, 'jc1x_np.json')                                 # J-c1x の np 型の割り (段 0b、在れば読む)
V5J = os.path.join(PR, 'p123/v5j/per_mol.parquet')                          # v5_J− (段 0c、在れば読む)
V5J_VARIANT = 'v5_jminus'
LINE, GUARD_C1, GUARD_J = 0.004, -0.006, -0.010
LB_LINE = 0.003
INA = FT.INA
P122_N_TREES_UNW = 193
VERDICT = {1: 'adopted-info', 2: 'info', 3: 'rejected'}
RATIO_SRC = ['lib', 'lib_gap', 'nq03', 'nq07', 'nref']                      # 比の列の素 (H11 で ×c)
A_SRC_RULE = 'aprime'                                                        # 9 lane の A の列の出所 (司令 11-03 (1))
A_SRC = os.environ.get('P123_A_SRC', A_SRC_RULE)
APRIME = os.path.join(PR, 'p121/a0/A')
A_SWAP = A_FEATS + ['A_a', 'A_a_rank']
DIFF_SRC = ['pc_z']                                                         # rel() が差に直す素 (H11 で +c)。e1_gap・A_a_gap・frag_gap は保存の差


def lanes9():
    from p120_feat import LANES9
    return list(LANES9)


def jpair(per, ref, seed=20261103, B=2000):
    """per: (8, n) の腕の RR、ref: (n,) の基準の RR。分子の bootstrap B 回 + τ (SD(seed ごとの平均の差) / √8)"""
    per = np.asarray(per, float); ref = np.asarray(ref, float)
    assert per.shape[1] == len(ref) and len(ref) > 0
    d = per.mean(0) - ref
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    tau = float((per - ref).mean(1).std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else 0.0
    se = float(b.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
    return dict(n=int(len(d)), mrr=float(per.mean()), ref_mrr=float(ref.mean()), d=float(d.mean()), se=se, tau=tau, s=s,
                lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s))


def truth_e1(F):
    """分子ごとの正解の e1_raw (集合の正解の行の最大。正解が集合に無い・e1 の点が無いは -inf = < 1 の帯、gate0 と同じ規則)"""
    mids = F.molecule_id.astype(str).unique()
    te = F[F.y].assign(molecule_id=lambda d: d.molecule_id.astype(str)).groupby('molecule_id').e1_raw.max()
    return te.reindex(mids).fillna(-np.inf)


def truth_lib_q(F):
    tl = F[F.y].assign(molecule_id=lambda d: d.molecule_id.astype(str)).groupby('molecule_id').lib.max()
    tl = tl.reindex(F.molecule_id.astype(str).unique())
    return dict(n_in_set=int(tl.notna().sum()), q=[round(float(x), 3) for x in np.nanpercentile(tl, [25, 50, 75])] if tl.notna().any() else None,
                f_lt05=float((tl < 0.5).mean()))


def v5j_load():
    """v5_J− の分子ごとの正解の順位 (段 0c)。期待する形 (段 0c と要確認): 列 lane・molecule_id・variant と、順位 (r_post / rank / pos、0 = 25 本の外)
    か rr。戻り値 {lane: Series(index=molecule_id, RR)} か None (無い)"""
    if not os.path.exists(V5J):
        return None
    V = pd.read_parquet(V5J)
    assert {'lane', 'molecule_id', 'variant'} <= set(V.columns), ('v5j の列', V.columns.tolist())
    V = V[V.variant == V5J_VARIANT].copy()
    assert len(V), f'v5j に variant {V5J_VARIANT} の行が無い'
    V['molecule_id'] = V.molecule_id.astype(str)
    rc = next((c for c in ('rr', 'r_post', 'rank', 'pos') if c in V.columns), None)
    assert rc is not None, ('v5j に順位の列が無い', V.columns.tolist())
    V['_rr'] = V[rc].astype(float) if rc == 'rr' else FT.rr(V[rc].fillna(0).values)
    assert not V.duplicated(['lane', 'molecule_id']).any(), 'v5j の (lane, molecule_id) が重複'
    return {l: g.set_index('molecule_id')._rr for l, g in V.groupby('lane')}


def v5j_health():
    """段 0c の evidence (p123-s0/v5j_score.json) から H12・H13 を読む (runner 5 で形に合わせて明示に)。
    H12 = lanes.<j_c1np|j_c1x>.H12.pass (両 lane とも True)、H13 = H13.pass_ (MM2-A 3 lane の |v5_J− − v5| ≤ 0.005)"""
    f = os.path.join(EV0, 'v5j_score.json')
    out = dict(files=[os.path.relpath(f, ROOT)])
    if not os.path.exists(f):
        out.update(H12=dict(raw=None, pass_=None), H13=dict(raw=None, pass_=None), usable=False, status='未測 (v5j_score.json が無い)')
        return out
    J = json.load(open(f))
    h12 = {l: (J['lanes'].get(l) or {}).get('H12') for l in ('j_c1np', 'j_c1x')}
    ok12 = all(isinstance(v, dict) and v.get('pass') is True and v.get('n_diff_str') == 0 and v.get('n_diff_rpost') == 0 for v in h12.values())
    h13 = J.get('H13') or {}
    ok13 = bool(h13.get('pass_') is True and abs(float(h13.get('d', 1))) <= 0.005)
    out['H12'] = dict(raw={l: {k: v.get(k) for k in ('n_diff_str', 'n_diff_rpost', 'pass')} if isinstance(v, dict) else None for l, v in h12.items()}, pass_=ok12)
    out['H13'] = dict(raw={k: h13.get(k) for k in ('n', 'd', 'lo', 'hi', 'line', 'pass_')}, pass_=ok13)
    out['ref_mrr'] = {l: J['lanes'][l]['mrr'] for l in J['lanes'] if l in ('j_c1np', 'j_c1x')}
    out['usable'] = bool(ok12 and ok13)
    out['status'] = '使う' if out['usable'] else '未測 (論点 5 の予備: H12/H13 の外れ)'
    return out


def path_mols():
    """B2 (a_out の正解の経路) を通った正解の分子 (b2_aout.json の path_mols)。J の守りの副の読みで抜く (司令 11-03 (2))"""
    B = json.load(open(os.path.join(EV0, 'b2_aout.json')))['lanes']
    return {'j_c1np': sorted(B['j_c1']['path_mols']), 'j_c1x': sorted(B['j_c1x']['path_mols'])}


def jc1x_np_frac():
    """段 0b の np 型の割り (jc1x_np.json、scripts/p123_jc1x.py --stage np)。J-c1x と J-c1np (j_c1np_ref) を同じ関数で数えた
    frac_e1raw_lt1 (A の集合に正解 ∧ e1 の点ありの問いで、A の順で最初の正解の e1_raw < 1) を読む → (f_x, f_np, json)。無ければ (None, None, None)"""
    if not os.path.exists(JC1X_NP):
        return None, None, None
    J = json.load(open(JC1X_NP))
    g = lambda k: (J.get(k) or {}).get('frac_e1raw_lt1')  # noqa: E731
    fx, fn = g('j_c1x'), g('j_c1np_ref')
    return (float(fx) if isinstance(fx, (int, float)) else None), (float(fn) if isinstance(fn, (int, float)) else None), J


# ---------------------------------------------------------------- 行 (§3.4、MC と run で同じ式)
def rows_vec(md, ms, cd, cs, jn=None, jx=None, loo=None, ina=None, jn_sub=None, jx_sub=None):
    """md/ms = 主 Δ の点と s、cd/cs = MM2-A の G_C1 の点と s、jn/jx = (点, s) か None (未測)、loo = MB32 の 1 分子抜きの最小、ina = INA 抜き。
    行 3: 主の上端 < 0 / G_C1 の上端 < 0 かつ点 < −0.006 / 測れた J の全部で上端 < 0 かつ点 < −0.010 (2 つの J の片方だけの止めは行 2)。
    行 1: 主 ≥ +0.004 かつ下端 > 0・G_C1 ≥ −0.006・J-c1np ≥ −0.010 (未測なら行 1 に入らない)・J-c1x ≥ −0.010 (未測なら provisional)・loo・ina ≥ +0.004。
    jn_sub/jx_sub = 副の読み (B2 の経路を通った正解の分子を抜いた J の守り、司令 11-03 (2))。与えられたら J ごとに
    止め = 主 or 副 (発火の側で読む)、行 1 の通過 = 主 and 副 の点 ≥ −0.010"""
    md, ms, cd, cs = (np.asarray(x, float) for x in (md, ms, cd, cs))
    r3_main = md + 1.96 * ms < 0
    r3_c1 = (cd + 1.96 * cs < 0) & (cd < GUARD_C1)
    def stop1(v):
        return (np.asarray(v[0], float) + 1.96 * np.asarray(v[1], float) < 0) & (np.asarray(v[0], float) < GUARD_J)
    stops, stops_main, stops_sub = {}, {}, {}
    for k, v, vs in (('j_c1np', jn, jn_sub), ('j_c1x', jx, jx_sub)):
        if v is None:
            continue
        stops_main[k] = stop1(v)
        stops[k] = stops_main[k]
        if vs is not None:
            stops_sub[k] = stop1(vs)
            stops[k] = stops[k] | stops_sub[k]
    r3_j = np.logical_and.reduce(list(stops.values())) if stops else np.zeros_like(md, bool)
    r3 = r3_main | r3_c1 | r3_j
    r1 = (md >= LINE) & (md - 1.96 * ms > 0) & (cd >= GUARD_C1)
    r1 = (r1 & (np.asarray(jn[0], float) >= GUARD_J)) if jn is not None else np.zeros_like(md, bool)
    if jn is not None and jn_sub is not None:
        r1 = r1 & (np.asarray(jn_sub[0], float) >= GUARD_J)
    if jx is not None:
        r1 = r1 & (np.asarray(jx[0], float) >= GUARD_J)
        if jx_sub is not None:
            r1 = r1 & (np.asarray(jx_sub[0], float) >= GUARD_J)
    if loo is not None:
        r1 = r1 & (np.asarray(loo, float) >= LINE)
    if ina is not None:
        r1 = r1 & (np.asarray(ina, float) >= LINE)
    row = np.where(r3, 3, np.where(r1, 1, 2))
    dis = (stops['j_c1np'] ^ stops['j_c1x']) if len(stops) == 2 else np.zeros_like(md, bool)
    return dict(row=row, r3_main=r3_main, r3_c1=r3_c1, r3_j=r3_j, j_stops=stops, j_stops_main=stops_main, j_stops_sub=stops_sub, j_disagree=dis,
                provisional=(row == 1) & (jx is None))


# ---------------------------------------------------------------- pctl (G0c の陽性対照、凍結の前)
def stage_pctl():
    """β′_unw を p122 と同じ設定 (h ∪ h_c1′ = p122/featc/h_c1、F_ALLOW 28 列、帯の重みなし、木 193、8 seed) で学び直し、
    J-c1np・J-c1x を採点して v5_J− と paired 差。identity = J-c1np の順位が p122/pred/ranks.pkl と全分子一致・MRR が p122-s1 を再現"""
    import p122_fit as P2
    allow_missing = os.environ.get('P123_PCTL_ALLOW_MISSING') == '1'
    have_x, have_v = os.path.exists(JC1X), os.path.exists(V5J)
    assert allow_missing or (have_x and have_v), (f'入力が揃っていない (j_c1x {have_x}・v5j {have_v})。'
                                                  '揃わないまま未測で書くなら P123_PCTL_ALLOW_MISSING=1')
    assert not os.path.exists(PCTL), f'{PCTL} は書き済み (上書きしない)'
    cfg = P2.ARMS['bp_allow_unw']
    tr122 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-rule/trees.json')))['arms']['bp_allow_unw']
    n = tr122['n_trees']
    assert n == P122_N_TREES_UNW, n
    X, base, cnt = P2.h_table('h_c1p')
    assert cnt == tr122['queries'], ('β′_unw の学習の問いが p122 と違う', cnt, tr122['queries'])
    T = X[base].reset_index(drop=True)
    FL = {'j_c1np': pd.read_parquet(JC1NP)}
    if have_x:
        FL['j_c1x'] = pd.read_parquet(JC1X)
    for l, F in FL.items():
        F['molecule_id'] = F.molecule_id.astype(str)
        miss = [c for c in cfg['feats'] if c not in F.columns]
        assert not miss, (l, '列が無い', miss)
        assert F.y.any(), (l, '正解の行が 0')
    rk = {}
    for sd in SEEDS8:
        bst = P2.train(T, cfg, sd, n)
        assert bst.current_iteration() == n
        for l, F in FL.items():
            rk[(l, sd)] = {m: int(v) for m, v in FT.ranks(F, bst.predict(F[cfg['feats']])).items()}
        log('pctl seed', sd)
    # identity
    rk122 = pickle.load(open(os.path.join(PR, 'p122/pred/ranks.pkl'), 'rb'))
    s122 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-s1/s1.json')))
    mids_np = sorted(FL['j_c1np'].molecule_id.unique())
    mism = sum(int(rk[('j_c1np', sd)].get(m, 0) != rk122[('bp_allow_unw', sd)].get(('j_c1np', m), 0)) for sd in SEEDS8 for m in mids_np)
    mrr_np = float(np.mean([FT.rr([rk[('j_c1np', sd)].get(m, 0) for m in mids_np]).mean() for sd in SEEDS8]))
    ident = dict(j_c1np_mrr=mrr_np, j_c1np_mrr_p122=s122['j_c1np']['bp_allow_unw']['mrr'], rank_mismatch_mol_seed=int(mism), n_mol=len(mids_np))
    ident['pass_'] = bool(mism == 0 and abs(mrr_np - ident['j_c1np_mrr_p122']) < 1e-9)
    assert ident['pass_'], ('pctl の identity が通らない', ident)
    # v5_J− と paired 差
    V = v5j_load(); vh = v5j_health(); PATHM = path_mols()
    lanes = {}
    for l, F in FL.items():
        mids = sorted(F.molecule_id.unique())
        per = np.array([FT.rr([rk[(l, sd)].get(m, 0) for m in mids]) for sd in SEEDS8])
        rec = dict(n=len(mids), beta_unw_mrr=float(per.mean()))
        if V is None or l not in V:
            rec['v5j'] = '未測 (v5_J− の分子ごとの表が無い)'
        else:
            miss = [m for m in mids if m not in V[l].index]
            assert not miss, (l, 'v5_J− に居ない分子', len(miss), miss[:5])
            rec.update(jpair(per, V[l].reindex(mids).values))
            rec['v5j_extra_mol'] = int(len(set(V[l].index) - set(mids)))
            pm = set(PATHM[l]) & set(mids)
            keep = np.array([m not in pm for m in mids])
            rec['excl_path'] = dict(jpair(per[:, keep], V[l].reindex(mids).values[keep]), n_excluded=int((~keep).sum()),
                                    role='副の読み (B2 の経路を通った正解の分子を抜く、司令 11-03 (2))。pctl では記録だけ')
        lanes[l] = rec
    # 構成 (J-c1x と J-c1np を並べる。np_score・ペプチド・脂質・質量は jc1x_count.json、正解の e1_raw・lib は特徴の表から)
    cnt_json = json.load(open(os.path.join(EV0, 'jc1x_count.json')))
    comp = {}
    for l, F in FL.items():
        te = truth_e1(F)
        cc = dict(cnt_json.get('composition', {}).get(l, {}))
        if 'n' in cc:
            cc['n_count_json'] = cc.pop('n')
        comp[l] = dict(cc, n=int(F.molecule_id.nunique()), f_e1raw_lt1=float((te < 1).mean()),
                       f_truth_in_set=float(F[F.y].molecule_id.nunique() / F.molecule_id.nunique()),
                       truth_lib=truth_lib_q(F))
    if 'j_c1x' not in comp:
        comp['j_c1x'] = dict(cnt_json.get('composition', {}).get('j_c1x', {}), f_e1raw_lt1=None, note='j_c1x.parquet が無い (段 0b 未着)')
    fx_json, fnp_json, J_np = jc1x_np_frac()
    comp['jc1x_np_json'] = dict(path=os.path.relpath(JC1X_NP, ROOT), present=J_np is not None, f_e1raw_lt1_j_c1x=fx_json, f_e1raw_lt1_j_c1np=fnp_json,
                                content=J_np)
    # G0c の判定 (np 型の割りは jc1x_np.json を正とし、J-c1np も同じ関数の値で比べる。無ければ特徴の表から gate0 の規則で)
    use_json = fx_json is not None and fnp_json is not None
    fx = fx_json if use_json else comp['j_c1x'].get('f_e1raw_lt1')
    fnp = fnp_json if use_json else comp['j_c1np']['f_e1raw_lt1']
    nx = comp['j_c1x'].get('n') if have_x else cnt_json.get('n_after_r95')
    px = lanes.get('j_c1x', {})
    reasons = []
    ok_n = nx is not None and nx >= 200
    ok_f = fx is not None and fx >= 0.3
    ok_p = isinstance(px.get('d'), float) and px['d'] < GUARD_J
    if not ok_n:
        reasons.append(f'n {nx} < 200')
    if not ok_f:
        reasons.append(f'正解の e1_raw < 1 の割合 {fx} < 0.3 か未測')
    if not ok_p:
        reasons.append(f'陽性対照 β′_unw − v5_J− の点 {px.get("d")} が −0.010 以上か未測')
    if not vh['usable']:
        reasons.append('v5_J− が使えない (H12・H13)')
    use_x = bool(ok_n and ok_f and ok_p and vh['usable'] and have_x)
    G0c = dict(
        j_c1x=dict(n=nx, f_e1raw_lt1=fx, f_np_ref=fnp,
                   f_source='jc1x_np.json (frac_e1raw_lt1)' if use_json else '特徴の表 (truth_e1: 正解の行の最大、欠けは < 1)',
                   pctl_d=px.get('d'), pctl_hi=px.get('hi'), ok=dict(n=ok_n, np_type=ok_f, pctl=ok_p, v5j=vh['usable']), use=use_x,
                   status='使う' if use_x else '未測 (行 1 は provisional、行 3 の J は J-c1np だけで)', reasons=reasons,
                   weak_points='非 timsTOF (timsTOF 0)・J-alt は PROP-117 で C2a 型の判定に使用・FPNet が qfull なら z・PC は学習内 (論点 4)'),
        v5j=vh,
        reading=('陽性対照は β′ 型の失敗 (np の C1 の損) を J-c1x が検出できるかの検査。J-c1x を使うのは 4 条件 (n・np 型・陽性対照・v5_J−) が揃うときだけ。'
                 'v5_J− が使えないと J の守りは 2 つとも未測 (C_rel − v5_J− が作れない)、行 1 に入らない (rules.json の lines)'))
    out = dict(prop='PROP-123', stage='p123-s0 G0c 陽性対照 (pctl、凍結の前、C_rel の点は見ない)',
               arm=dict(name='bp_allow_unw', feats=cfg['feats'], n_trees=n, seeds=SEEDS8, train='h ∪ h_c1′ (p122/featc/h_c1・p122/e1h)、帯の重みなし', queries=cnt),
               identity=ident, lanes=lanes, composition=comp, G0c=G0c)
    os.makedirs(os.path.dirname(PCTL), exist_ok=True)
    json.dump(out, open(PCTL, 'w'), indent=1, ensure_ascii=False, default=float)
    log('pctl を書いた', json.dumps(dict(lanes={l: {k: v for k, v in r.items() if k in ('n', 'd', 'hi')} for l, r in lanes.items()},
                                         G0c={k: G0c['j_c1x'][k] for k in ('use', 'status')}, v5j=vh['status']), ensure_ascii=False, default=float))


# ---------------------------------------------------------------- freeze (規則の凍結、panel の C_rel の点を見る前)
def forecast(g0, s122, pc, f_jnp):
    """§10 司令の判断の予測の登録し直し。式:
      P2 (MM2-A の G_C1) = β′_unw の G_C1 [p122-s1] + k·ΔC1 [G0d]、k ~ U[0,1] (C1 の伝わりの傾きは符号まで食い違う、論点 6)
      P3a/P3b = β′_unw の C2a/C2b [p122-s1] + 傾き (1.218 / 0.158) × ΔC2a/ΔC2b [G0d]
      P1 = G0d の見込みの D3 (= 0.043 + 0.3·1.218·ΔC2a + 0.3·0.158·ΔC2b) + 0.2·k·ΔC1 (C1 の項を別に)
      P4 (J-c1np の C_rel − v5_J−、記述・識別されない) = L0·(1 − ρ) [L0 < 0 のとき] (+ 併記: k·(f·ΔC1_lt1 + (1 − f)·ΔC1_ge1))
         L0 = β′_unw − v5_J− (pctl の実測、v5_J− が無ければ jnp_c1 の β′_unw − v5 で代用)、f = 正解の e1_raw < 1 の割合、
         ρ = 相対化が水準の目印の損を戻す割合、事前分布 3 本 (中心 U[0,1] / 三角 (0, ρ_G0e, 1) / U[0.5,1])、ρ_G0e = (AUC_abs − AUC_rel) / (AUC_abs − 0.5)、
         第 2 項 = H で相対化が C1 の帯ごとに払った直接の費用 (P7b の逆向き) を J の帯の構成で混ぜたもの
      P5 = P4 × f_x / f_np (np 型の割りで比例、司令の指示)。P6 (jnp_c1、記述) = P4 の式で L0 = jnp_c1 の β′_unw − v5・f = jnp_c1 の割り
      P8 (C_rel − β″_abs の D3、記述) = 0.2·k·ΔC1 + 0.3·1.218·ΔC2a + 0.3·0.158·ΔC2b"""
    rng = np.random.default_rng(20261102)
    N = 400_000
    G = g0['G0d']['layers']; F3 = g0['G0d']['d3_forecast']; sa, sb = F3['slope_C2a'], F3['slope_C2b']
    cb = s122['contrasts']['bp_allow_unw']
    nd = lambda x: rng.normal(x['d'], x['s'], N)  # noqa: E731
    k = rng.uniform(0, 1, N)
    dC1, dC2a, dC2b, dlt, dge = nd(G['C1']), nd(G['C2a']), nd(G['C2b']), nd(G['C1_e1raw_lt1']), nd(G['C1_e1raw_ge1'])
    d3f = rng.normal(F3['d'], np.sqrt(F3['se'] ** 2 + F3['tau'] ** 2), N)
    P2 = cb['C1']['d'] + k * dC1
    P3a = cb['C2a']['d'] + sa * dC2a; P3b = cb['C2b']['d'] + sb * dC2b
    P1 = d3f + 0.2 * k * dC1
    P8 = 0.2 * k * dC1 + 0.3 * sa * dC2a + 0.3 * sb * dC2b
    ae, ar = g0['G0e']['b2_abs']['auc'], g0['G0e']['c_rel']['auc']
    rho_g0e = float(np.clip((ae - ar) / (ae - 0.5), 0, 1))
    # ρ の事前分布 3 本 (司令 11-02 の判断: ρ は G0e で識別されない → 中心は U[0,1]、0.11 は AUC を除去率と読んだ下側)
    RHO = {'U01': rng.uniform(0, 1, N), 'tri': rng.triangular(0, max(rho_g0e, 1e-9), 1, N), 'U05': rng.uniform(0.5, 1, N)}
    RHO_LBL = {'U01': 'U[0,1] (中心)', 'tri': f'三角 (0, {rho_g0e:.2f}, 1) (G0e を除去率と読んだ下側)', 'U05': 'U[0.5,1] (設計の前提)'}
    rho = RHO['U01']
    L = pc['lanes']
    vh_ok = pc['G0c']['v5j']['usable']
    comp = pc['composition']
    f_np = pc['G0c']['j_c1x'].get('f_np_ref') or comp['j_c1np']['f_e1raw_lt1']   # f_x と同じ定義の J-c1np の割り
    f_x = pc['G0c']['j_c1x']['f_e1raw_lt1']
    jnp = cb['jnp_c1']
    if vh_ok and isinstance(L['j_c1np'].get('d'), float):
        L0np = dict(d=L['j_c1np']['d'], s=L['j_c1np']['s'], src='pctl: β′_unw − v5_J− (J-c1np)')
    else:
        L0np = dict(d=jnp['d'], s=jnp['se'], src='代用: p122-s1 の jnp_c1 の β′_unw − v5 (v5_J− が未測)')
    L0j = rng.normal(L0np['d'], L0np['s'], N)

    def p4(L0, f, r=rho, second=False):
        x = np.where(L0 < 0, L0 * (1 - r), L0)
        return x + k * (f * dlt + (1 - f) * dge) if second else x
    P4 = p4(L0j, f_np)                                         # 中心: ρ ~ U[0,1]、P7b の第 2 項なし
    P5 = P4 * (f_x / f_np) if (f_x is not None and f_np) else None
    P6 = p4(rng.normal(jnp['d'], jnp['se'], N), f_jnp)
    p4_var = {}
    for rk_, r_ in RHO.items():
        for sec in (False, True):
            x = p4(L0j, f_np, r_, sec)
            p4_var[f'{rk_}{"+P7b" if sec else ""}'] = dict(rho=RHO_LBL[rk_], p7b_second_term=sec, median=round(float(np.median(x)), 4),
                                                          q05=round(float(np.percentile(x, 5)), 4), q95=round(float(np.percentile(x, 95)), 4),
                                                          p_ge_line=round(float((x >= GUARD_J).mean()), 3))
    L0x_m = L.get('j_c1x', {}).get('d') if isinstance(L.get('j_c1x', {}).get('d'), float) else None
    P5_ratio = P5
    if L0x_m is not None and vh_ok:   # runner 5: J-c1x の β′ の損は pctl で実測された → 中心は実測の L0x から (比で写した値は併記)
        L0xd = rng.normal(L0x_m, L['j_c1x']['s'], N)
        P5 = np.where(L0xd < 0, L0xd * (1 - rho), L0xd)
        P5_tri = np.where(L0xd < 0, L0xd * (1 - RHO['tri']), L0xd); P5_U05 = np.where(L0xd < 0, L0xd * (1 - RHO['U05']), L0xd)
    else:
        P5_tri = P5_U05 = None
    P4_design = p4(L0j, f_np, RHO['U05'])
    P4_rho_only = p4(L0j, f_np, RHO['tri'])

    def summ(x, nd_=4):
        return dict(median=round(float(np.median(x)), nd_), mean=round(float(x.mean()), nd_),
                    q05=round(float(np.percentile(x, 5)), nd_), q95=round(float(np.percentile(x, 95)), nd_))
    c1_term = dict(formula='0.2·k·ΔC1、k ∈ [0, 1]', k1=round(0.2 * G['C1']['d'], 4),
                   range=[round(0.2 * min(0, G['C1']['lo']), 4), round(0.2 * max(0, G['C1']['hi']), 4)])
    P = {
        'P1': dict(what='主 Δ C_rel − v5 (D3)', d3_forecast_G0d=dict(d=round(F3['d'], 4), lo=round(F3['lo'], 4), hi=round(F3['hi'], 4)),
                   c1_term=c1_term, center_k1=round(F3['d'] + 0.2 * G['C1']['d'], 4), mc=summ(P1),
                   note='G0d の見込みの D3 は ΔC1 を含まない (落とし穴 (a))。C1 の項を別に足す。β′_unw の D3 0.043 自身の panel の s 0.013 は含めない (測りの雑音は行の MC で足す)'),
        'P2': dict(what='G_C1 (MM2-A)', base=round(cb['C1']['d'], 4), center_k1=round(cb['C1']['d'] + G['C1']['d'], 4), mc=summ(P2)),
        'P3a': dict(what='G_C2a (MB32)', base=round(cb['C2a']['d'], 4), slope=sa, center=round(cb['C2a']['d'] + sa * G['C2a']['d'], 4), mc=summ(P3a)),
        'P3b': dict(what='G_C2b', base=round(cb['C2b']['d'], 4), slope=sb, center=round(cb['C2b']['d'] + sb * G['C2b']['d'], 4), mc=summ(P3b)),
        'P4': dict(what='J-c1np の C_rel − v5_J− — 記述の予測・[仮]・識別されない (司令 11-02、P4 の式のレビュー)', L0=L0np, f_e1raw_lt1=f_np,
                   rho_g0e=round(rho_g0e, 3), rho_prior_center='U[0,1]', formula_center='L0·(1 − ρ) [L0 < 0 のとき]、ρ ~ U[0,1]、P7b の第 2 項は中心に足さない (帯の差 −0.015±0.027 で有意でない、併記)',
                   mc=summ(P4), p_ge_line=round(float((P4 >= GUARD_J).mean()), 3),
                   threshold_rho=round(float(1 - GUARD_J / L0np['d']), 3) if L0np['d'] < 0 else None,
                   variants=p4_var,
                   p_ge_line_design_premise=round(float((P4_design >= GUARD_J).mean()), 3),
                   p_ge_line_rho_tri=round(float((P4_rho_only >= GUARD_J).mean()), 3),
                   pc2=dict(source='experiments/evidence/p123-s0/pc2.json (G0e の分類器を H 全体で学び jnp_c1 に当てた P(C2) の平均)',
                            b2_abs=0.644, c_rel=0.675, frac_gt05=[0.66, 0.76], e1raw_lt1=[0.673, 0.672], e1raw_ge1=[0.591, 0.682],
                            reading='相対化は np の C1 が C2 側に読まれる量を減らさない (≥ 1 の帯ではむしろ増える) → P4 の中心を下げる向きの証拠 (規則は変えない)'),
                   not_design_value='起案時の「jnp_c1 型の損を −0.010 以上へ戻す見込み 3〜5 割」はこのモデルの値ではない (起案時の目安)',
                   decision_use='P4 の値で行・LB・段 2 の判断を変えない (rows_vec は J の実測だけで行を決める)',
                   reading=('ρ (相対化が水準の目印の損を戻す割合) は G0e では識別されない: AUC 差の 0.5 基準の分母に水準以外の列の正当な判別力が入るため。'
                            '確率は ρ の事前分布のうち線を越える ρ ≥ threshold_rho の質量そのもの。3 本の事前分布と P7b の第 2 項の有無を variants に並べる')),
        'P5': (dict(what='J-c1x の C_rel − v5_J− (記述、P4 と同じ扱い)', L0=dict(d=L0x_m, src='pctl: β′_unw − v5_J− (J-c1x)'),
                    formula_center='L0x·(1 − ρ)、ρ ~ U[0,1] (P4 と同じ形)、L0x = pctl の実測', mc=summ(P5), p_ge_line=round(float((P5 >= GUARD_J).mean()), 3),
                    note=('runner 5 の変更 (凍結の前、要確認): 司令の指示 (P4 × f_x / f_np) は J-c1x の β′ の損が未測の時の写し方。pctl で J-c1x の β′_unw − v5_J− が '
                          f'{L0x_m:+.4f} と実測され、比で写した L0 ({L0np["d"] * f_x / f_np:+.4f}) の約 {abs(L0x_m / (L0np["d"] * f_x / f_np)):.2f} 倍しかない '
                          '(J-c1x は β′ 型の失敗を弱くしか見ない) ので、中心を実測の L0x から作る。比で写した値は ratio_version に併記'),
                    ratio_version=dict(ratio=round(f_x / f_np, 3), f_e1raw_lt1=f_x, mc=summ(P5_ratio), p_ge_line=round(float((P5_ratio >= GUARD_J).mean()), 3)))
               if (P5 is not None and L0x_m is not None) else dict(what='J-c1x の C_rel − v5_J−', status='未測 (np 型の割りか pctl の実測が無い)')),
        'P6': dict(what='jnp_c1 の C_rel − v5 (記述、v5 は J を学習内)', L0=dict(d=jnp['d'], s=jnp['se']), f_e1raw_lt1=f_jnp, mc=summ(P6)),
        'P7': dict(what='G0d の ΔC1 / ΔC2a / ΔC2b (H の OOF、C_rel − β″_abs) — 実測で置換',
                   measured={ly: {kk: round(G[ly][kk], 4) for kk in ('d', 'lo', 'hi')} for ly in ('C1', 'C2a', 'C2b')},
                   design='−0.01〜0 / −0.06〜0 / −0.04〜0 [仮]'),
        'P7b': dict(what='ΔC1 の正解の e1_raw の帯別 (< 1 / ≥ 1)', measured=dict(lt1=round(G['C1_e1raw_lt1']['d'], 4), ge1=round(G['C1_e1raw_ge1']['d'], 4)),
                    design='< 1 の帯で ≥ ≥ 1 の帯 [仮]', result='H で逆向き (相対化は水準の弱い C1 で損)。帯の差は有意でないので P4 の中心には足さず、第 2 項つきの値を variants に併記'),
        'P7c': dict(what='G0e の AUC (β″_abs / C_rel)', measured=[round(ae, 3), round(ar, 3)], design='0.85〜0.95 / 0.65〜0.80 [仮]', result='C_rel ≥ 0.75 → 目印は残る'),
        'P8': dict(what='C_rel − β″_abs の D3 (記述)', mc=summ(P8)),
    }
    rat = (f_x / f_np) if P5 is not None else 1.0
    draws = dict(P1=P1, P2=P2, P4=P4, P5=P5, P4_tri=P4_rho_only, P5_tri=P5_tri if P5_tri is not None else P4_rho_only * rat,
                 P4_U05=P4_design, P5_U05=P5_U05 if P5_U05 is not None else P4_design * rat)
    return P, draws


def row_table(P, draws, pc):
    """§3.4 の行の確率を新しい予測の中心で計算し直す (MC 40 万回、主と守りの相関は無視)。雑音の s = 主 0.014・G_C1 0.0056 (§3.4)、
    J は pctl の β′_unw − v5_J− の s (無ければ 0.020 / 0.022)。セル = 行 1 / 行 3 / 行 2 / 案 B で LB (= 1 − 行 3)"""
    rng = np.random.default_rng(20261104)
    N = 400_000
    s_m, s_c = 0.014, 0.0056
    L = pc['lanes']
    s_n = L['j_c1np']['s'] if isinstance(L['j_c1np'].get('s'), float) else 0.020
    s_x = L['j_c1x']['s'] if isinstance(L.get('j_c1x', {}).get('s'), float) else 0.022
    med = lambda k: P[k]['mc']['median'] if 'mc' in P[k] else None  # noqa: E731
    p5 = med('P5') if med('P5') is not None else med('P4')
    L0n = P['P4']['L0']['d']; L0x = L['j_c1x']['d'] if isinstance(L.get('j_c1x', {}).get('d'), float) else L0n
    sc = {
        '新しい予測の中心': (med('P1'), med('P2'), med('P4'), p5),
        '予測の分布で積分 (ρ ~ U[0,1]、中心)': (draws['P1'], draws['P2'], draws['P4'], draws['P5'] if draws['P5'] is not None else draws['P4']),
        '併記: 予測の分布で積分 (ρ ~ 三角 (0, ρ_G0e, 1))': (draws['P1'], draws['P2'], draws['P4_tri'], draws['P5_tri']),
        '併記: 予測の分布で積分 (ρ ~ U[0.5,1])': (draws['P1'], draws['P2'], draws['P4_U05'], draws['P5_U05']),
        '守りが効く': (med('P1'), med('P2'), 0.0, 0.0),
        '得を失う': (0.0, 0.0, 0.0, 0.0),
        'C1 全体で下げる': (0.015, -0.015, 0.0, 0.0),
        'β′ 型 (L0 は pctl の実測か代用)': (0.043, 0.0075, L0n, L0x),
    }
    out = dict(setting=dict(N=N, s_main=s_m, s_c1=s_c, s_jc1np=s_n, s_jc1x=s_x, corr='主と守りの相関は無視',
                            sub='J の副の読み (経路抜き) は MC に入れない (主と 94〜97% 同じ分子で相関 ~1)'), cells='行 1 / 行 3 / 行 2 / 案 B で LB', table={})
    for nm, (tm, tc, tn, tx) in sc.items():
        md = np.asarray(tm) + rng.normal(0, s_m, N); cd = np.asarray(tc) + rng.normal(0, s_c, N)
        jn = np.asarray(tn) + rng.normal(0, s_n, N); jx = np.asarray(tx) + rng.normal(0, s_x, N)
        rec = {}
        for col, a in (('J 2 つ', dict(jn=(jn, s_n), jx=(jx, s_x))), ('J-c1x 未測', dict(jn=(jn, s_n))), ('J 両方未測', dict())):
            r = rows_vec(md, s_m, cd, s_c, **a)['row']
            p1, p3 = float((r == 1).mean()), float((r == 3).mean())
            rec[col] = [round(p1, 3), round(p3, 3), round(1 - p1 - p3, 3), round(1 - p3, 3)]
        tv = {kk: (round(float(np.mean(v)), 4) if v is not None else None) for kk, v in zip(('main', 'G_C1', 'j_c1np', 'j_c1x'), (tm, tc, tn, tx))}
        out['table'][nm] = dict(truth=tv, **rec)
    return out


def stage_freeze():
    p = os.path.join(EVR, 'rules.json')
    assert not os.path.exists(p), 'rules.json は凍結済み (上書きしない)'
    assert os.path.exists(PCTL), f'{PCTL} が無い (G0c の判定の前に凍結しない: --stage pctl を先に)'
    pc = json.load(open(PCTL))
    assert pc['identity']['pass_'], 'pctl の identity が通っていない'
    g0 = json.load(open(os.path.join(EV0, 'gate0.json')))
    sl = json.load(open(os.path.join(EV0, 'slopes.json')))['fixed']
    s122 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-s1/s1.json')))
    X, base, cnt = h_table()
    assert cnt == g0['train_queries'] == {'C1': 250, 'C2a': 654, 'C2b': 239}, ('学習の問いが gate0 と違う', cnt, g0['train_queries'])
    tj = truth_e1(pd.read_parquet(os.path.join(FEAT120, 'jnp_c1.parquet')))
    f_jnp = float((tj < 1).mean())
    P, draws = forecast(g0, s122, pc, f_jnp)
    RT = row_table(P, draws, pc)
    PATHM_FROZEN = path_mols()
    assert len(PATHM_FROZEN['j_c1np']) == 16 and len(PATHM_FROZEN['j_c1x']) == 13, {k: len(v) for k, v in PATHM_FROZEN.items()}
    G0c = pc['G0c']
    R = dict(
        prop='PROP-123', stage='p123-rule', frozen_before='C_rel・β″_abs・C_rel3 の判定の panel (9 lane・J-c1np・J-c1x・jnp_c1) の点を見る前。G0c (pctl) の後',
        arms={a: dict(feats=c['feats'], role=c['role']) for a, c in ARMS.items()} | {
            'v5': dict(role='主の基準 (p119/s1_per_mol_final の base = casmi26-p103s-src v6 の再生)'),
            'v5_jminus': dict(role='J の守りの基準 (v5 の再生の e1 を e1_J− に、段 0c、p123/v5j/per_mol.parquet の variant v5_jminus)'),
            'bp_allow_unw': dict(role='記述の基準 β′_unw (p122/pred/ranks.pkl の保存物、H1 で p122-s1 の D3・G_C1 を再現)')},
        features=dict(
            c_rel=F_REL, n_c_rel=len(F_REL), b2_abs=F_ABS, c_rel3=F_REL3,
            transform=dict(ratio='lib_r = lib / 分子の lib の最大・lib_gap_r = lib_gap / 分子の lib の最大 (最大 < 0.05 なら欠け、R8)、nq03_r・nq07_r・nref_r = 分子の最大との比 (最大 0 なら 0)',
                           diff='pc_zd = pc_z − 分子の pc_z の最大 (e1_gap・A_a_gap・frag_gap は保存の差のまま)', rank='rank 列はそのまま',
                           dropped='ctx_logwin・ctx_lay・ctx_nq・ctx_libmax・A_a・e1_raw・frag_z・fz・lib・lib_gap・nq03・nq07・nref・pc_z',
                           missing='欠けは欠けのまま、分子の最大は欠けでない候補で取る', group='判定の lane は molecule_id、H は qid'),
            design_changes=[
                dict(id='a', what='fz_r を作らない → C_rel は 20 列 (§2.2 の 21 から)', why='fz は符号のある上限の無い点で h の分子の 43% で分子の最大 < 0 → 比が定義できない。'
                     'R8 の床で欠けにすると欠けの型が新しい層の目印になる (論点 2 の懸念)。fz の相対は fz_z・fz_gap・rank_fz が持つ', approved='司令 11-02 了承、panel の点を見る前'),
                dict(id='b', what='lib_r に lib と同じ単調制約 (+)', why='同じ量の分子の中の正の定数倍なので向きは同じ', approved='司令 11-02 了承、panel の点を見る前')],
            monotone='fz・fz_z・fz_gap・lib・lib_r は +、rank_fz は − (H′ と同じ + lib_r)'),
        train=dict(
            queries=dict(rule='h ∪ h_c1″: h は p120_fit.h_table と同じ (h の use ∧ 集合に正解 ∧ e1 の群あり − gen51)、C1 = h_c1″ (p123/featc/h_c1 の use ∧ 集合に正解 ∧ e1 あり、p123/e1h)',
                         counts=cnt, assert_='gate0 の C1 250・C2a 654・C2b 239 と一致 (freeze・rule・run で assert)'),
            layer_weights=BASE_W, r=0.5, band_weights='なし (論点 3・7)', row_weight='w = 層の重み / 層の中の問いの数 / 問いの行数、平均 1 に正規化',
            lgbm='p117-rule の lgbm (binary)、p120 と同じ', seeds=SEEDS8,
            n_trees_rule=('gate0 と同じ規則: H の兄弟の塊 crc32(cid) % 5 の 5 割りの内側で、seed 7・logloss の早期停止 (p117-rule の early_stopping_rounds)、'
                          '検証の重みも同じ重みの関数。本数 = 5 割りの best_iteration の中央値。値は --stage rule が trees.json に書く (H だけ)'),
            n_trees_expected=dict(c_rel=g0['G0d']['n_trees']['c_rel']['median_seed7'], b2_abs=g0['G0d']['n_trees']['b2_abs']['median_seed7'],
                                  note='gate0 の seed 7 の中央 (rule はこれを再現するはず、c_rel3 は新規)')),
        score=dict(final='C の点の降順 (同点は A_a の順位)、metric key の重複除去、上位 25 (p120_fit.ranks)。p122 と同じ', point='8 seed の RR の平均',
                   main='再生の 9 lane の D3 中心の C_rel − v5 (s1_per_mol_final の base)。p119_score.contrast (層ごとの塊の paired bootstrap 2,000 回)',
                   tau='SD(seed ごとの D3 の主 Δ) / √8', s='√(SE_boot² + τ²)', ci='点 ± 1.96 s',
                   g_c1='MM2-A (C1 のセル) の G_C1、s_C1 = √(SE_boot² + τ_C1²)',
                   j_guard='J-c1np・J-c1x の C_rel − v5_J− の MRR の paired 差 (分子の bootstrap 2,000 回 + τ)。lib の順は使わない (PROP-122 §8-3 (a))',
                   jnp_c1='記述 (v5 は J を学習内)', identity='H1'),
        lines=dict(
            row1=f'主 Δ ≥ {LINE} かつ下端 > 0、MM2-A の G_C1 の点 ≥ {GUARD_C1}、J-c1np の C_rel − v5_J− の点 ≥ {GUARD_J}、J-c1x も同じ '
                 f'(未測なら行 1 に「provisional」)、MB32 の 1 分子抜きの全部と INA 抜きで主 Δ ≥ {LINE}',
            row3=f'主 Δ の上端 < 0、または MM2-A の G_C1 の上端 < 0 かつ点 < {GUARD_C1}、または J-c1np と J-c1x の両方で C_rel − v5_J− の上端 < 0 かつ点 < {GUARD_J} '
                 '(J-c1x が未測なら J-c1np だけで)',
            row2='行 1・3 のどちらでもない',
            j_disagree='2 つの J の片方だけが止めの条件に当たったら行 2 (LB なし)。J-c1np だけ止め = v5_J− の e2・GL/ICE の漏れ (v5 側が有利) と区別できない / '
                       'J-c1x だけ止め = 装置 (非 timsTOF) の違いと区別できない、と §7 に書く',
            j_missing=('J-c1x 未測 → 行 1 は provisional・行 3 の J は J-c1np だけで。v5_J− が使えない (H12・H13 の外れ) → J の守りは 2 つとも未測: '
                       '行 1 に入らない (最大で行 2)、行 3 の J の条件は評価しない (欠測の語彙で s1.json に書く)。論点 5 の予備 (移植の層の検証) は未実装 = 要確認'),
            line_origin='+0.004 = public の 1 分子の半分、MM2-A −0.006 は PROP-117〜122 と同じ、J −0.010 は v5 と直接比べる (n 250 で SE が大きい分緩める)',
            verdict=VERDICT, implementation='p123_fit.rows_vec (MC と run で同じ式)'),
        lb=dict(rule='案 B (ユーザー承認 11-02): 手元の行が 3 (止める) でない限り段 1 の NB・smoke・LB へ (行 1 と行 2 の全部)。論点 8 の「行 2 で主 Δ の点 ≥ +0.004 かつ守り 3 つの点」は外す。行 3 では出さない',
                line=f'標準 Δ1 ≥ +{LB_LINE} (最終の候補に入れるか、Δ1 ≥ +{LB_LINE} かつ D ≥ 0)。LB 1 本で採否を決めない',
                partner='PROP-121 の NB (casmi26-p121-src 版 2、同じ A・同じ image)、public LB 0.393 (11-02 着、v5 0.399)',
                j_disagree_under_B=('2 つの J の片方だけの止め (行 2) も案 B では LB へ進む: §3.4 R4 の「LB なし」は論点 8 の「守りの点を通るなら LB」の条件に依っていて、'
                                    '案 B (ユーザー承認 11-02) でその条件が外れたため。run の rows.c_rel.lb.go = 行 != 3 (要確認として司令に報告)'),
                band_center_origin=0.393,
                band_center_note='帯の中心は 0.393 起点で登録し直す (lb-band-center-must-match-lb-pair)。幅と中心の Δ は submission-p123-rule で LB の前に',
                band='中心 ± √(SE² + τ²)、SE は手元の層で最終の 25 本が変わる分子の割合と分子ごとの差の SD から n 124、τ = NB の GLACIER の batch の揺れ。'
                     '中心は test 型の層の重み (C1 は J-c1np・J-c1x の C_rel − v5_J− の平均、C2a・C2b は 9 lane) × 伝わりの比 0.1〜0.6 [仮]、`submission-p123-rule` に LB の前に'),
        G0c=dict(source=os.path.relpath(PCTL, ROOT), j_c1x=G0c['j_c1x'],
                 v5j=dict(status=G0c['v5j']['status'], usable=G0c['v5j']['usable'], H12=G0c['v5j']['H12']['pass_'], H13=G0c['v5j']['H13']['pass_']),
                 pctl={l: {kk: r.get(kk) for kk in ('n', 'd', 'lo', 'hi', 's')} for l, r in pc['lanes'].items()}),
        G0e_reading=dict(auc=dict(b2_abs=g0['G0e']['b2_abs']['auc'], c_rel=g0['G0e']['c_rel']['auc']), remains=g0['G0e']['c_rel_ge075'],
                         statement='C_rel の AUC ≥ 0.75 = 目印は残る。行 1 でも「相対化は目印を消していない」と行の読みに書き、J の守りの通過を相対化の効きと書かない'),
        slopes=sl,
        predictions=P,
        row_probabilities=RT,
        health=dict(H1='identity: s1_per_mol_final の base = rr(r_post_base) 全分子・集合の正解の在否が truth_in_set と全分子一致・β′_unw の保存物 (p122/pred/ranks.pkl) を同じ器で読んで p122-s1 の D3・G_C1 を再現 (差 < 1e-9)',
                    H9='h と 9 lane の特徴の表の hash が p122-s1 の H9 と一致・mtime が p120-s1 の学習より前。j_c1np (p122/featc)・j_c1x・h_c1″ の hash を記録',
                    H11=('相対化の不変: 判定の 9 lane で分子ごとに比の列の素 (lib・lib_gap・nq03・nq07・nref) を ×c (c ∈ {0.5, 2} を分子ごとに)・差の列の素 (pc_z) を +c '
                         '(c ∈ {−2, +2}) しても C_rel (seed 7) の正解の順位が全分子で不変。比の床 (lib の最大 0.05) を跨ぐ分子は除いて数を記録 (床は規則の一部)'),
                    H2_H3_H5_H6='PROP-120 と同じ (欠けの作り・全欠けの列なし・GL/ICE の欠け ≤ 1%・由来の旗が列に無い)',
                    stop='H1・H9・H11 が通らないまま回した値は invalid (§3.6)'),
        describe=('C_rel − β″_abs・β″_abs − β′_unw・C_rel3 − v5・27 マス・MB32 抜きの D3・J の正解の e1_raw の帯別の C_rel − v5_J−・MM2-A の lib の帯別の ΔRR・jnp_c1・'
                  '9 lane を a_out の A の列のままにした C_rel − v5 (B2 の感度)'),
        a_source=dict(
            rule=A_SRC_RULE, env='P123_A_SRC (run は rules.json の値と一致を assert)',
            lanes_9=('判定の 9 lane のうち jnp_c1 以外の 8 本は、特徴の表 (p120/feat、A の列は p118/a_out 由来) の A の列 (A_FEATS 14 本・A_a・A_a_rank) を '
                     'A′ (p121/a0/A/<lane>.parquet、scripts/p121_a.py = NB の定義、経路なし) の値に (molecule_id, key) で差し替え、A_a_gap は集合の行で作り直す。'
                     '集合 (行) は変えない (A′ の集合の追加 33 行は正解でなく GL/ICE・e1 が無いので足さず記録)。jnp_c1 は既に A′'),
            j_lanes=('J-c1np (p118/a_out/j_c1)・J-c1x (p123/a_out/j_c1x) は a_out のまま (A′ は作らない、司令 11-03 (2))。経路を通った正解の分子を抜いた '
                     '副の読みで保守側に固定 (j_guard_sub)'),
            train='h (p120/a_out)・h_c1″ (p123/a_out) は a_out のまま (腕の間で同じ、司令 11-03 (3))',
            evidence='experiments/evidence/p123-s0/b2_aout.json (9 lane と A′ の差は mm2a_2 の 3 分子の C の列だけ、他の 7 lane は from_pc だけ、正解の所属の変化 0)',
            b2_origin='PROP-121 §8-7 (考察レビュー B2): p118 の a_out は正解の骨格に一致する PC の entry を KEY_CAP の後に通す経路 (p117_feat の probe、skm) を含む'),
        j_guard_sub=dict(
            what='J の守りの副の読み (事前登録、司令 11-03 (2))',
            rule=('J-c1np・J-c1x それぞれで、B2 の経路を通った正解の分子を抜いた C_rel − v5_J− (同じ jpair) を主と並べる。J ごとに 止め = 主の止め or 副の止め '
                  '(発火の側で読む)、行 1 の通過 (点 ≥ −0.010) = 主と副の両方で満たすとき。陽性対照 (pctl) は主のまま (副も記録)'),
            why='経路を通った正解の行は C_rel・β′ の側だけを楽観にする (v5_J− は a_out を使わない) → J の守りが誤って通る向きの偏り。副で保守側に固定し、リークが守りを通す向きに働けないようにする',
            path_mols=PATHM_FROZEN, n=dict((k, len(v)) for k, v in PATHM_FROZEN.items()),
            source='experiments/evidence/p123-s0/b2_aout.json lanes.j_c1.path_mols (J-c1np 16)・lanes.j_c1x.path_mols (J-c1x 13)、J を開く前に固定'),
        j_lanes=dict(
            j_c1np=dict(n=250, ref='v5_J− 0.8319 (v5 0.8675、v5_J− − v5 −0.036)'),
            j_c1x=dict(n=501, ref='v5_J− 0.7408 (v5 0.7878、v5_J− − v5 −0.047、v5j_score.json の 502 問いの値)',
                       excluded='J_114331 (Q の z 全ゼロ・e1_J− の BASE が空) は既定の規則で特徴の表 (501) に居ないので run の分子の一覧から外れる (v5j_extra_mol 1)'),
            v5j_leaks='v5_J− は J-c1np で楽観側 (e2 の GBM・GL/ICE・FPNet qfull なら z と PC は学習内) = 守りは厳しい側 (v5j_score.json の leaks)'),
        train_note=('学習の 24 問い (h の C2 の模擬) は正解がこの経路 (B2) でだけ表に入る (lib > 0 は 0) = 学習と本番 (A′) で A の作りが違う。'
                    '段 2 か次の PROP で A′ に揃える候補 (司令 11-03 (3))'),
        decisions=dict(P4='P4 (と P5・P6) の値で行・LB・段 2 の判断を変えない。行は rows_vec が J の実測だけで決める (司令 11-02)',
                       pc2='P(C2) の検査 (β″_abs 0.644 → C_rel 0.675) は P4 の記述に添える。P4 の中心を下げる材料だが判断は変えない (司令 11-03)'),
    )
    os.makedirs(EVR, exist_ok=True)
    json.dump(R, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('rules.json を書いた', json.dumps(dict(P1=P['P1']['mc'], P4=P['P4']['mc'], p4_line=P['P4']['p_ge_line'],
                                                center=RT['table']['新しい予測の中心']), ensure_ascii=False))


# ---------------------------------------------------------------- rule (木の数、H だけ)
def load_rules():
    p = os.path.join(EVR, 'rules.json')
    if not os.path.exists(p):
        assert os.environ.get('P123_SMOKE') == '1', f'{p} が無い (凍結の前に rule を回さない。smoke は P123_SMOKE=1 と P123_EVR を scratchpad に)'
        return None
    R = json.load(open(p))
    for a, c in ARMS.items():
        assert R['arms'][a]['feats'] == c['feats'], ('rules.json と code の特徴が違う', a)
    return R


def stage_rule():
    load_rules()
    p = os.path.join(EVR, 'trees.json')
    assert not os.path.exists(p), 'trees.json は書き済み (上書きしない)'
    X, base, cnt = h_table()
    g0 = json.load(open(os.path.join(EV0, 'gate0.json')))
    assert cnt == g0['train_queries'], ('学習の問いが gate0 と違う', cnt)
    T = X[base].reset_index(drop=True)
    lay = X[base].drop_duplicates('qid').set_index('qid').layer
    arms = {}
    for a, c in ARMS.items():
        nb, oof = [], pd.Series(np.nan, index=X.index)
        for k in range(5):
            tr, va = T[T.f != k], T[T.f == k]
            assert not (set(tr.cid) & set(va.cid))
            bst = train(tr, c['feats'], SEEDS8[0], None, V=va)
            nb.append(int(bst.best_iteration))
            ev = X.index[base & (X.f == k)]
            oof[ev] = bst.predict(X.loc[ev, c['feats']], num_iteration=bst.best_iteration)
        n = int(np.median(nb))
        q = qrr(X, oof, base)
        arms[a] = dict(n_trees=n, n_trees_by_fold=nb, spread=float(max(nb) / max(min(nb), 1)), queries=cnt,
                       h_oof={ly: dict(n=int((lay == ly).sum()), mrr=float(q[lay.index[lay == ly]].mean())) for ly in ('C1', 'C2a', 'C2b')})
        g = g0['G0d']['n_trees'].get(a)
        arms[a]['gate0_median_seed7'] = g['median_seed7'] if g else None
        arms[a]['matches_gate0'] = (n == g['median_seed7']) if g else None
        log(a, 'n_trees', n, nb, arms[a]['h_oof'], 'gate0', arms[a]['gate0_median_seed7'])
    out = dict(prop='PROP-123', stage='p123-rule (木の数、rules.json の規則どおり H だけから)', frozen_before='C_rel の panel の点を見る前', arms=arms,
               smoke=os.environ.get('P123_SMOKE') == '1')
    os.makedirs(EVR, exist_ok=True)
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('trees.json を書いた', p)


# ---------------------------------------------------------------- run
def sha_table(p):
    import hashlib
    T = pd.read_parquet(p)
    return hashlib.sha256(pd.util.hash_pandas_object(T, index=False).values.tobytes() + ','.join(T.columns).encode()).hexdigest()[:16]


def h11_check(bst, FL, seed=20261105):
    """相対化の不変 (H11): 分子ごとに比の列の素を ×c・差の列の素を +c して rel() を取り直しても、点と正解の順位が変わらない。
    FL: {lane: rel の前の表}。比の床を跨ぐ分子は除いて数を記録"""
    rng = np.random.default_rng(seed)
    out = {}
    for l, F0 in FL.items():
        F0 = F0.reset_index(drop=True)
        mid = F0.molecule_id.astype(str)
        mids = mid.unique()
        cm = dict(zip(mids, rng.choice([0.5, 2.0], len(mids)))); dm = dict(zip(mids, rng.choice([-2.0, 2.0], len(mids))))
        c = mid.map(cm).values; d = mid.map(dm).values
        F1 = F0.copy()
        for col in RATIO_SRC:
            F1[col] = F0[col] * c
        for col in DIFF_SRC:
            F1[col] = F0[col] + d
        A, B = rel(F0, 'molecule_id'), rel(F1, 'molecule_id')
        lm0 = A.groupby('molecule_id').lib.transform('max'); lm1 = B.groupby('molecule_id').lib.transform('max')
        cross = set(A.molecule_id[(lm0 >= RATIO_FLOOR) != (lm1 >= RATIO_FLOOR)].astype(str))
        keep = ~A.molecule_id.astype(str).isin(cross)
        da = A.loc[keep, F_REL].values.astype(float) - B.loc[keep, F_REL].values.astype(float)
        fd = float(np.nanmax(np.abs(da))) if keep.any() and np.isfinite(da).any() else 0.0
        na_eq = bool((A.loc[keep, F_REL].isna().values == B.loc[keep, F_REL].isna().values).all())
        s0, s1 = bst.predict(A[F_REL]), bst.predict(B[F_REL])
        kv = keep.values
        r0, r1 = FT.ranks(A[keep], s0[kv]), FT.ranks(B[keep], s1[kv])
        mm = sum(int(r0.get(m, 0) != r1.get(m, 0)) for m in set(r0.index) | set(r1.index))
        out[l] = dict(n_mol=int(len(mids)), floor_cross_excluded=len(cross), feat_max_abs_diff=fd, na_pattern_equal=na_eq,
                      pred_max_abs_diff=float(np.abs(s0[kv] - s1[kv]).max()) if kv.any() else 0.0, rank_mismatch=int(mm))
    return dict(lanes=out, pass_=bool(all(v['rank_mismatch'] == 0 and v['na_pattern_equal'] for v in out.values())))


def aprime_swap(F, lane):
    """9 lane の特徴の表の A の列 (A_FEATS・A_a・A_a_rank) を A′ (p121/a0/A) の値に (molecule_id, key) で差し替え、A_a_gap を集合の行で作り直す。
    行 (集合) は変えない。戻り値 (表, 差の数え)"""
    A = pd.read_parquet(os.path.join(APRIME, f'{lane}.parquet'), columns=['molecule_id', 'key'] + A_SWAP)
    A['molecule_id'] = A.molecule_id.astype(str)
    assert not A.duplicated(['molecule_id', 'key']).any(), (lane, 'A′ の (molecule_id, key) が重複')
    M = F[['molecule_id', 'key']].merge(A, on=['molecule_id', 'key'], how='left', validate='many_to_one')
    assert len(M) == len(F)
    miss = int(M['A_a'].isna().sum())
    assert miss == 0, (lane, 'A′ に居ない集合の行', miss)
    G = F.copy()
    diff = {}
    for c in A_SWAP:
        x, y = F[c].astype(float).values, M[c].astype(float).values
        d = ~((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-6))
        if d.any():
            diff[c] = dict(rows=int(d.sum()), truth_rows=int((d & F.y.values.astype(bool)).sum()), mols=int(F.molecule_id[d].nunique()))
        G[c] = M[c].values
    G['A_a_gap'] = G.A_a - G.groupby('molecule_id').A_a.transform('max')
    x, y = F.A_a_gap.astype(float).values, G.A_a_gap.astype(float).values
    d = ~((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-6))
    if d.any():
        diff['A_a_gap'] = dict(rows=int(d.sum()), truth_rows=int((d & F.y.values.astype(bool)).sum()), mols=int(F.molecule_id[d].nunique()))
    return G, diff


def stage_run():
    import p119_score as PS
    R = load_rules()
    assert R is not None
    TR_ = json.load(open(os.path.join(EVR, 'trees.json')))
    assert not TR_.get('smoke'), 'trees.json が smoke のもの'
    assert not os.path.exists(os.path.join(EVS, 's1.json')), 's1.json は書き済み (上書きしない)'
    X, base, cnt = h_table()
    assert cnt == R['train']['queries']['counts'], ('学習の問いが rules.json と違う', cnt)
    T = X[base].reset_index(drop=True)
    L9 = lanes9()
    assert A_SRC == R['a_source']['rule'] == A_SRC_RULE, ('A の列の出所が rules.json と違う', A_SRC, R['a_source']['rule'])
    RAW = {l: pd.read_parquet(os.path.join(FEAT120, f'{l}.parquet')) for l in L9}
    RAW_AOUT, A_DIFF = {}, {}
    for l in L9:
        RAW[l]['molecule_id'] = RAW[l].molecule_id.astype(str)
        if l == 'jnp_c1':
            continue
        RAW_AOUT[l] = RAW[l]
        RAW[l], A_DIFF[l] = aprime_swap(RAW[l], l)
    log('A′ の差し替え', json.dumps(A_DIFF, ensure_ascii=False))
    RAW['j_c1np'] = pd.read_parquet(JC1NP)
    use_x = bool(R['G0c']['j_c1x']['use'])
    have_x = os.path.exists(JC1X)
    if have_x:
        RAW['j_c1x'] = pd.read_parquet(JC1X)
    for l, F in RAW.items():
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), (l, '正解の行が 0')
    FL = {l: rel(F, 'molecule_id') for l, F in RAW.items()}
    FL_AOUT = {l: rel(F, 'molecule_id') for l, F in RAW_AOUT.items()}
    for l, F in FL.items():
        for c in F_REL + F_ABS:
            assert c in F.columns, (l, c)
    # H9
    s122 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-s1/s1.json')))
    t_start = os.path.getmtime(os.path.join(PR, 'p120/pred/ranks.pkl'))
    H9 = dict(sha={l: sha_table(os.path.join(FEAT120, f'{l}.parquet')) for l in L9 + ['h']},
              mtime_before_p120s1={l: bool(os.path.getmtime(os.path.join(FEAT120, f'{l}.parquet')) < t_start) for l in L9 + ['h']},
              sha_j_c1np=sha_table(JC1NP), sha_j_c1x=sha_table(JC1X) if have_x else None, sha_h_c1pp=sha_table(os.path.join(FEATC, 'h_c1.parquet')))
    H9['equal_p122'] = {l: H9['sha'][l] == s122['H9']['sha'].get(l) for l in H9['sha']}
    H9['sha_aprime'] = {l: sha_table(os.path.join(APRIME, f'{l}.parquet')) for l in RAW_AOUT}
    H9['a_source'] = dict(rule=A_SRC, diff_vs_aout=A_DIFF)
    H9['pass_'] = bool(all(H9['equal_p122'].values()) and all(H9['mtime_before_p120s1'].values()))
    assert H9['pass_'], ('H9', H9)
    os.makedirs(PRED, exist_ok=True)
    rk, bst7 = {}, None
    for a, c in ARMS.items():
        n = TR_['arms'][a]['n_trees']
        for sd in SEEDS8:
            bst = train(T, c['feats'], sd, n)
            assert bst.current_iteration() == n
            if a == 'c_rel' and sd == SEEDS8[0]:
                bst7 = bst
            d = {}
            for l, F in FL.items():
                d.update({(l, m): int(v) for m, v in FT.ranks(F, bst.predict(F[c['feats']])).items()})
            rk[(a, sd)] = d
            d2 = {k_: v_ for k_, v_ in d.items() if k_[0] not in FL_AOUT}       # B2 の感度: 9 lane の A の列を a_out のまま
            for l, F in FL_AOUT.items():
                d2.update({(l, m): int(v) for m, v in FT.ranks(F, bst.predict(F[c['feats']])).items()})
            rk[(a + '@aout', sd)] = d2
        log(a, '8 seed 済み', 'n_trees', n)
    rk122 = pickle.load(open(os.path.join(PR, 'p122/pred/ranks.pkl'), 'rb'))
    for sd in SEEDS8:
        rk[('bp_allow_unw', sd)] = rk122[('bp_allow_unw', sd)]
    pickle.dump(rk, open(os.path.join(PRED, 'ranks.pkl'), 'wb'))
    H11 = h11_check(bst7, {l: RAW[l] for l in L9})
    assert H11['pass_'], ('H11', H11)
    arms = list(ARMS) + ['bp_allow_unw']
    # ---- 9 lane
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    tin = {(l, m) for l in L9 for m in set(FL[l].molecule_id[FL[l].y])}
    H1 = dict(base_eq_rr=bool(np.allclose(S1.base, FT.rr(S1.r_post_base))),
              truth_in_set_mismatch=int(sum(((l, m) in tin) != bool(t) for l, m, t in zip(S1.lane, S1.molecule_id, S1.truth_in_set))))
    key = list(zip(S1.lane, S1.molecule_id))
    for a in arms:
        per = np.array([FT.rr([rk[(a, sd)].get(k, 0) for k in key]) for sd in SEEDS8])
        S1[a] = per.mean(0)
        for i, sd in enumerate(SEEDS8):
            S1[f'{a}_s{sd}'] = per[i]
        S1['r_post_' + a] = np.round(np.array([[rk[(a, sd)].get(k, 0) for k in key] for sd in SEEDS8]).mean(0), 3)
    cu = PS.contrast(S1, 'bp_allow_unw', 'base')
    H1.update(unw_D3=cu['D3']['d'], unw_D3_p122=s122['contrasts']['bp_allow_unw']['D3']['d'],
              unw_C1=cu['C1']['d'], unw_C1_p122=s122['contrasts']['bp_allow_unw']['C1']['d'])
    H1['pass_'] = bool(H1['base_eq_rr'] and H1['truth_in_set_mismatch'] == 0 and abs(H1['unw_D3'] - H1['unw_D3_p122']) < 1e-9
                       and abs(H1['unw_C1'] - H1['unw_C1_p122']) < 1e-9)
    assert H1['pass_'], ('H1', H1)

    def cellpt(col, c, ref='base', X_=None):
        X_ = S1 if X_ is None else X_
        mk = PS.cell_mask(X_, c)
        return float((X_.loc[mk, col] - X_.loc[mk, ref]).mean())

    def d3pt(col, ref='base'):
        return sum(PS.W[c] * cellpt(col, c, ref) for c in PS.W)
    res = dict(prop='PROP-123', stage='p123-s1', H1=H1, H9=H9, H11=H11, contrasts={}, vs={}, layers={}, rows={},
               n_trees={a: TR_['arms'][a]['n_trees'] for a in ARMS}, G0c=R['G0c'])
    mbm = PS.cell_mask(S1, 'C2a')
    taus = {}
    for a in arms:
        c = PS.contrast(S1, a, 'base')
        ps = np.array([d3pt(f'{a}_s{sd}') for sd in SEEDS8]); tau = float(ps.std(ddof=1) / np.sqrt(8))
        pc1 = np.array([cellpt(f'{a}_s{sd}', 'C1') for sd in SEEDS8]); tau1 = float(pc1.std(ddof=1) / np.sqrt(8))
        taus[a] = (tau, tau1)
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2)); s1 = float(np.sqrt(c['C1']['se'] ** 2 + tau1 ** 2))
        X2 = S1[~(mbm & (S1.molecule_id == INA))]
        ina = sum(PS.W[cc] * cellpt(a, cc, X_=X2) for cc in PS.W)
        c['D3'].update(tau=tau, s_total=s, lo_n=c['D3']['d'] - 1.96 * s, hi_n=c['D3']['d'] + 1.96 * s, ina_out=float(ina),
                       moved_mb32=int(((S1.loc[mbm, a] - S1.loc[mbm, 'base']).abs() > 1e-9).sum()),
                       no_mb32=float(PS.W['C1'] * c['C1']['d'] + PS.W['C2b'] * c['C2b']['d']))
        c['C1'].update(tau=tau1, s_total=s1, lo_n=c['C1']['d'] - 1.96 * s1, hi_n=c['C1']['d'] + 1.96 * s1)
        res['contrasts'][a] = c
        res['layers'][a] = {cc: PS.split_mrr(S1, a, cc) for cc in PS.CELLS}
    res['layers']['base'] = {cc: PS.split_mrr(S1, 'base', cc) for cc in PS.CELLS}
    # B2 の感度 (記述): 9 lane の A の列を a_out のままにした腕 − v5
    res['b2_aout_sensitivity'] = {}
    for a in ARMS:
        aa = a + '@aout'
        per = np.array([FT.rr([rk[(aa, sd)].get(k, 0) for k in key]) for sd in SEEDS8])
        S1[aa] = per.mean(0)
        c = PS.contrast(S1, aa, 'base')
        res['b2_aout_sensitivity'][a] = dict(D3=c['D3']['d'], C1=c['C1']['d'], C2a=c['C2a']['d'], C2b=c['C2b']['d'],
                                             aprime_minus_aout_D3=res['contrasts'][a]['D3']['d'] - c['D3']['d'],
                                             moved_mol=int(((S1[aa] - S1[a]).abs() > 1e-9).sum()))
    for a, b in (('c_rel', 'b2_abs'), ('b2_abs', 'bp_allow_unw'), ('c_rel3', 'b2_abs'), ('c_rel', 'c_rel3')):
        c = PS.contrast(S1, a, b)
        t = float(np.sqrt(taus[a][0] ** 2 + taus[b][0] ** 2)); s = float(np.sqrt(c['D3']['s'] ** 2 + t ** 2))
        res['vs'][f'{a}-{b}'] = dict(D3=c['D3']['d'], s=s, lo=c['D3']['d'] - 1.96 * s, hi=c['D3']['d'] + 1.96 * s,
                                    C1=c['C1']['d'], C2a=c['C2a']['d'], C2b=c['C2b']['d'], jnp_c1=c['jnp_c1']['d'])
    # MM2-A の lib の帯ごとの ΔRR
    BINS_ = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
    lm = {}
    for l in L9:
        lm.update({(l, m): v for m, v in RAW[l].groupby('molecule_id').lib.max().items()})
    S1['lmax'] = [lm.get(k, np.nan) for k in key]
    M = S1[PS.cell_mask(S1, 'C1')].copy(); M['bin'] = pd.cut(M.lmax.fillna(0), BINS_, labels=LBL)
    res['mm2a_band'] = {str(b): dict(n=int(len(g)), v5=float(g.base.mean()), **{a: float((g[a] - g.base).mean()) for a in arms})
                        for b, g in M.groupby('bin', observed=True)}
    # ---- J の守り (C_rel − v5_J−)
    V = v5j_load()
    v5j_ok = bool(R['G0c']['v5j']['usable']) and V is not None
    PATHM = R['j_guard_sub']['path_mols']
    J = {}
    for l in ('j_c1np', 'j_c1x'):
        if l not in FL:
            J[l] = dict(status='未測 (特徴の表が無い)'); continue
        F = FL[l]; mids = sorted(F.molecule_id.unique())
        te = truth_e1(RAW[l]).reindex(mids)
        rec = dict(n=len(mids), f_e1raw_lt1=float((te < 1).mean()))
        if not v5j_ok or l not in V:
            rec['status'] = '未測 (v5_J− が使えない: rules.json の G0c.v5j)'
        else:
            miss = [m for m in mids if m not in V[l].index]
            assert not miss, (l, 'v5_J− に居ない分子', len(miss))
            ref = V[l].reindex(mids).values
            for a in arms:
                if not any((l, m) in rk[(a, SEEDS8[0])] for m in mids):
                    rec[a] = dict(status='保存物に無い (β′_unw の J-c1x は pctl.json の lanes.j_c1x を見る)'); continue
                per = np.array([FT.rr([rk[(a, sd)].get((l, m), 0) for m in mids]) for sd in SEEDS8])
                rec[a] = jpair(per, ref)
                keep = np.array([m not in set(PATHM[l]) for m in mids])
                rec[a]['excl_path'] = dict(jpair(per[:, keep], ref[keep]), n_excluded=int((~keep).sum()))
                dd = per.mean(0) - ref
                rec[a]['by_e1raw'] = {b: dict(n=int(mk.sum()), d=float(dd[mk].mean()) if mk.any() else None)
                                      for b, mk in (('lt1', (te < 1).values), ('ge1', (te >= 1).values))}
            rec['status'] = 'あり' if (l == 'j_c1np' or use_x) else '記述のみ (G0c で J-c1x は未測 = 行に使わない)'
        J[l] = rec
    res['j_guard'] = J
    # ---- 行 (主 = c_rel。b2_abs・c_rel3 は同じ式で記述)
    for a in ARMS:
        c = res['contrasts'][a]; D = c['D3']
        jn = (J['j_c1np'][a]['d'], J['j_c1np'][a]['s']) if J['j_c1np'].get('status') == 'あり' else None
        jx = (J['j_c1x'][a]['d'], J['j_c1x'][a]['s']) if J.get('j_c1x', {}).get('status') == 'あり' else None
        jn2 = (J['j_c1np'][a]['excl_path']['d'], J['j_c1np'][a]['excl_path']['s']) if jn is not None else None
        jx2 = (J['j_c1x'][a]['excl_path']['d'], J['j_c1x'][a]['excl_path']['s']) if jx is not None else None
        rv = rows_vec(D['d'], D['s_total'], c['C1']['d'], c['C1']['s_total'], jn=jn, jx=jx, loo=c['mb32_loo']['min'], ina=D['ina_out'],
                      jn_sub=jn2, jx_sub=jx2)
        row = int(rv['row'])
        rec = dict(row=row, verdict=VERDICT[row], r3=dict(main=bool(rv['r3_main']), c1=bool(rv['r3_c1']), j=bool(rv['r3_j'])),
                   j_stops={kk: bool(v) for kk, v in rv['j_stops'].items()}, j_disagree=bool(rv['j_disagree']),
                   j_stops_main={kk: bool(v) for kk, v in rv['j_stops_main'].items()}, j_stops_sub={kk: bool(v) for kk, v in rv['j_stops_sub'].items()},
                   j_pass_main_sub={kk: dict(main=bool(J[kk][a]['d'] >= GUARD_J), sub=bool(J[kk][a]['excl_path']['d'] >= GUARD_J))
                                    for kk, v in (('j_c1np', jn), ('j_c1x', jx)) if v is not None},
                   j_c1np='あり' if jn is not None else '未測', j_c1x='あり' if jx is not None else '未測',
                   provisional=bool(rv['provisional']), role='判定' if a == 'c_rel' else '記述 (同じ式、行は変えない)')
        if a == 'c_rel':
            rec['lb'] = dict(go=row != 3, rule='案 B: 行 3 でなければ NB・smoke・LB', line=f'Δ1 ≥ +{LB_LINE}')
            if row == 1 and R['G0e_reading']['remains']:
                rec['g0e_note'] = R['G0e_reading']['statement']
            if jn is None:
                rec['missing_note'] = 'J-c1np の守りが未測 → 行 1 に入らない、行 3 の J の条件は評価しない (rules.json lines.j_missing)'
            elif jx is None:
                rec['missing_note'] = 'J-c1x が未測 → 行 1 なら provisional、行 3 の J は J-c1np だけで'
            if rv['j_disagree']:
                rec['disagree_note'] = R['lines']['j_disagree']
        res['rows'][a] = rec
    os.makedirs(EVS, exist_ok=True)
    json.dump(res, open(os.path.join(EVS, 's1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'base', 'lmax'] + arms
    S1[keep].to_parquet(os.path.join(PRED, 'per_mol.parquet'), index=False)
    log('s1.json を書いた', json.dumps(dict(row=res['rows']['c_rel'], D3=res['contrasts']['c_rel']['D3']['d']), ensure_ascii=False, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['slopes', 'gate0', 'pc2', 'pctl', 'freeze', 'rule', 'run'])
    a = ap.parse_args()
    dict(slopes=stage_slopes, gate0=stage_gate0, pc2=stage_pc2, pctl=stage_pctl, freeze=stage_freeze, rule=stage_rule, run=stage_run)[a.stage]()
