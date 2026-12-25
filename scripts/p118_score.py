"""PROP-118 の集計 (.venv = rdkit 2026.3.3、lightgbm 4.7)。規則は experiments/evidence/p118-rule/rules.json (凍結、動かさない)。

H′ の頭の作り (目的・行の重み・木の数の決め方) を 4 腕 + 記述の (d2) で分けて測る。特徴の表は PROP-117 の保存物
(data/processed/p117/feat/) を読み、読み込み・在否・bootstrap・D3 は scripts/p117_score.py の関数を import して使う。
段:
  --stage check : H1 (全 H の頭の a・c の seed 7・17 の在否 = PROP-117 の Hp・Hrank)・H3 (binary に group、d を a の best_iter で切る = a)・
                  H4 (b の行の重み)・H5 (n_mol) と時間の見積もり → experiments/evidence/p118-s1/check.json
  --stage run   : T 組 (全 H の頭、12 本) と H 組 (交差当てはめ 5 × 12 本) の学習・判定 (§3.4 の行) → experiments/evidence/p118-s1/score.json、
                  腕の点 (4 seed の平均) を data/processed/p118/preds/<lane>.parquet (git 外) に
  --stage aout  : §3.4 の行で採った腕 (と H′) の A の出力の表 → data/processed/p118/a_out/<lane>.parquet (git 外)
実装の決め (rules.json の impl に同じ文で固定):
  - binary の (a)・(d)・(d2) は seed ごとに 1 本の booster (学習と早期停止の Dataset に group、metric = binary_logloss と ndcg@100、
    早期停止の callback なし)。(a) の木の数 = logloss の曲線に LightGBM の early_stopping と同じ規則 (strict に良くなった最後の点、100 round 改善なしで止まる) を
    当てた点、(d) = ndcg@100 の曲線に同じ規則、(d2) = 同じ seed (同じ割り) の (c) の best_iteration。3 つが決まるまで (上限 2,000) 伸ばす
  - 点の平均: binary は確率の 4 seed 平均、lambdarank は分子の中で標準化 ((x − 平均) / SD) した点の 4 seed 平均。H1 だけ PROP-117 と同じ作り
    (seed 7・17、binary は確率の平均、lambdarank は生の点の平均)
  - (b) の行の重み = (a) の行の重み × 問いの行数 (= 問いの重み)、全体を平均 1 に。早期停止の側の Dataset も同じ重み (ndcg の問いの重み = 行の重みの平均)
"""
import argparse, json, os, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p117_score as S  # noqa: E402

PR = S.PR
OUT = os.path.join(PR, 'p118')
EV = os.path.join(ROOT, 'experiments/evidence/p118-s1')
SEEDS4 = [7, 17, 27, 37]
L = S.RULES['train']['lgbm']
BASE_W = {'C1': 0.25, 'C2a': 0.375, 'C2b': 0.375}
FLOOR = 0.0014
TAU_SENS = 0.0042
ADOPT = 0.002
CLOSE = 0.004
CUTS = [25, 50, 100, 200, 400, 800]
BSEED = dict(J=20261101, E=20261102, H=20261103)
LANES = ['j_alt', 'j_e180', 'j_np', 'j_c1', 'mb32', 'jnp_c1'] + list(S.MM2A) + list(S.E180)
FLAGGED = ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pool']
SEALED = os.path.join(PR, 'p117/_sealed_p118')
T0 = time.time()


def log(*a):
    print(f'[p118 {time.time()-T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- 読み込み (lane の印を残す、H の表は 1 回だけ読む)
_orig_load = S.load_lane
_CACHE = {}


def load_lane_tagged(lane):
    if lane in _CACHE:
        return _CACHE[lane]
    T, M = _orig_load(lane)
    T['lane'] = lane
    T['lib07'] = np.where(T.lib >= 0.7, T.lib, 0.0).astype(np.float32)
    if lane in ('h', 'h_c1'):
        _CACHE[lane] = (T, M)
    return T, M


S.load_lane = load_lane_tagged
FEATS = S.feats_for('Hp', bool(json.load(open(os.path.join(ROOT, 'experiments/evidence/p117-s1/score.json')))['g3_branch']))


def bnd(T):
    mid = T.molecule_id.values
    return np.r_[0, np.where(mid[1:] != mid[:-1])[0] + 1, len(mid)]


def std_within(v, br):
    v = np.asarray(v, float); cnt = np.diff(br).astype(float)
    mu = np.add.reduceat(v, br[:-1]) / cnt
    var = np.maximum(np.add.reduceat(v * v, br[:-1]) / cnt - mu * mu, 0)
    return (v - np.repeat(mu, cnt.astype(int))) / (np.repeat(np.sqrt(var), cnt.astype(int)) + 1e-9)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- 学習
def prm(objective, seed):
    p = dict(objective=objective, num_leaves=L['num_leaves'], learning_rate=L['learning_rate'], min_data_in_leaf=L['min_data_in_leaf'],
             feature_fraction=L['feature_fraction'], bagging_fraction=L['bagging_fraction'], bagging_freq=L['bagging_freq'],
             deterministic=True, force_row_wise=True, seed=seed, num_threads=L['num_threads'], verbose=-1,
             monotone_constraints=S.mono(FEATS))
    if objective == 'lambdarank':
        p.update(lambdarank_truncation_level=100, metric='ndcg', eval_at=[100])
    else:
        p.update(metric=['binary_logloss', 'ndcg'], eval_at=[100])
    return p


def dsets(X, wcol, group=True):
    import lightgbm as lgb
    tr = X[~X.valid]; va = X[X.valid]
    gtr = tr.groupby('qid', sort=False).size().values if group else None
    gva = va.groupby('qid', sort=False).size().values if group else None
    dtr = lgb.Dataset(tr[FEATS], tr.y.astype(int), weight=tr[wcol], group=gtr)
    dva = lgb.Dataset(va[FEATS], va.y.astype(int), weight=va[wcol], group=gva, reference=dtr)
    return dtr, dva


def fit_rank(X, seed, wcol):
    import lightgbm as lgb
    dtr, dva = dsets(X, wcol)
    bst = lgb.train(prm('lambdarank', seed), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                    callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])
    return bst, int(bst.best_iteration)


class ESim:
    """LightGBM の early_stopping と同じ規則 (strict に良くなった点を best、best から 100 round で止まる) を曲線に当てる"""

    def __init__(self, higher):
        self.higher = higher; self.best = None; self.bi = -1; self.stop = None

    def step(self, i, v):
        if self.stop is not None:
            return
        if self.best is None or (v > self.best if self.higher else v < self.best):
            self.best = v; self.bi = i
        if i - self.bi >= L['early_stopping_rounds']:
            self.stop = i

    def n_trees(self):
        return self.bi + 1


def fit_binary(X, seed, need):
    """1 本の booster。(a) = logloss の規則・(d) = ndcg@100 の規則・(d2) = need 本、の 3 つが決まるまで伸ばす"""
    import lightgbm as lgb
    dtr, dva = dsets(X, 'w')
    ea, ed = ESim(False), ESim(True)
    curve = {'binary_logloss': [], 'ndcg@100': []}

    def cb(env):
        i = env.iteration
        for r in env.evaluation_result_list:
            curve[r[1]].append(float(r[2]))
        ea.step(i, curve['binary_logloss'][-1]); ed.step(i, curve['ndcg@100'][-1])
        if ea.stop is not None and ed.stop is not None and i + 1 >= need:
            raise lgb.callback.EarlyStopException(i, env.evaluation_result_list)
    bst = lgb.train(prm('binary', seed), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva], callbacks=[cb])
    n_tot = bst.current_iteration()
    na, nd = ea.n_trees(), ed.n_trees()
    return bst, dict(n_a=na, n_d=nd, n_d2=int(need), n_total=int(n_tot), stopped_a=ea.stop is not None, stopped_d=ed.stop is not None,
                     ndcg_first10=curve['ndcg@100'][:10])


def pred_binary(bst, Xe, cuts):
    """cut → 確率。cut ごとの生の点を区間ごとに足す (最小の cut は直に)"""
    out = {}; acc = None; prev = 0
    for c in sorted(set(int(x) for x in cuts if x <= bst.current_iteration())):
        part = bst.predict(Xe, raw_score=True, start_iteration=prev, num_iteration=c - prev)
        acc = part if acc is None else acc + part
        out[c] = sigmoid(acc); prev = c
    return out


# ---------------------------------------------------------------- 学習の問い (T 組 = 全 H、H 組 = 割り k を除く)
def train_table(Q, wb=True):
    ntr = Q[Q.use & ~Q.valid].layer.value_counts().to_dict()
    lw, low = S.layer_weights(ntr, BASE_W)
    X, h3 = S.build_train(Q, lw)
    if wb:
        nrow = X.groupby('qid').qid.transform('size').values
        w = X.w.values * nrow
        X['wb'] = w / w.mean()
    return X, dict(layer_w=lw, R7_low=low, n_train_q=ntr, H3=h3, rows=dict(train=int((~X.valid).sum()), valid=int(X.valid.sum()), pos=int(X.y.sum())))


def folds(Q):
    f = Q.cid.map(lambda c: zlib.crc32(c.encode()) % 5).values
    es = Q.cid.map(lambda c: zlib.crc32((c + '#es').encode()) % 5 == 0).values
    return f, es


def fold_Q(Q, k):
    f, es = folds(Q)
    Qk = Q[f != k].copy(); Qk['valid'] = es[f != k]
    ev = Q[f == k]
    # H2
    assert not (set(Qk.cid) & set(ev.cid)), ('H2', k, '評価の割りの塊が学習・早期停止に居る')
    assert Q.assign(f=f).groupby('molecule_id').f.nunique().max() == 1, 'H2: 同じ構造の class 1・2 が別の割り'
    return Qk, ev


def h4_check(X):
    """(b) の行の重みが問いの中で一定、問いの重みの和の比が層の重み (側ごと)"""
    g = X.groupby('qid')
    const = float(g.wb.std(ddof=0).max())
    qw = g.agg(wb=('wb', 'first'), layer=('layer', 'first'), valid=('valid', 'first'))
    tab = {}
    for side in (False, True):
        s = qw[qw.valid == side]
        tot = s.wb.sum()
        tab['valid' if side else 'train'] = {ly: dict(n_q=int((s.layer == ly).sum()), share=float(s.wb[s.layer == ly].sum() / tot),
                                                      per_q_cv=float(s.wb[s.layer == ly].std() / s.wb[s.layer == ly].mean()))
                                             for ly in ('C1', 'C2a', 'C2b')}
    # (a) の重み: 行の重みの和 (問いの中) が問いの重みと比例
    sa = g.w.sum(); ratio = (sa / qw.wb)
    return dict(wb_within_q_max_sd=const, layer_share=tab, a_sum_over_b_cv=float(ratio.std() / ratio.mean()))


# ---------------------------------------------------------------- 判定の組
def load_judge():
    D = S.load_judge(LANES)
    S.jalt_layers(D['j_alt'])
    for k, d in D.items():
        d['br'] = bnd(d['T'])
    return D


def panels_T(D):
    pj = D['j_np']['P'].copy(); pj['pan'] = 'j_np'
    pc = D['j_c1']['P']
    jn = set(pj.molecule_id)
    pc = pc[pc.molecule_id.isin(jn)].copy(); pc['pan'] = 'j_c1np'
    clm = dict(zip(pj.molecule_id, pj.cl)); pc['cl'] = pc.molecule_id.map(clm)
    PJ = pd.concat([pj, pc], ignore_index=True)
    PE = D['e180']['P'].copy(); PE['pan'] = 'e180'
    return PJ, PE


def panels_H(Q):
    out = []
    for l in ('h', 'h_c1'):
        T, M = load_lane_tagged(l)
        q = Q[(Q.lane == l) & (Q.layer != 'none')].set_index('molecule_id')
        P = M[M.molecule_id.isin(q.index)][['molecule_id', 'lay']].copy()
        mi = M.set_index('molecule_id')
        P['n'] = P.molecule_id.map(lambda m: len(mi.pc_keys[m] or []) + 29).astype(int)
        P['cl'] = P.molecule_id.map(q.cid); P['layer'] = P.molecule_id.map(q.layer); P['pan'] = l
        P['r_R0'] = pd.to_numeric(P.molecule_id.map(mi.r_R0), errors='coerce')
        out.append(P)
    return pd.concat(out, ignore_index=True)


def inset_rows(T, br, P, score, depth='n'):
    """P の各行 (molecule_id, lane) の在否。T は分子ごとに連続、br は境界"""
    mids = T.molecule_id.values
    pos = {mids[a]: (a, b) for a, b in zip(br[:-1], br[1:])}
    sv = np.asarray(score); yv = T.y.values; pv = T.f_pool.values
    out = np.zeros(len(P), bool)
    for i, (m, n) in enumerate(zip(P.molecule_id.values, P[depth].values)):
        if m not in pos:
            continue
        a, b = pos[m]
        out[i] = S.in_set(sv[a:b], yv[a:b], pv[a:b], int(n), 'top')
    return out


def flagged_topn(T, br, P, score):
    mids = T.molecule_id.values
    pos = {mids[a]: (a, b) for a, b in zip(br[:-1], br[1:])}
    fl = np.zeros(len(T), bool)
    for c in FLAGGED:
        fl |= T[c].values
    sv = np.asarray(score); out = []
    for m, n in zip(P.molecule_id.values, P.n.values):
        if m not in pos:
            continue
        a, b = pos[m]
        o = np.argsort(-sv[a:b], kind='stable')[:int(n)]
        out.append(fl[a:b][o].sum())
    return float(np.mean(out)) if out else None


def cp_upper(x, n):
    from scipy.stats import beta
    if n == 0:
        return None
    return 1.0 if x >= n else float(beta.ppf(0.975, x + 1, n - x))


# ---------------------------------------------------------------- 段 check
def stage_check():
    os.makedirs(EV, exist_ok=True)
    res = dict(rules='experiments/evidence/p118-rule/rules.json')
    Q, rep = S.h_queries()
    X, info = train_table(Q)
    res['train_T'] = info; res['H4'] = h4_check(X)
    log('学習の表 (T)', info['rows'], 'H4', res['H4'])
    D = load_judge()
    # H5: n_mol
    PJ, PE = panels_T(D); PH = panels_H(Q)
    nm = {}
    for nmk, P in (('j_np', PJ[PJ.pan == 'j_np']), ('j_c1np', PJ[PJ.pan == 'j_c1np']), ('e180_C2b', PE),
                   ('h_c1', PH[PH.pan == 'h_c1']), ('h_C2a', PH[PH.layer == 'C2a']), ('h_C2b', PH[PH.layer == 'C2b'])):
        nm[nmk] = dict(n=int(len(P)), mh_neg=int(P.lay.isin(['MH', 'neg']).sum()))
    res['H5_n_mol'] = nm
    # 候補 0 件の分子
    miss = {}
    for k, d in D.items():
        ids = set(d['T'].molecule_id); miss[k] = int((~d['P'].molecule_id.isin(ids)).sum())
    for l in ('h', 'h_c1'):
        T, _ = load_lane_tagged(l); ids = set(T.molecule_id); P = PH[PH.pan == l]; miss[l] = int((~P.molecule_id.isin(ids)).sum())
    res['H5_no_rows'] = miss
    log('H5', nm, miss)
    # H1・H3: seed 7・17 の a・c
    t0 = time.time(); fits = {}; pa = {k: [] for k in D}; pc = {k: [] for k in D}; pplain = {k: [] for k in D}
    h3 = {}
    for sd in (7, 17):
        bc, nc = fit_rank(X, sd, 'w'); tc = time.time() - t0
        bb, ib = fit_binary(X, sd, nc); tb = time.time() - t0 - tc
        bp = S.fit(X, FEATS, sd, 'binary')           # PROP-117 と同じ作り (group なし、logloss の early_stopping)
        fits[sd] = dict(c_best=nc, binary=ib, plain_best=int(bp.best_iteration), sec_rank=tc, sec_binary=tb)
        log('fit', sd, fits[sd])
        md = 0.0
        for k, d in D.items():
            Xe = d['T'][FEATS]
            pa_ = pred_binary(bb, Xe, [ib['n_a']])[ib['n_a']]
            pp_ = bp.predict(Xe, num_iteration=bp.best_iteration)
            md = max(md, float(np.max(np.abs(pa_ - pp_))))
            pa[k].append(pa_); pplain[k].append(pp_)
            pc[k].append(bc.predict(Xe, num_iteration=nc))
        h3[sd] = dict(best_a=ib['n_a'], best_plain=int(bp.best_iteration), max_abs_diff=md, ndcg_first10_nonzero=bool(all(v > 0 for v in ib['ndcg_first10'])))
        t0 = time.time()
    res['fits'] = fits
    # H3 の在否の一致
    agree = {}
    for k, d in D.items():
        A = S.arm_eval(d['T'], d['B'], d['P'].molecule_id.values, d['P'].n.values, np.mean(pa[k], 0))
        Bp = S.arm_eval(d['T'], d['B'], d['P'].molecule_id.values, d['P'].n.values, np.mean(pplain[k], 0))
        agree[k] = dict(n=int(len(A)), same=int((A == Bp).sum()))
    res['H3'] = dict(per_seed=h3, inset_cut_vs_plain=agree,
                     pass_=bool(all(v['best_a'] == v['best_plain'] and v['ndcg_first10_nonzero'] for v in h3.values()) and all(v['n'] == v['same'] for v in agree.values())))
    # H1: 封じた PROP-117 の在否と照合 (rules の commit の後に開く)
    h1 = {}
    os.chmod(SEALED, 0o755)
    for k, d in D.items():
        fn = os.path.join(SEALED, f's1_per_mol_{k}.parquet')
        if not os.path.exists(fn):
            h1[k] = 'file 無し'; continue
        old = pd.read_parquet(fn, columns=['molecule_id', 'Hp', 'Hrank']); old['molecule_id'] = old.molecule_id.astype(str)
        P = d['P']
        A = S.arm_eval(d['T'], d['B'], P.molecule_id.values, P.n.values, np.mean(pa[k], 0))
        C = S.arm_eval(d['T'], d['B'], P.molecule_id.values, P.n.values, np.mean(pc[k], 0))
        m = pd.DataFrame(dict(molecule_id=P.molecule_id.values, a=A, c=C)).merge(old, on='molecule_id', how='outer', indicator=True)
        h1[k] = dict(n_new=int(len(P)), n_old=int(len(old)), both=int((m._merge == 'both').sum()),
                     a_same=int((m.a == m.Hp).sum()), c_same=int((m.c == m.Hrank).sum()))
    res['H1'] = h1
    res['H1_pass'] = bool(all(isinstance(v, dict) and v['n_new'] == v['n_old'] == v['both'] == v['a_same'] == v['c_same'] for v in h1.values()))
    S.jdump(res, os.path.join(EV, 'check.json'))
    log('H1', res['H1_pass'], h1); log('H3', res['H3']['pass_'], h3)


# ---------------------------------------------------------------- 段 run
def stage_run(only_T=False):
    os.makedirs(EV, exist_ok=True); os.makedirs(os.path.join(OUT, 'preds'), exist_ok=True)
    res = dict(rules='experiments/evidence/p118-rule/rules.json', seeds=SEEDS4)
    Q, rep = S.h_queries()
    D = load_judge()
    PJ, PE = panels_T(D); PH = panels_H(Q)
    # 在否 (腕 × seed) を P の行に揃えて持つ
    IN = {'J': {}, 'E': {}, 'H': {}, 'post': {k: {} for k in D}}
    AVG_T = {k: {} for k in D}          # 平均の点 (preds 保存と aout)
    trees = {'T': {}, 'H': {}}

    def T_inset(k, P, sc):
        return inset_rows(D[k]['T'], D[k]['br'], P, sc)

    # ---------------- T 組: 全 H の頭
    X, info = train_table(Q)
    res['train_T'] = info; res['H4'] = h4_check(X)
    log('T 組の学習の表', info['rows'])
    seed_sc = {k: {} for k in D}   # arm → [seed ごとの点]
    for sd in SEEDS4:
        bc, nc = fit_rank(X, sd, 'w')
        bb, ib = fit_binary(X, sd, nc)
        bbk, nb = fit_rank(X, sd, 'wb')
        trees['T'][sd] = dict(c=nc, b=nb, **ib)
        log('T fit', sd, trees['T'][sd])
        for k, d in D.items():
            Xe = d['T'][FEATS]
            cuts = pred_binary(bb, Xe, [ib['n_a'], ib['n_d'], ib['n_d2']] + CUTS)
            sc = dict(a=pred_binary(bb, Xe, [ib['n_a']])[ib['n_a']], d=cuts[ib['n_d']], d2=cuts[ib['n_d2']],
                      c_raw=bc.predict(Xe, num_iteration=nc))
            sc['b_raw'] = bbk.predict(Xe, num_iteration=nb)
            for c_ in CUTS:
                if c_ in cuts:
                    sc[f'cut{c_}'] = cuts[c_]
            for a, v in sc.items():
                seed_sc[k].setdefault(a, []).append(v.astype(np.float32))
    for k, d in D.items():
        br = d['br']; ss = seed_sc[k]
        av = dict(a=np.mean(ss['a'], 0), d=np.mean(ss['d'], 0), d2=np.mean(ss['d2'], 0),
                  b=np.mean([std_within(v, br) for v in ss['b_raw']], 0), c=np.mean([std_within(v, br) for v in ss['c_raw']], 0))
        for c_ in CUTS:
            if len(ss.get(f'cut{c_}', [])) == len(SEEDS4):
                av[f'cut{c_}'] = np.mean(ss[f'cut{c_}'], 0)
        AVG_T[k] = av
        # H1 の作り (seed 7・17)
        i7, i17 = SEEDS4.index(7), SEEDS4.index(17)
        av['h1_a'] = (ss['a'][i7] + ss['a'][i17]) / 2; av['h1_c'] = (ss['c_raw'][i7] + ss['c_raw'][i17]) / 2
        per = {}
        for a in av:
            per[a] = av[a]
        for i, sd in enumerate(SEEDS4):
            for a in ('a', 'b', 'c', 'd', 'd2'):
                v = ss[a + ('_raw' if a in ('b', 'c') else '')][i]
                per[f'{a}_s{sd}'] = v
        for a, v in per.items():
            IN['post'][k][a] = S.arm_eval(d['T'], d['B'], d['P'].molecule_id.values, d['P'].n.values, v)
            if k == 'j_np':
                IN['J'].setdefault(a, [None, None])[0] = T_inset('j_np', PJ[PJ.pan == 'j_np'], v)
            if k == 'j_c1':
                IN['J'].setdefault(a, [None, None])[1] = T_inset('j_c1', PJ[PJ.pan == 'j_c1np'], v)
            if k == 'e180':
                IN['E'][a] = T_inset('e180', PE, v)
        del seed_sc[k]
    IN['J'] = {a: np.r_[v[0], v[1]] for a, v in IN['J'].items()}
    # 腕の点の保存 (T 組の lane)
    for k, d in D.items():
        T = d['T']
        df = pd.DataFrame(dict(lane=T.lane.values, molecule_id=T.molecule_id.values, key=T.key.values))
        for a in ('a', 'b', 'c', 'd', 'd2'):
            df[a] = AVG_T[k][a].astype(np.float32)
        for ln, g in df.groupby('lane', sort=False):
            g.drop(columns='lane').to_parquet(os.path.join(OUT, 'preds', f'{ln}.parquet'), index=False)
    log('T 組 済み')
    # ---------------- H 組: 交差当てはめ
    HT = {l: load_lane_tagged(l)[0] for l in ('h', 'h_c1')}
    hsc = {l: {} for l in HT}     # arm → 全行の配列 (割り k の行を埋める)
    res['folds'] = {}
    if not only_T:
        for k in range(5):
            Qk, evq = fold_Q(Q, k)
            Xk, infk = train_table(Qk)
            res['folds'][k] = dict(n_eval_q=evq.groupby('lane').size().to_dict(), **{kk: infk[kk] for kk in ('layer_w', 'R7_low', 'n_train_q', 'rows')})
            evm = set(evq.molecule_id)
            rows = {l: np.where(HT[l].molecule_id.isin(evm).values)[0] for l in HT}
            for sd in SEEDS4:
                bc, nc = fit_rank(Xk, sd, 'w')
                bb, ib = fit_binary(Xk, sd, nc)
                bbk, nb = fit_rank(Xk, sd, 'wb')
                trees['H'][f'{k}_{sd}'] = dict(c=nc, b=nb, **ib)
                log('H fit', k, sd, trees['H'][f'{k}_{sd}'])
                for l, T in HT.items():
                    if not len(rows[l]):
                        continue
                    Te = T.iloc[rows[l]]
                    Xe = Te[FEATS]
                    cuts = pred_binary(bb, Xe, [ib['n_a'], ib['n_d'], ib['n_d2']] + CUTS)
                    br = bnd(Te)
                    sc = dict(a=pred_binary(bb, Xe, [ib['n_a']])[ib['n_a']], d=cuts[ib['n_d']], d2=cuts[ib['n_d2']],
                              c=std_within(bc.predict(Xe, num_iteration=nc), br), b=std_within(bbk.predict(Xe, num_iteration=nb), br))
                    for c_ in CUTS:
                        sc[f'cut{c_}'] = cuts.get(c_, np.full(len(Te), np.nan))
                    for a, v in sc.items():
                        arr = hsc[l].setdefault(f'{a}_s{sd}', np.full(len(T), np.nan, np.float32))
                        arr[rows[l]] = v
        PHl = {l: PH[PH.pan == l] for l in HT}
        for l, T in HT.items():
            br = bnd(T)
            for a in ('a', 'b', 'c', 'd', 'd2') + tuple(f'cut{c}' for c in CUTS):
                ss = [hsc[l][f'{a}_s{sd}'] for sd in SEEDS4]
                if a.startswith('cut') and any(np.isnan(x).any() for x in ss):
                    continue
                hsc[l][a] = np.mean(ss, 0)
            assert not np.isnan(hsc[l]['a']).any(), (l, '交差当てはめの点に穴')
        keep = [a for a in hsc['h'] if not a.startswith('cut') or '_s' not in a]
        for a in keep:
            if a in hsc['h_c1']:
                IN['H'][a] = np.r_[inset_rows(HT['h'], bnd(HT['h']), PHl['h'], hsc['h'][a]),
                                   inset_rows(HT['h_c1'], bnd(HT['h_c1']), PHl['h_c1'], hsc['h_c1'][a])]
        PH = pd.concat([PHl['h'], PHl['h_c1']], ignore_index=True)
        for l, T in HT.items():
            df = pd.DataFrame(dict(molecule_id=T.molecule_id.values, key=T.key.values))
            for a in ('a', 'b', 'c', 'd', 'd2'):
                df[a] = hsc[l][a].astype(np.float32)
            df.to_parquet(os.path.join(OUT, 'preds', f'{l}.parquet'), index=False)
    res['trees'] = trees
    log('H 組 済み')
    # ---------------- 集計
    res.update(judge(D, PJ, PE, PH, IN, HT, hsc, AVG_T))
    S.jdump(res, os.path.join(EV, 'score.json'))
    log('line', json.dumps(res.get('line'), ensure_ascii=False, default=str))


# ---------------------------------------------------------------- 判定
def judge(D, PJ, PE, PH, IN, HT, hsc, AVG_T):
    bJ = S.Boot(PJ.cl.values, PJ.lay.values, BSEED['J'])
    bE = S.Boot(PE.cl.values, PE.lay.values, BSEED['E'])
    bH = S.Boot(PH.cl.values, PH.lay.values, BSEED['H'])
    mJn = (PJ.pan == 'j_np').values; mJc = (PJ.pan == 'j_c1np').values
    mHc1 = (PH.pan == 'h_c1').values; mHa = (PH.layer == 'C2a').values; mHb = (PH.layer == 'C2b').values

    def parts(x, ref):
        vJ = IN['J'][x].astype(float) - IN['J'][ref]
        vE = IN['E'][x].astype(float) - IN['E'][ref]
        vH = IN['H'][x].astype(float) - IN['H'][ref]
        return dict(T=(bJ.G(vJ, mJc), bJ.G(vJ, mJn), bE.G(vE)), H=(bH.G(vH, mHc1), bH.G(vH, mHa), bH.G(vH, mHb)))

    def d3F(p, fc=None):
        fc = fc or S.FC
        t = S.d3(*p['T'], **fc); h = S.d3(*p['H'], **fc)
        return dict(T=t, H=h, F=(0.5 * t[0] + 0.5 * h[0], 0.5 * t[1] + 0.5 * h[1]))

    def seedwise(X, fn):
        return [fn(parts(f'{X}_s{sd}', f'a_s{sd}')) for sd in SEEDS4]

    def tau_of(vals, floor=FLOOR):
        return max(float(np.std(vals, ddof=1)) / np.sqrt(len(vals)), floor)

    R08 = dict(fC1=0.2, fC3=0.2, r=0.8); R02 = dict(fC1=0.2, fC3=0.2, r=0.2)
    out = {}; arms = ['b', 'c', 'd', 'd2']
    for X in arms:
        p = parts(X, 'a'); f = d3F(p)
        sw = seedwise(X, lambda q: d3F(q)['F'][0])
        tau = tau_of(sw)
        o = dict(D3_F=S.summ(*f['F'], tau=tau), D3_T=S.summ(*f['T'], tau=tau), D3_H=S.summ(*f['H'], tau=tau),
                 tau=dict(tau_d=tau, seedwise_D3_F=sw, raw=float(np.std(sw, ddof=1) / 2)),
                 parts={g: {n_: S.summ(*x) for n_, x in zip(('G_C1', 'G_C2a', 'G_C2b'), p[g])} for g in ('T', 'H')})
        # k2: J-np
        gj = p['T'][1]; swj = [q['T'][1][0] for q in (parts(f'{X}_s{sd}', f'a_s{sd}') for sd in SEEDS4)]
        o['k2_jnp'] = S.summ(*gj, tau=tau_of(swj)); o['k2_jnp']['tau'] = tau_of(swj)
        # k3: r = 0.8 の角
        f8 = d3F(p, R08)['F']; sw8 = seedwise(X, lambda q: d3F(q, R08)['F'][0])
        o['k3_r08'] = S.summ(*f8, tau=tau_of(sw8)); o['k3_r08']['tau'] = tau_of(sw8)
        f2 = d3F(p, R02)['F']; o['r02'] = S.summ(*f2, tau=tau)
        # k1: C1 の守り (J-c1np・h_c1、全分子、Clopper–Pearson の 95% 上端)
        k1 = {}
        for nm, a_in, x_in in (('j_c1np', IN['J']['a'][mJc], IN['J'][X][mJc]), ('h_c1', IN['H']['a'][mHc1], IN['H'][X][mHc1])):
            ref = a_in.astype(bool); drop = ref & ~x_in.astype(bool)
            k1[nm] = dict(n_ref=int(ref.sum()), dropped=int(drop.sum()), frac=float(drop.sum() / max(ref.sum(), 1)), hi_cp=cp_upper(int(drop.sum()), int(ref.sum())))
        o['k1'] = k1
        o['grid_F'] = grid_F(p, tau)
        # r の 0 点 (fC1 = fC3 = 0.2 で D3_F は r の 1 次)
        a0, a1 = d3F(p, dict(fC1=0.2, fC3=0.2, r=0.0))['F'][0], d3F(p, dict(fC1=0.2, fC3=0.2, r=1.0))['F'][0]
        o['r_zero'] = float(-a0 / (a1 - a0)) if a1 != a0 else None
        o['D3_F_vs_a_slope_r'] = dict(r0=a0, r1=a1)
        out[X] = o
    res = dict(arms=out)
    # 条件と行 (§3.4)
    res['line'] = line(out, None)
    res['line_tau_sens'] = line(out, TAU_SENS, parts_fn=parts, d3F=d3F)
    # 要因の対 (記述)
    pairs = {}
    for nm, x, r in (('d-a (binary の木の数)', 'd', 'a'), ('c-d2 (目的、木の数と重みが同じ)', 'c', 'd2'), ('b-d (目的、問いの重みを揃えた)', 'b', 'd'),
                     ('b-c (窓の大きさの重み)', 'b', 'c'), ('d2-a', 'd2', 'a')):
        p = parts(x, r); f = d3F(p)
        sw = [d3F(parts(f'{x}_s{sd}', f'{r}_s{sd}'))['F'][0] for sd in SEEDS4]
        t = tau_of(sw)
        pairs[nm] = dict(D3_F=S.summ(*f['F'], tau=t), D3_T=S.summ(*f['T']), D3_H=S.summ(*f['H']),
                         G_C2b_T=S.summ(*p['T'][2]), G_C2b_H=S.summ(*p['H'][2]), G_C2a_T=S.summ(*p['T'][1]), G_C2a_H=S.summ(*p['H'][1]), tau=t)
    res['pairs'] = pairs
    # binary の木の数の応答 (4 seed 平均の確率を固定の本数で切る)
    curve = {}
    for c_ in CUTS:
        a = f'cut{c_}'
        if a in IN['J'] and a in IN['E'] and a in IN['H']:
            f = d3F(parts(a, 'a')); curve[c_] = dict(D3_F=f['F'][0], D3_T=f['T'][0], D3_H=f['H'][0])
    res['binary_curve_vs_a'] = curve
    # X − U (T 組、記述)
    xu = {}
    for X in ['a'] + arms:
        gj = bJ.G(IN['J'][X].astype(float) - PJ.ctrl.values.astype(float), mJn)
        gc = bJ.G(IN['J'][X].astype(float) - PJ.ctrl.values.astype(float), mJc)
        ge = bE.G(IN['E'][X].astype(float) - PE.ctrl.values.astype(float))
        xu[X] = dict(D3_T=S.summ(*S.d3(gc, gj, ge)), G_jc1np=S.summ(*gc), G_jnp=S.summ(*gj), G_e180=S.summ(*ge))
    res['X_minus_U_T'] = xu
    # 事後の記述の panel (判定に使わない) と J-alt の C2b 層 (P11)
    post = {}
    for k, d in D.items():
        P = d['P']; bt = d['boot']
        masks = {'all': None}
        if k == 'j_alt':
            masks = {'C2a': (P.jlay == 'C2a').values, 'C2b': (P.jlay == 'C2b').values}
        for mn, mk in masks.items():
            post[f'{k}:{mn}'] = {X: S.summ(*bt.G(IN['post'][k][X].astype(float) - IN['post'][k]['a'], mk)) for X in arms}
            post[f'{k}:{mn}']['recall_raw'] = {X: float(IN['post'][k][X][mk if mk is not None else slice(None)].mean()) for X in ['a'] + arms}
    res['post_desc'] = post
    res['P11_jalt_C2b_c_minus_a'] = post['j_alt:C2b']['c']
    # 深さの帯 (R0 で 21〜n、MH + neg) の X だけ / H′ だけ
    band = {}

    def band_count(name, P, ina, inx, r0):
        r0 = pd.to_numeric(pd.Series(list(r0)), errors='coerce').values
        mk = P.lay.isin(['MH', 'neg']).values & np.isfinite(r0) & (r0 >= 21) & (r0 <= P.n.values)
        return dict(n_band=int(mk.sum()), x_only=int((mk & inx & ~ina).sum()), a_only=int((mk & ina & ~inx).sum()))
    r0J = np.r_[D['j_np']['M'].set_index('molecule_id').r_R0.reindex(PJ[mJn].molecule_id).values,
                D['j_c1']['M'].set_index('molecule_id').r_R0.reindex(PJ[mJc].molecule_id).values]
    r0E = D['e180']['M'].set_index('molecule_id').r_R0.reindex(PE.molecule_id).values
    for X in arms:
        band[X] = {'j_np': band_count('j_np', PJ[mJn], IN['J']['a'][mJn], IN['J'][X][mJn], r0J[mJn]),
                   'j_c1np': band_count('j_c1np', PJ[mJc], IN['J']['a'][mJc], IN['J'][X][mJc], r0J[mJc]),
                   'e180_C2b': band_count('e180', PE, IN['E']['a'], IN['E'][X], r0E),
                   'h_C2a': band_count('h', PH[mHa], IN['H']['a'][mHa], IN['H'][X][mHa], PH.r_R0.values[mHa]),
                   'h_C2b': band_count('h', PH[mHb], IN['H']['a'][mHb], IN['H'][X][mHb], PH.r_R0.values[mHb]),
                   'h_c1': band_count('h', PH[mHc1], IN['H']['a'][mHc1], IN['H'][X][mHc1], PH.r_R0.values[mHc1])}
        for k in ('j_e180', 'j_alt'):
            P = D[k]['P']; M = D[k]['M'].set_index('molecule_id')
            mk = (P.jlay == 'C2b').values if k == 'j_alt' else np.ones(len(P), bool)
            band[X][k + (':C2b' if k == 'j_alt' else '')] = band_count(k, P[mk], IN['post'][k]['a'][mk], IN['post'][k][X][mk], M.r_R0.reindex(P.molecule_id[mk]).values)
    res['band'] = band
    # 上位 n に入る旗つきの候補の平均本数
    fl = {}
    for X in ['a'] + arms:
        fl[X] = {k: flagged_topn(D[k]['T'], D[k]['br'], D[k]['P'], AVG_T[k][X]) for k in ('j_e180', 'j_np', 'e180')}
        if hsc.get('h'):
            fl[X]['h'] = flagged_topn(HT['h'], bnd(HT['h']), PH[PH.pan == 'h'], hsc['h'][X])
    res['flagged_in_topn'] = fl
    # H1 (seed 7・17 の PROP-117 の作り) の在否を保存 (照合は check.json)
    res['H1_inset_counts'] = {k: dict(h1_a=int(IN['post'][k]['h1_a'].sum()), h1_c=int(IN['post'][k]['h1_c'].sum())) for k in D}
    res['n_mol'] = dict(j_np=int(mJn.sum()), j_c1np=int(mJc.sum()), e180_C2b=int(len(PE)), h_c1=int(mHc1.sum()), h_C2a=int(mHa.sum()), h_C2b=int(mHb.sum()))
    # R5: E180 C2b の帯の分子の正解と J-e180 の正解の最大 Tc
    try:
        res['R5_e180_band_vs_je180'] = r5(D, PE, r0E)
    except Exception as e:  # 記述だけ
        res['R5_e180_band_vs_je180'] = f'失敗: {e!r}'
    return res


def grid_F(p, tau):
    out = {}
    for f1 in (0.1, 0.2, 0.3):
        for f3 in (0.1, 0.2, 0.3):
            for r in (0.2, 0.5, 0.8):
                fc = dict(fC1=f1, fC3=f3, r=r)
                t = S.d3(*p['T'], **fc); h = S.d3(*p['H'], **fc)
                out[f'fC1={f1},fC3={f3},r={r}'] = S.summ(0.5 * t[0] + 0.5 * h[0], 0.5 * t[1] + 0.5 * h[1], tau=tau)
    pts = [v['pt'] for v in out.values()]
    return dict(cells=out, min=min(pts), max=max(pts), n_pos=int(sum(x > 0 for x in pts)))


def line(out, tau_fix, parts_fn=None, d3F=None):
    """§3.4 の行。tau_fix があれば全ての τ を置き換えて読み直す (併読)"""
    def hi(o, key):
        v = o[key]
        if tau_fix is None:
            return v['hi_s']
        s = float(np.sqrt(v['se'] ** 2 + tau_fix ** 2)); return v['pt'] + 1.96 * s

    def lo(o, key):
        v = o[key]
        if tau_fix is None:
            return v['lo_s']
        s = float(np.sqrt(v['se'] ** 2 + tau_fix ** 2)); return v['pt'] - 1.96 * s
    cond = {}; delta = {}
    for X in ('b', 'c', 'd'):
        o = out[X]
        k1 = all(v['hi_cp'] is not None and v['hi_cp'] <= 0.03 for v in o['k1'].values())
        k2 = hi(o, 'k2_jnp') >= 0
        k3 = hi(o, 'k3_r08') >= 0
        k4 = o['D3_T']['pt'] >= 0
        cond[X] = dict(k1=k1, k2=k2, k3=k3, k4=k4, all=bool(k1 and k2 and k3 and k4))
        delta[X] = o['D3_F']['pt']
    elig = [X for X in ('b', 'c', 'd') if cond[X]['all'] and delta[X] >= ADOPT]
    fail_hi = [X for X in ('b', 'c', 'd') if delta[X] >= ADOPT and not cond[X]['all']]
    pick = None; tie = None
    if elig:
        row = 1
        pick = max(elig, key=lambda x: delta[x])
        mbc = max(('b', 'c'), key=lambda x: delta[x])
        tau_t = tau_fix if tau_fix is not None else out[mbc]['tau']['tau_d']
        tie = dict(max_bc=mbc, gap=float(delta[mbc] - delta['d']), tau=tau_t, d_cond=cond['d']['all'])
        if pick != 'd' and delta[mbc] - delta['d'] < tau_t and cond['d']['all']:
            pick = 'd'; tie['applied'] = True
        sig = lo(out[pick], 'D3_F') > 0
        read = f'{pick} を A の頭に' + (' (H′ より上)' if sig else ' (点で上、有意でない → H′ の出力も書き出す)')
        aout = [pick] if sig else [pick, 'a']
    elif fail_hi:
        row = 3; read = f'Δ ≥ +0.002 だが条件を満たさない腕 {fail_hi} → 理由を書いてユーザーへ (既定は H′)'; aout = ['a']
    else:
        row = 2; read = 'どの X も Δ < +0.002 → H′ のまま'; aout = ['a']
    close = all(hi(out[X], 'D3_F') < CLOSE for X in ('b', 'c'))
    o = dict(row=row, read=read, pick=pick, aout_arms=aout, delta=delta, cond=cond, eligible=elig, fail_hi_also=fail_hi if row == 1 else None,
             tie=tie, close_lambdarank=close, close_read=('lambdarank の頭に D3_F で +0.004 以上の得は無い (candidates から外す)' if close
                                                         else ('未決 (検出力不足、筋は残す)' if row == 2 else '閉じない')),
             hi_D3_F={X: hi(out[X], 'D3_F') for X in ('b', 'c', 'd')}, lo_D3_F={X: lo(out[X], 'D3_F') for X in ('b', 'c', 'd')})
    if tau_fix is None and pick:
        o['side'] = dict(r02_pick_pt=out[pick]['r02']['pt'], r02_below=bool(out[pick]['r02']['pt'] < 0))
    return o


def r5(D, PE, r0E):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'), columns=['lane', 'molecule_id', 'smiles'])
    mem = mem[mem.lane.isin(S.E180)]; mem['molecule_id'] = mem.molecule_id.astype(str)
    smi = dict(zip(mem.molecule_id, mem.smiles))
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    js = [str(t).split(',')[0] for t in pn[pn.panel == 'J-e180'].truth_smiles]

    def fp(s):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        return gen.GetFingerprint(m) if m is not None else None
    jf = [f for f in (fp(s) for s in js) if f is not None]
    r0 = pd.to_numeric(pd.Series(list(r0E)), errors='coerce').values
    mk = PE.lay.isin(['MH', 'neg']).values & np.isfinite(r0) & (r0 >= 21) & (r0 <= PE.n.values)
    tc = []
    for m in PE.molecule_id.values[mk]:
        f = fp(smi.get(m))
        if f is not None:
            tc.append(max(DataStructs.BulkTanimotoSimilarity(f, jf)))
    tc = np.array(tc)
    return dict(n_band=int(mk.sum()), n_fp=int(len(tc)), q10_50_90=[float(x) for x in np.percentile(tc, [10, 50, 90])] if len(tc) else None,
                n_ge085=int((tc >= 0.85).sum()), n_ge07=int((tc >= 0.7).sum()))


# ---------------------------------------------------------------- 段 aout
def stage_aout():
    sc = json.load(open(os.path.join(EV, 'score.json')))
    arms = sc['line']['aout_arms']
    od = os.path.join(OUT, 'a_out'); os.makedirs(od, exist_ok=True)
    feat_cols = ['fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']
    flag_cols = ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc']
    summ = {}
    for lane in LANES + ['h', 'h_c1']:
        T, M = load_lane_tagged(lane)
        pr = pd.read_parquet(os.path.join(OUT, 'preds', f'{lane}.parquet'))
        assert len(pr) == len(T) and (pr.molecule_id.values == T.molecule_id.values).all() and (pr.key.values == T.key.values).all(), (lane, '点の表と特徴の表の行が合わない')
        mi = M.set_index('molecule_id')
        if lane in S.JL or lane in ('h', 'h_c1'):
            nB = T.molecule_id.map(lambda m: len(mi.pc_keys[m] or []) + 29)
        else:
            rp = S.R0PM(); s = rp[rp.lane == lane].set_index('molecule_id')
            nB = T.molecule_id.map(s.n_U)
        df = T[['molecule_id', 'key']].copy(); df['n_B'] = nB.values.astype(int)
        br = bnd(T)
        for a in arms:
            v = pr[a].values.astype(float)
            df[f'A_{a}'] = v.astype(np.float32)
            # 分子の中の順位 (点の降順、同点は表の順)
            rk = np.empty(len(v), np.int32)
            for s0, e0 in zip(br[:-1], br[1:]):
                o = np.argsort(-v[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
            df[f'A_{a}_rank'] = rk; df[f'A_{a}_inB'] = rk <= df.n_B.values
        for c in feat_cols:
            df[c] = T[c].values
        for c in flag_cols:
            df[c] = T[c].values
        df['y'] = T.y.values
        df.to_parquet(os.path.join(od, f'{lane}.parquet'), index=False)
        summ[lane] = dict(rows=int(len(df)), mols=int(df.molecule_id.nunique()))
        log('aout', lane, summ[lane])
    S.jdump(dict(arms=arms, lanes=summ, dir='data/processed/p118/a_out (git 外)'), os.path.join(ROOT, 'experiments/evidence/p118-aout/aout.json'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['check', 'run', 'aout'], required=True)
    ap.add_argument('--only-T', action='store_true')
    a = ap.parse_args()
    if a.stage == 'check':
        stage_check()
    elif a.stage == 'run':
        stage_run(a.only_T)
    else:
        stage_aout()


if __name__ == '__main__':
    main()
