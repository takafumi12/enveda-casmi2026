"""c1104-CONF の gate 0 (11-13 の安い検査 #3、ledger c1104-conf-g0、11-12 ユーザー承認は gate 0 だけ)。
読みの線は experiments/evidence/c1104-conf-g0/rule.json に値の前に固定した。

守り (c127.guard: e = engine 1 の 1 位が C の並びで 2 位以下、gap = r̄(w) − r̄(e) < θ なら e を 1 位へ) の固定の θ を、
分子ごとの差の特徴 4 本 (gap・d_A_a・照合を除く 5 族の 1 位の数の差・d_gl_z) の logistic に替える。
  学習 = 腕ごと (NPX@R の交差 10 本) の H の OOF (8 seed 平均の確率・raw、相手 R_m の窓)。t は H の割り f の交差の D_H で選ぶ
  読み = EV1 の予測 (8 seed 平均) に掛け、FX.combine で 10 本を 1 本に、今の θ の守りとの D_EV1^x の paired 差 (S2.pair_read)
  記述 = 4 列 + d_lib・戻し先を照合の単独 1 位・完全に当てた上限・守りなしとの差・上書き / 救いの数・係数の符号
器は scripts/p136/fit_xr.py (P136XR_VAR=R) の FX・GD・S2 をそのまま使う (p136-post-c2a と同じ包み)。
usage: P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/chk1113/conf_g0.py
"""
import json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX, GD, S2 = XR.FX, XR.GD, XR.S2
MAIN = XR.MAIN
ARMS_R = os.path.join(MAIN, 'processed/p136/fit_xr/R/arms')
TRAIN_R = os.path.join(MAIN, 'processed/p136/fit_xr/R/p133/train.parquet')
FEAT_R = XR.FEAT_R
EVD = os.path.join(ROOT, 'experiments/evidence/c1104-conf-g0')
PJ = os.path.join(EVD, 'conf.json')
LAY = ('C1', 'C2a', 'C2b')
W = GD.W
SPL = list(XR.SPL)
TGRID = (0.3, 0.4, 0.5, 0.6, 0.7)
FAMR = ('rank_fz', 'e1__fr_rank', 'e1__fragnet__fn_rank', 'gl_rank', 'ice_rank')
F4 = ['gap', 'd_A_a', 'd_top1', 'd_gl_z']
F5 = F4 + ['d_lib']
T0 = time.time()


def log(*a):
    print(f'[chk1113 conf {time.time()-T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- 分子ごとの守りの表
def prep_rows(F, s, r, drop_nosmiles):
    """F (行の表、extras の列つき) と点 → ranked_table (c127) に extras を載せて返す"""
    from c127.guard import ranked_table
    Dd = pd.DataFrame(dict(m=F['_m'].values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                           e1top=(F.e1_rank == 1).values, y=F.y.astype(bool).values, smiles=F.smiles.values,
                           A_a=F.A_a.values.astype(float), gl_z=F.gl_z.fillna(0).values.astype(float),
                           top1=np.sum([(F[c] == 1).values for c in FAMR], 0).astype(float),
                           lib=F.e1__lib_max.fillna(0).values.astype(float)))
    return ranked_table(Dd, drop_nosmiles=drop_nosmiles)


def tpos(R, newpos, mids):
    """新しい位置 (行ごと) → 分子ごとの正解の最上位 (25 超・居ない = 0)"""
    t = pd.Series(np.where(R.y.values, newpos, 10 ** 9), index=R.m.values).groupby(level=0).min().reindex(mids).fillna(10 ** 9).values
    return np.where((t >= 1) & (t <= 25), t, 0).astype(int)


def rrv(p):
    p = np.asarray(p, float)
    return np.where(p > 0, 1.0 / np.maximum(p, 1), 0.0)


def move_to_top(R, pos, tgt_row, fire_m):
    """分子ごとに tgt_row (R の行番号、無ければ -1) を 1 位へ。fire_m は分子 (R.m の順の unique ではなく dict) の旗"""
    m = R.m.values
    tr = pd.Series(tgt_row)
    tpos_ = np.full(len(R), 0)
    fm = np.zeros(len(R), bool)
    rowpos = {}
    for mm, i in tgt_row.items():
        if i >= 0 and fire_m.get(mm, False):
            rowpos[mm] = pos[i]
    if not rowpos:
        return pos.copy()
    ep = pd.Series(m).map(rowpos).values.astype(float)
    fm = ~np.isnan(ep)
    is_t = np.zeros(len(R), bool)
    is_t[[tgt_row[mm] for mm in rowpos]] = True
    new = pos.copy()
    new = np.where(fm & is_t, 1, np.where(fm & (pos < ep), pos + 1, pos))
    del tr, tpos_
    return new


def guard_feats(R, pos, tgt):
    """w = pos 1 の行・e = tgt の行 (分子 → 行番号)。差の特徴 (e − w、gap は w − e)"""
    m = R.m.values
    w_row = {mm: i for i, mm in zip(np.flatnonzero(pos == 1), m[pos == 1])}
    rows = [(mm, w_row[mm], i) for mm, i in tgt.items() if i >= 0 and pos[i] >= 2]
    if not rows:
        return pd.DataFrame(columns=['m', 'w', 'e'] + F5)
    mm, wi, ei = map(np.array, zip(*rows))
    r = R.r.values; A = R.A_a.values; t1 = R.top1.values; gz = R.gl_z.values; lb = R.lib.values
    return pd.DataFrame(dict(m=mm, w=wi, e=ei, gap=r[wi] - r[ei], d_A_a=A[ei] - A[wi], d_top1=t1[ei] - t1[wi],
                             d_gl_z=gz[ei] - gz[wi], d_lib=lb[ei] - lb[wi]))


def e1_target(R):
    E = R[R.e1top.astype(bool).values]
    first = E.groupby('m', sort=False).head(1)
    return dict(zip(first.m.values, first.index.values))


def lib_target(R):
    """照合の単独 1 位: 分子の中で lib が最大の行が 1 つだけ、かつ lib > 0"""
    g = R.groupby('m', sort=False).lib
    mx = g.transform('max').values
    top = (R.lib.values == mx) & (mx > 0)
    cnt = pd.Series(top, index=R.m.values).groupby(level=0).sum()
    ok = set(cnt.index[cnt.values == 1])
    idx = np.flatnonzero(top)
    return {R.m.values[i]: i for i in idx if R.m.values[i] in ok}


class Mol:
    """1 本の C の点 (確率・raw) と行の表 → 守りの変種ごとの正解の位置"""

    def __init__(self, F, s, r, mids, drop_nosmiles):
        self.R = prep_rows(F, s, r, drop_nosmiles).reset_index(drop=True)
        self.pos = self.R.pos.values.astype(int)
        self.mids = mids
        self.te = e1_target(self.R)
        self.G = guard_feats(self.R, self.pos, self.te)
        self.p_off = tpos(self.R, self.pos, mids)

    def pos_fire(self, fire_set, base_pos=None, tgt=None):
        bp = self.pos if base_pos is None else base_pos
        tg = self.te if tgt is None else tgt
        fm = {m: True for m in fire_set}
        return move_to_top(self.R, bp, tg, fm)

    def benefit(self, G, base_pos, tgt):
        """候補ごとに戻したときの RR − 戻さないときの RR"""
        p0 = tpos(self.R, base_pos, self.mids)
        p1 = tpos(self.R, self.pos_fire(set(G.m), base_pos, tgt), self.mids)
        ix = {m: i for i, m in enumerate(self.mids)}
        return np.array([rrv(p1[ix[m]]) - rrv(p0[ix[m]]) for m in G.m])


def fit_lr(X, b):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    k = b != 0
    y = (b[k] > 0).astype(int)
    if k.sum() < 5 or len(set(y)) < 2:
        return None
    sc = StandardScaler().fit(X[k])
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[k]), y, sample_weight=np.abs(b[k]))
    return sc, lr


def pred_lr(mdl, X):
    if mdl is None:
        return np.zeros(len(X))
    sc, lr = mdl
    return lr.predict_proba(sc.transform(X))[:, 1]


def d_h(rr, rr0, lay):
    return float(sum(W[c] * (rr - rr0)[lay == c].mean() for c in LAY))


# ---------------------------------------------------------------- H の側 (腕 1 本)
def h_arm(nm, X, inT, XE):
    o = pickle.load(open(os.path.join(ARMS_R, nm, 'oof.pkl'), 'rb'))
    ix = {(q, k): i for i, (q, k) in enumerate(zip(X.qid, X.key)) if inT[i]}
    pos_ = np.array([ix[(q, k)] for q, k in zip(o['qid'], o['key'])])
    assert len(set(pos_)) == len(pos_)
    pm = np.mean([v[0] for v in o['oof'].values()], 0); rm = np.mean([v[1] for v in o['oof'].values()], 0)
    F = XE.iloc[pos_].copy()
    th = FX.theta_of(os.path.join(ARMS_R, nm, 'oof.pkl'))
    mids = sorted(set(F._m))
    M = Mol(F, pm, rm, mids, drop_nosmiles=False)
    q = F.drop_duplicates('_m').set_index('_m')
    lay = q.layer.reindex(mids).values; fold = q.f.reindex(mids).values
    # identity: θ の規則を自前の並べ替えと c127.guard で
    from c127.guard import guard
    Xg, info = guard(M.R, th['theta_value'])
    p_ref = FX.JA_tpos(Xg, mids)
    G = M.G
    fire_th = set(G.m[G.gap < th['theta_value']])
    p_th = tpos(M.R, M.pos_fire(fire_th), mids)
    assert (p_th == p_ref).all(), (nm, 'H: 自前の θ の守りが c127.guard と違う', int((p_th != p_ref).sum()))
    assert set(info.index[info.fire]) == fire_th
    b = M.benefit(G, M.pos, M.te)
    gfold = pd.Series(fold, index=mids).reindex(G.m).values
    out = dict(theta=th['theta_value'], theta_sel=th['theta_sel'], n_cand=int(len(G)), n_b_pos=int((b > 0).sum()), n_b_neg=int((b < 0).sum()))
    rr0 = rrv(M.p_off); rr_th = rrv(p_th)
    out['D_H'] = dict(theta=d_h(rr_th, rr0, lay))
    res_feats = {}
    for fs_name, fs in (('F4', F4), ('F5', F5)):
        Xf = G[fs].values.astype(float)
        poof = np.zeros(len(G))
        for k in range(5):
            tr = gfold != k
            poof[~tr] = pred_lr(fit_lr(Xf[tr], b[tr]), Xf[~tr])
        dd = {}
        for t in TGRID:
            fs_ = set(G.m[poof >= t])
            dd[t] = d_h(rrv(tpos(M.R, M.pos_fire(fs_), mids)), rr0, lay)
        tsel = max(TGRID, key=lambda t: (dd[t], -abs(t - 0.5)))
        mdl = fit_lr(Xf, b)
        res_feats[fs_name] = dict(model=mdl, t=tsel, D_H_grid=dd, D_H_sel=dd[tsel],
                                  coef=(dict(zip(fs, map(float, mdl[1].coef_[0] / mdl[0].scale_))) if mdl else None))
    out['D_H'].update({f'learn_{k}': v['D_H_sel'] for k, v in res_feats.items()})
    out['D_H']['oracle'] = d_h(rrv(tpos(M.R, M.pos_fire(set(G.m[b > 0])), mids)), rr0, lay)
    # 照合の単独 1 位へ戻す (今の θ の守りの後)
    tl = lib_target(M.R)
    pos_th = M.pos_fire(fire_th)
    GL = guard_feats(M.R, pos_th, tl)
    bl = M.benefit(GL, pos_th, tl)
    gfl = pd.Series(fold, index=mids).reindex(GL.m).values
    Xl = GL[F4].values.astype(float)
    pl = np.zeros(len(GL))
    for k in range(5):
        tr = gfl != k
        pl[~tr] = pred_lr(fit_lr(Xl[tr], bl[tr]), Xl[~tr])
        ddl = {}
    for t in TGRID:
        fs_ = set(GL.m[pl >= t])
        ddl[t] = d_h(rrv(tpos(M.R, move_to_top(M.R, pos_th, tl, {m: True for m in fs_}), mids)), rr_th, lay)
    tl_sel = max(TGRID, key=lambda t: (ddl[t], -abs(t - 0.5)))
    mdl_l = fit_lr(Xl, bl)
    res_feats['LIB'] = dict(model=mdl_l, t=tl_sel, D_H_grid=ddl, D_H_sel=ddl[tl_sel],
                            coef=(dict(zip(F4, map(float, mdl_l[1].coef_[0] / mdl_l[0].scale_))) if mdl_l else None))
    out['D_H']['lib_over_theta'] = ddl[tl_sel]
    out['n_cand_lib'] = int(len(GL))
    return out, res_feats, th


# ---------------------------------------------------------------- EV1 の側 (腕 1 本)
def ev1_arm(nm, th, RF, Fe, ke):
    pr = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb'))
    sd = pr['seeds'][:8]
    s = np.mean([pr['pred']['ev1'][x][0] for x in sd], 0); r = np.mean([pr['pred']['ev1'][x][1] for x in sd], 0)
    mids = sorted(set(Fe._m))
    M = Mol(Fe, s, r, mids, drop_nosmiles=True)
    G = M.G
    fire_th = set(G.m[G.gap < th['theta_value']])
    pos_th = M.pos_fire(fire_th)
    P = {'off': M.p_off, 'theta': tpos(M.R, pos_th, mids)}
    a = FX.agg_arm(nm, th['theta_value'], ke, pr=pr)
    ix = {m: i for i, m in enumerate(mids)}
    miss = [m for m in ke if m not in ix]
    assert len(miss) < 0.01 * len(ke), ('EV1 の表に居ない分子が多い', len(miss))
    kk = [ix.get(m, -1) for m in ke]

    def rrk(p):
        return np.array([rrv(p[i]) if i >= 0 else 0.0 for i in kk])
    assert np.allclose(rrk(P['theta']), a['on']) and np.allclose(rrk(P['off']), a['off']), (nm, 'EV1: 自前の θ の守りが agg_arm と違う')
    fires = {'theta': fire_th}
    for k in ('F4', 'F5'):
        md = RF[k]
        p = pred_lr(md['model'], G[F4 if k == 'F4' else F5].values.astype(float))
        fires[k] = set(G.m[p >= md['t']])
        P[f'learn_{k}'] = tpos(M.R, M.pos_fire(fires[k]), mids)
    b = M.benefit(G, M.pos, M.te)
    fires['oracle'] = set(G.m[b > 0])
    P['oracle'] = tpos(M.R, M.pos_fire(fires['oracle']), mids)
    tl = lib_target(M.R)
    GL = guard_feats(M.R, pos_th, tl)
    pl = pred_lr(RF['LIB']['model'], GL[F4].values.astype(float))
    fl = set(GL.m[pl >= RF['LIB']['t']])
    P['lib'] = tpos(M.R, move_to_top(M.R, pos_th, tl, {m: True for m in fl}), mids)
    # 上書き・救い (C の 1 位が正解 ∧ 発火 / C の 1 位が誤り ∧ 発火 ∧ e が正解)
    eok = {m: bool(M.R.y.values[i]) for m, i in M.te.items()}
    c_ok = {m: (M.p_off[ix[m]] == 1) if m in ix else False for m in ke}
    cnt = {v: dict(fire=np.array([m in fires[v] for m in ke]), over=np.array([(m in fires[v]) and c_ok[m] for m in ke]),
                   resc=np.array([(m in fires[v]) and (not c_ok[m]) and eok.get(m, False) for m in ke])) for v in fires}
    return {v: rrk(p) for v, p in P.items()}, cnt, dict(n_missing=len(miss), n_cand=int(len(G)), n_cand_lib=int(len(GL)), n_fire={v: len(f) for v, f in fires.items()}, n_fire_lib=len(fl))


def main():
    assert not os.path.exists(PJ), f'{PJ} は書き済み (上書きしない)'
    rule = json.load(open(os.path.join(EVD, 'rule.json')))
    S2.set_partner(XR.E1W_R)
    X, inT = FX.h_x_y()
    TR = pd.read_parquet(TRAIN_R, columns=['qid', 'key', 'e1__fr_rank', 'e1__fragnet__fn_rank', 'e1__lib_max'])
    XE = X.drop(columns=[c for c in ('e1__fr_rank', 'e1__fragnet__fn_rank', 'e1__lib_max') if c in X.columns])
    XE = XE.merge(TR, on=['qid', 'key'], how='left', validate='m:1')
    assert len(XE) == len(X) and (XE.qid.values == X.qid.values).all() and (XE.key.values == X.key.values).all()
    XE['_m'] = XE.qid.values
    for c in ('A_a', 'gl_z', 'rank_fz', 'gl_rank', 'ice_rank', 'e1__fr_rank', 'e1__fragnet__fn_rank', 'e1__lib_max', 'f', 'layer'):
        assert c in XE.columns, c
    assert XE.loc[inT, 'e1__fr_rank'].notna().any() and XE.loc[inT, 'e1__lib_max'].notna().any()
    # EV1 の行 (fe_lane と同じ行の順) に extras
    Fe = FX.fe_lane('ev1').copy()
    FR = pd.read_parquet(os.path.join(FEAT_R, 'ev1.parquet'), columns=['molecule_id', 'key', 'A_a', 'gl_z', 'rank_fz', 'gl_rank', 'ice_rank',
                                                                       'e1__fr_rank', 'e1__fragnet__fn_rank', 'e1__lib_max'])
    assert len(FR) == len(Fe) and (FR.molecule_id.astype(str).values == Fe.molecule_id.values).all() and (FR.key.values == Fe.key.values).all()
    for c in FR.columns[2:]:
        Fe[c] = FR[c].values
    Fe['_m'] = Fe.molecule_id.values
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    ss = FX.seal_sets()['near']
    VS = ('off', 'theta', 'learn_F4', 'learn_F5', 'oracle', 'lib')
    XRv = {v: {} for v in VS}; CNT = {}; HINFO = {}; EINFO = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            hi, RF, th = h_arm(nm, X, inT, XE)
            HINFO[nm] = dict(hi, t={k: v['t'] for k, v in RF.items()}, D_H_grid={k: v['D_H_grid'] for k, v in RF.items()},
                             coef={k: v['coef'] for k, v in RF.items()})
            rr[h], CNT[nm], EINFO[nm] = ev1_arm(nm, th, RF, Fe, ke)
            log(nm, 'θ', round(th['theta_value'], 3), 'H D_H', {k: round(v, 4) for k, v in hi['D_H'].items()}, 't', HINFO[nm]['t'])
        for v in VS:
            XRv[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        for h, u in ((0, u0), (1, u1)):
            CNT[f'NPX_{r}_h{h}']['_use'] = u
    XB = {v: np.mean([XRv[v][r] for r in SPL], 0) for v in VS}
    # identity: 今の θ の守り = p136-s3-4 の R の分子ごとの値
    S34 = pd.read_parquet(os.path.join(MAIN, 'processed/p136/s3_4/ev1_s3_4.parquet'))
    assert (S34.molecule_id.astype(str).values == np.array(ke)).all()
    idn = dict(theta=float(np.abs(XB['theta'] - S34.R.values).max()), off=float(np.abs(XB['off'] - S34.R_off.values).max()))
    assert idn['theta'] < 1e-12 and idn['off'] < 1e-12, idn
    log('identity 通過 (今の θ の守り・守りなしが p136-s3-4 の R と全分子一致)', idn)
    rd = {}
    for v, a in (('learn_F4', 'theta'), ('learn_F5', 'theta'), ('lib', 'theta'), ('oracle', 'theta'),
                 ('learn_F4', 'off'), ('theta', 'off'), ('learn_F5', 'off'), ('oracle', 'off')):
        rd[f'{v}_minus_{a}'] = S2.pair_read(E, XB[v], XB[a], cells, lay, XRv[v], XRv[a], TAU)
        log(v, '−', a, {c: (rd[f'{v}_minus_{a}'][c]['pt'], rd[f'{v}_minus_{a}'][c]['lo'], rd[f'{v}_minus_{a}'][c]['hi'])
                        for c in ('C1', 'C2a', 'C2b', 'D_EV1x')})
    main_ = rd['learn_F4_minus_theta']['D_EV1x']
    hmean = float(np.mean([HINFO[nm]['D_H']['learn_F4'] - HINFO[nm]['D_H']['theta'] for nm in HINFO]))
    if main_['lo'] > 0 and main_['pt'] >= 0.002 and hmean > 0:
        verdict = 'include'
    elif main_['hi'] < 0.001 or main_['pt'] <= 0:
        verdict = 'exclude'
    else:
        verdict = 'need_prop'
    # 上書き・救いの数 (C 10 本の採点した分子の平均)
    gc = {}
    for v in ('theta', 'F4', 'F5', 'oracle'):
        acc = {c: dict(fire=[], over=[], resc=[]) for c in LAY}
        for nm, cn in CNT.items():
            u = cn['_use']
            for c in LAY:
                k = (lay == c) & u
                for x in ('fire', 'over', 'resc'):
                    acc[c][x].append(int((cn[v][x] & k).sum()))
        gc[v] = {c: {x: round(float(np.mean(y)), 2) for x, y in d.items()} for c, d in acc.items()}
    signs = {k: {f: int(np.sum([np.sign(HINFO[nm]['coef'][k][f]) for nm in HINFO if HINFO[nm]['coef'][k]])) for f in (F4 if k != 'F5' else F5)}
             for k in ('F4', 'F5', 'LIB')}
    rep = dict(id='c1104-conf-g0', rule=rule['verdict'][verdict], verdict_key=verdict, pythonhashseed=os.environ.get('PYTHONHASHSEED'),
               base='NPX@R+守り (相手 R_m、θ は腕ごとの規則) = p136-s3-4 の R', identity=idn,
               main=rd['learn_F4_minus_theta'], reads=rd,
               levels={v: FX.lvx(XB[v], {c: lay == c for c in LAY}) for v in VS},
               H=dict(mean={k: float(np.mean([HINFO[nm]['D_H'][k] for nm in HINFO])) for k in HINFO[next(iter(HINFO))]['D_H']},
                      learn_F4_minus_theta_mean=hmean, per_arm=HINFO),
               ev1_arm=EINFO, guard_counts=gc, coef_sign_sum=signs,
               scout_rough=dict(learned='D +0.0153', theta='D +0.0163', src='docs/analysis/c1-alternatives-2026-11-13.md §3 の G (EV1 の中の 5 分割、照合を含む 4 つの特徴)'),
               secs=round(time.time() - T0, 1))
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('verdict', verdict, 'main', main_)


if __name__ == '__main__':
    main()
