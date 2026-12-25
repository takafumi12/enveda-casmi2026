"""PROP-147 段 0 の G-mech (§2.2、p147-rule の G-mech、値の前に固定済み)。CPU のみ、提出に使わない試しの C (roles の台帳に足さない)。

(a) b-probe-curve の器 (NPX@R の交差 10 本、H を構造の塊で 1/4・1/2 に入れ子で間引く 3 rep、np の交差の半分はそのまま、
    木の数 = seed 7 の 5 割りの早期停止の中央値、全部の学習は SEEDS4、θ は基準 NPX@R の H の OOF の規則の θ に固定) で
    stack = 155 列 + stk 1 列 (R_m の ranker の e1_raw の窓の中の順位の分位 q = δ の表の窓の行の中の e1_raw の順位 (降順、min) / その行の数、窓の外は欠け。e1_rank は ranker の窓 60 の中の順位で δ の行の外も数えるので使わない。
    H の行は ranker/oof_m の割りの OOF の窓 = c1104-e1stack-r-g0 と同じ源) を学び、stack − 基準 (同じ割合・同じ rep の間引き) の
    C2b の差 (守りつき・なし) を各量で。基準の 1/4・1/2 は b-probe-curve の保存の pred (scratchpad bcurve/all)、1× は保存の NPX@R の先頭 4 seed。
    ρ = clip(C2b_diff(6x 外挿) / C2b_diff(1x), 0, 1)、外挿は log2(量) に対する C2b の差 (rep の平均) の最小二乗の直線 (3 点)。
(b) 分子の単位で窓の点の分布 (e1_raw の最大・1 位と 2 位の差・窓の行の数・窓の外の行の割合) から C2a / C2b を当てる AUC
    (学習側のラベルだけ、分子の 5 割りの交差、LightGBM 既定)。lane は H (h)。hx の窓は段 1 の注入の後 (--lanes h,hx)。
  --stage arms --rep k --frac 0.25,0.5[,1.0]   (1.0 は rep 0 だけ)
  --stage score  → experiments/evidence/p147-s0/gmech_a.json
  --stage auc [--lanes h]  → experiments/evidence/p147-s0/gmech_b.json
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/gmech.py --stage ...
"""
import argparse, hashlib, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX, GD, S2 = XR.FX, XR.GD, XR.S2
FA = FX.FA
MAIN = XR.MAIN
ARMS_R = os.path.join(MAIN, 'processed/p136/fit_xr/R/arms')
BC = os.path.join(MAIN, 'processed/p147/gmech/bcurve')   # b-probe-curve の pred (11-14 に scratchpad から写した、作り = scripts/p147/bcurve_src/bcurve.py)
OUT = os.path.join(MAIN, 'processed/p147/gmech')
EVD = os.path.join(ROOT, 'experiments/evidence/p147-s0')
SPL = list(XR.SPL)
SEEDS4 = FX.SEEDS16[:4]
LAY = ('C1', 'C2a', 'C2b')
NCL = 870
T0 = time.time()


def log(*a):
    print(f'[p147 gmech {time.time()-T0:.0f}s]', *a, flush=True)


def perm(rep):   # b-probe-curve と同じ並べ替え (入れ子の間引きを同じにする)
    cl = sorted(set(FX.h_cluster().dropna()))
    assert len(cl) == NCL, len(cl)
    sd = int.from_bytes(hashlib.sha256(f'bcurve-rep{rep}'.encode()).digest()[:8], 'big')
    return list(np.array(cl)[np.random.default_rng(sd).permutation(NCL)])


_WIN = {}


def win(lane):
    if lane not in _WIN:
        Wd = pd.read_parquet(os.path.join(XR.E1W_R, f'{lane}_w.parquet'))
        Wd['molecule_id'] = Wd.molecule_id.astype(str)
        ok = Wd.e1_raw.notna()
        nw = Wd[ok].groupby('molecule_id').size()
        rk = Wd.groupby('molecule_id').e1_raw.rank(ascending=False, method='min')   # δ の表の窓の行の中の順位 (1 = 最上)
        Wd['q'] = np.where(ok, rk / Wd.molecule_id.map(nw).fillna(1).values, np.nan)
        assert (Wd.q[ok] > 0).all() and (Wd.q[ok] <= 1).all() and Wd.q[~ok].isna().all()
        assert (Wd.e1_rank.notna() == ok).all(), (lane, '順位と点の欠けが揃わない')
        _WIN[lane] = Wd
    return _WIN[lane]


def attach_rows(T):
    out = np.full(len(T), np.nan)
    ln = np.where(T.kind.values == 'np', 'ev1', T.lane.values.astype(object))
    for l in sorted(set(ln)):
        m = ln == l
        Wd = win(l)
        ix = pd.Series(np.arange(len(Wd)), index=pd.MultiIndex.from_arrays([Wd.molecule_id.values, Wd.key.values]))
        assert ix.index.is_unique, l
        j = ix.reindex(pd.MultiIndex.from_arrays([T.molecule_id.astype(str).values[m], T.key.values[m]])).values
        assert not np.isnan(j).any(), (l, '窓に無い学習の行', int(np.isnan(j).sum()))
        out[m] = Wd.q.values[j.astype(int)]
    return out


_EV1 = {}


def ev1_frame(feats):
    if 'F' not in _EV1:
        F = pd.read_parquet(os.path.join(FX.F4.FEAT, 'ev1.parquet'), columns=['molecule_id', 'key'] + feats)
        F['molecule_id'] = F.molecule_id.astype(str)
        Wd = win('ev1')
        assert len(F) == len(Wd) and (F.molecule_id.values == Wd.molecule_id.values).all() and (F.key.values == Wd.key.values).all()
        F['stk'] = Wd.q.values
        _EV1['F'] = F
    return _EV1['F']


def stage_arms(rep, fracs):
    feats, mv = FA.feats_mono()
    assert len(feats) == 155 and 'stk' not in feats
    fa, ma = list(feats) + ['stk'], list(mv) + [0]
    F = ev1_frame(list(feats))
    P = perm(rep)
    hc = FX.h_cluster()
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            T, C, inf = FX.build_T(nm)
            FX.seal_check(T, C, nm)
            T = T.assign(stk=attach_rows(T))
            hk = (T.kind == 'H').values
            assert np.isfinite(T.stk.values[hk]).mean() > 0.3 and float(np.nanstd(T.stk.values)) > 0
            cl = T.molecule_id.astype(str).map(hc)
            assert cl[hk].notna().all()
            for fr in fracs:
                fn = os.path.join(OUT, f'rep{rep}' if fr < 1 else 'full', f'f{fr}', f'{nm}.pkl')
                if os.path.exists(fn):
                    continue
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                keep = set(P[:int(round(fr * NCL))]) if fr < 1 else set(P)
                Ts = T[~hk | cl.isin(keep).values].reset_index(drop=True)
                t, nb = {}, []
                for k in range(5):
                    b = FA.train(Ts[Ts.f != k], fa, ma, 7, None, t, V=Ts[Ts.f == k])
                    nb.append(int(b.best_iteration))
                n = max(1, int(np.median(nb)))
                pred, gain = {'ev1': {}}, []
                for sd in SEEDS4:
                    b = FA.train(Ts, fa, ma, sd, n, t)
                    assert b.current_iteration() == n
                    g = b.feature_importance('gain'); gain.append(float(g[-1] / g.sum()))
                    pred['ev1'][sd] = (b.predict(F[fa]), b.predict(F[fa], raw_score=True))
                o = dict(pred=pred, seeds=SEEDS4, n_trees=n, n_trees_by_fold=nb, gain_share_stk=float(np.mean(gain)),
                         n_h_q_by_layer=Ts[Ts.kind == 'H'].drop_duplicates('qid').layer.value_counts().to_dict())
                pickle.dump(o, open(fn, 'wb'))
                log(rep, fr, nm, 'trees', n, nb, 'gain', round(o['gain_share_stk'], 4), o['n_h_q_by_layer'])


def stage_score(reps):
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    ss = FX.seal_sets()['near']
    TH = {f'NPX_{r}_h{h}': FX.theta_of(os.path.join(ARMS_R, f'NPX_{r}_h{h}', 'oof.pkl'))['theta_value'] for r in SPL for h in (0, 1)}
    mkl = {c: lay == c for c in LAY}

    def arm_xr(load):
        XRv = {'on': {}, 'off': {}}
        for r in SPL:
            C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
            n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
            rr = {h: FX.agg_arm(f'NPX_{r}_h{h}', TH[f'NPX_{r}_h{h}'], ke, n=4, pr=load(f'NPX_{r}_h{h}')) for h in (0, 1)}
            for v in ('on', 'off'):
                XRv[v][r], _, _ = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        return XRv, {v: np.mean([XRv[v][r] for r in SPL], 0) for v in XRv}

    def base_full(nm):
        b = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb'))
        sd = b['seeds'][:4]
        assert list(sd) == SEEDS4
        return dict(pred={'ev1': {s: b['pred']['ev1'][s] for s in sd}}, seeds=sd, n_trees=b['n_trees'])

    def ld(d):
        return lambda nm: pickle.load(open(os.path.join(d, f'{nm}.pkl'), 'rb'))

    res = dict(prop='PROP-147', id='p147-s0 G-mech (a)', stk='e1_raw の窓の中の順位の分位 q = δ の表の窓の行の中の e1_raw の順位 (降順、min) / その行の数 (窓の外は欠け)',
               theta='基準 NPX@R の H の OOF の規則の θ に固定 (b-probe-curve と同じ)', seeds=SEEDS4, points={})
    pts = [(1.0, None)] + [(fr, rp) for fr in (0.25, 0.5) for rp in reps]
    for fr, rp in pts:
        if fr == 1.0:
            xb_, xs_ = arm_xr(base_full), arm_xr(ld(os.path.join(OUT, 'full', 'f1.0')))
        else:
            xb_ = arm_xr(ld(os.path.join(BC, 'all', f'rep{rp}', f'f{fr}')))
            xs_ = arm_xr(ld(os.path.join(OUT, f'rep{rp}', f'f{fr}')))
        (XRb, XBb), (XRs, XBs) = xb_, xs_
        d = {v: S2.pair_read(E, XBs[v], XBb[v], cells, lay, XRs[v], XRb[v], TAU) for v in ('on', 'off')}
        nt = [ld(os.path.join(OUT, 'full' if fr == 1.0 else f'rep{rp}', f'f{fr}'))(f'NPX_{r}_h{h}')['n_trees'] for r in SPL for h in (0, 1)]
        res['points'][f'{fr}|r{rp}'] = dict(frac=fr, rep=rp, n_trees_stack=nt, d=d,
                                            lv_stack={v: FX.lvx(XBs[v], mkl) for v in XBs}, lv_base={v: FX.lvx(XBb[v], mkl) for v in XBb})
        log(fr, rp, {v: {c: round(d[v][c]['pt'], 4) for c in ('C1', 'C2a', 'C2b', 'D_EV1x')} for v in d})
    # ρ (rule.json G-mech の式): log2(量) に対する C2b の差 (rep の平均) の直線 → 6x へ外挿
    out = {}
    for v in ('on', 'off'):
        xs, ys = [], []
        for fr in (0.25, 0.5, 1.0):
            vals = [p['d'][v]['C2b']['pt'] for p in res['points'].values() if p['frac'] == fr]
            xs.append(np.log2(fr)); ys.append(float(np.mean(vals)))
        a, b0 = np.polyfit(xs, ys, 1)
        d1 = ys[-1]; d6 = float(a * np.log2(1426 / 236) + b0)
        rho = 0.0 if d1 >= 0 else float(np.clip(d6 / d1, 0, 1))
        out[v] = dict(c2b_diff_by_frac=dict(zip(['0.25', '0.5', '1'], ys)), slope_per_log2=float(a), c2b_diff_6x=d6,
                      change_quarter_to_1x=float(ys[-1] - ys[0]), rho=rho,
                      c2a_diff_by_frac={str(fr): float(np.mean([p['d'][v]['C2a']['pt'] for p in res['points'].values() if p['frac'] == fr])) for fr in (0.25, 0.5, 1.0)},
                      D_by_frac={str(fr): float(np.mean([p['d'][v]['D_EV1x']['pt'] for p in res['points'].values() if p['frac'] == fr])) for fr in (0.25, 0.5, 1.0)})
    res['rho'] = out
    res['line_a'] = dict(rule='1/4 -> 1x の C2b の差の変化の点 <= 0 なら段 2 の見込みを下げ承認メモで諮り直す (守りつきで読む)',
                         value=out['on']['change_quarter_to_1x'], hit=bool(out['on']['change_quarter_to_1x'] <= 0))
    os.makedirs(EVD, exist_ok=True)
    json.dump(res, open(os.path.join(EVD, 'gmech_a.json'), 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('rho', out, res['line_a'])


def stage_auc(lanes):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    TT = pd.read_parquet(os.path.join(FX.P133, 'train.parquet'), columns=['molecule_id', 'qid', 'kind', 'lane', 'layer', 'cluster'])
    H = TT[TT.kind == 'H'].drop_duplicates('molecule_id')
    rows = []
    for l in lanes:
        Wd = win(l)
        g = Wd.groupby('molecule_id')
        sr = Wd.sort_values(['molecule_id', 'e1_raw'], ascending=[True, False])
        top = sr.groupby('molecule_id').e1_raw.apply(lambda s: s.dropna().values[:2])
        D = pd.DataFrame(dict(mx=g.e1_raw.max(), nwin=g.e1_raw.count(), frac_out=g.e1_raw.apply(lambda s: float(s.isna().mean()))))
        D['gap12'] = top.map(lambda a: float(a[0] - a[1]) if len(a) >= 2 else np.nan)
        D = D.reset_index()
        if l == 'h':
            D = D.merge(H[['molecule_id', 'layer']].assign(molecule_id=H.molecule_id.astype(str)), on='molecule_id', how='inner')
        rows.append(D.assign(lane=l))
    D = pd.concat(rows, ignore_index=True)
    D = D[D.layer.isin(['C2a', 'C2b'])].reset_index(drop=True)
    assert len(D) > 500, len(D)
    y = (D.layer == 'C2b').values.astype(int)
    hc = FX.h_cluster()
    D['cluster'] = D.molecule_id.map(hc)
    assert D.cluster.notna().all(), ('塊の無い分子', int(D.cluster.isna().sum()))
    fo = D.cluster.astype(str).map(lambda c: int(hashlib.sha256(f'p147gm|{c}'.encode()).hexdigest()[:8], 16) % 5).values
    X = D[['mx', 'gap12', 'nwin', 'frac_out']].values
    p = np.full(len(D), np.nan)
    for k in range(5):
        m = lgb.LGBMClassifier(verbose=-1, n_jobs=int(os.environ.get('CASMI_MAX_WORKERS', 4)), random_state=0).fit(X[fo != k], y[fo != k])
        p[fo == k] = m.predict_proba(X[fo == k])[:, 1]
    auc = float(roc_auc_score(y, p))
    single = {c: float(roc_auc_score(y, np.nan_to_num(D[c].values, nan=-99))) for c in ('mx', 'gap12', 'nwin', 'frac_out')}
    res = dict(prop='PROP-147', id='p147-s0 G-mech (b)', lanes=lanes, n_mol=int(len(D)), n_c2a=int((y == 0).sum()), n_c2b=int(y.sum()),
               folds='sha256(p147gm|cluster) % 5 (分子の塊の単位)', auc_cv=auc, auc_single=single,
               desc=D.groupby('layer')[['mx', 'gap12', 'nwin', 'frac_out']].median().to_dict(),
               line='AUC < 0.6 なら段 2 の見込みを下げ承認メモで諮り直す', hit=bool(auc < 0.6))
    os.makedirs(EVD, exist_ok=True)
    json.dump(res, open(os.path.join(EVD, 'gmech_b.json' if lanes == ['h'] else 'gmech_b_hx.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    log(res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--reps', default='0,1,2')
    ap.add_argument('--frac', default='0.25,0.5')
    ap.add_argument('--lanes', default='h')
    a = ap.parse_args()
    if a.stage == 'arms':
        stage_arms(a.rep, [float(x) for x in a.frac.split(',')])
    elif a.stage == 'score':
        stage_score([int(x) for x in a.reps.split(',')])
    else:
        stage_auc(a.lanes.split(','))
