"""PROP-145 gate 0 (p145-g0): 読みの線は experiments/evidence/p145-g0/rule.json に値の前に固定 (commit fd83ef4d)。
土台と stack の腕は c1104-e1stack-r-g0 (scripts/chk1113/e1stack_r_g0.py) のまま。
  --stage pop   : G1 の対照の腕 (C の 155 列 + pop 1 列) を腕 nan と同じ器で 10 本 × 4 seed → data/processed/p145/pop/<NPX_*>/pred.pkl
  --stage win   : G3 の窓の点。(a) mm2a_0〜2・mb32・e180_400 の R_m の窓の特徴に ranker_s (b) e180_400 の R_s の窓 (ident_s_fwd) に ranker_s
                  → data/processed/p145/win/<name>_w.parquet (feat_r の行の順)
  --stage refit : stack の腕 nan の seed 7 を info.json の木の数で学び直し、booster を保存 (pred.pkl の seed 7 との一致を記録)
  --stage score : G1・G2・G3 → experiments/evidence/p145-g0/g0.json
usage: P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p145/g0.py --stage ...
"""
import argparse, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ('scripts/chk1113', 'scripts/p136', 'scripts/p134', 'scripts'):
    sys.path.insert(0, os.path.join(ROOT, p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import e1stack_r_g0 as G  # noqa: E402  (土台・窓・stack の腕の器)

XR, FX, GD, S2, FA = G.XR, G.FX, G.GD, G.S2, G.FA
OUT = os.path.join(XR.MAIN, 'processed/p145')
EVD = os.path.join(ROOT, 'experiments/evidence/p145-g0')
STK = os.path.join(G.OUTD, 'nan')
SPL, SEEDS4, LAY = G.SPL, G.SEEDS4, G.LAY
B1, B2 = 3.75, 6.03
G3A = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400']
T0 = time.time()


def log(*a):
    print(f'[p145 g0 {time.time()-T0:.0f}s]', *a, flush=True)


def arms():
    return [f'NPX_{r}_h{h}' for r in SPL for h in (0, 1)]


_FEAT = {}


def feat(l, cols=('molecule_id', 'key', 'y', 'pop')):
    if l not in _FEAT:
        F = pd.read_parquet(os.path.join(G.FEAT_R, f'{l}.parquet'), columns=list(cols))
        F['molecule_id'] = F.molecule_id.astype(str)
        _FEAT[l] = F
    return _FEAT[l]


def attach_pop(T):
    out = np.full(len(T), np.nan)
    ln = np.where(T.kind.values == 'np', 'ev1', T.lane.values.astype(object))
    for l in sorted(set(ln)):
        m = ln == l
        F = feat(l)
        ix = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_arrays([F.molecule_id.values, F.key.values]))
        assert ix.index.is_unique, l
        j = ix.reindex(pd.MultiIndex.from_arrays([T.molecule_id.astype(str).values[m], T.key.values[m]])).values
        assert not np.isnan(j).any(), (l, 'feat_r に無い学習の行', int(np.isnan(j).sum()))
        out[m] = F['pop'].values[j.astype(int)]
    return out


# ------------------------------------------------------------------ G1 の対照の腕 (pop 1 列)
def stage_pop():
    feats, mv = FA.feats_mono()
    assert len(feats) == 155 and 'pop' not in feats and 'stk' not in feats
    fa, ma = feats + ['stk'], list(mv) + [0]
    base = FA.lane_frames(feats)
    FL = {}
    for l, F in base.items():
        P = feat(l)
        assert len(P) == len(F)
        FL[l] = F.assign(stk=P['pop'].values.astype(float))
    for nm in arms():
        AD = os.path.join(OUT, 'pop', nm)
        if os.path.exists(os.path.join(AD, 'pred.pkl')):
            log(nm, '済み'); continue
        os.makedirs(AD, exist_ok=True)
        T, C, inf = FX.build_T(nm)
        FX.seal_check(T, C, nm)
        T = T.assign(stk=attach_pop(T))
        assert T.stk.notna().mean() > 0.5 and float(np.nanstd(T.stk.values)) > 0, ('pop が欠け過ぎ', float(T.stk.notna().mean()))
        t = dict(inf.get('t_layer', {}))
        nb = []
        for k in range(5):
            b = FA.train(T[T.f != k], fa, ma, 7, None, t, V=T[T.f == k]); nb.append(int(b.best_iteration))
        n = max(1, int(np.median(nb)))
        pred = {l: {} for l in FA.LANES}; gain = []
        for sd in SEEDS4:
            b = FA.train(T, fa, ma, sd, n, t)
            assert b.current_iteration() == n
            g = b.feature_importance('gain'); gain.append(float(g[-1] / g.sum()))
            for l, F in FL.items():
                pred[l][sd] = (b.predict(F[fa]), b.predict(F[fa], raw_score=True))
        pickle.dump(dict(pred=pred, seeds=SEEDS4, n_trees=n), open(os.path.join(AD, 'pred.pkl'), 'wb'))
        info = dict(n_trees=n, n_trees_by_fold=nb, gain_share_pop=float(np.mean(gain)), pop_present_T=float(T.stk.notna().mean()))
        json.dump(info, open(os.path.join(AD, 'info.json'), 'w'), indent=1)
        log('pop', nm, info)


# ------------------------------------------------------------------ G3 の窓
def stage_win():
    import e1_up1 as E
    import e1_up1_m as M1
    import p111_score as SC
    pop = SC.pop_v1()
    os.makedirs(os.path.join(OUT, 'win'), exist_ok=True)
    rk_s = M1.ranker(M1.RK_S)
    jobs = [(l, f'{l}_up1_e1w', f'{l}_rs') for l in G3A] + [('e180_400', 'e180_400_ident_s_fwd', 'e180_400_sfull')]
    res = {}
    for l, d, name in jobs:
        out = os.path.join(OUT, 'win', f'{name}_w.parquet')
        if os.path.exists(out):
            log(name, '済み'); continue
        T = E.feat(l, False)
        F = feat(l)
        assert len(T) == len(F) and (T.molecule_id.values == F.molecule_id.values).all() and (T.key.values == F.key.values).all(), (l, '行の順')
        R, cols, metas = M1.recs(d)
        if name.endswith('_sfull'):
            assert all(m.get('ident') for m in metas), d
        O, ws = E.window_w(T, R, cols, lambda m, M: M1.predict(M, cols, rk_s), pop)
        assert O.e1_raw.notna().any(), (name, '点が全欠け')
        O.to_parquet(out, index=False)
        res[name] = dict(rows=int(len(O)), present=float(O.e1_raw.notna().mean()), mols=int(O[O.e1_raw.notna()].molecule_id.nunique()))
        log('win', name, res[name])
    json.dump(res, open(os.path.join(OUT, 'win', 'info.json'), 'w'), indent=1)


# ------------------------------------------------------------------ stack の seed 7 の学び直し
def stage_refit():
    feats, mv = FA.feats_mono()
    fa, ma = feats + ['stk'], list(mv) + [0]
    os.makedirs(os.path.join(OUT, 'refit'), exist_ok=True)
    base = FA.lane_frames(feats); LS = G.lane_stk('nan')
    rep = {}
    for nm in arms():
        mf = os.path.join(OUT, 'refit', f'{nm}_s7.txt')
        if os.path.exists(mf):
            continue
        n = json.load(open(os.path.join(STK, nm, 'info.json')))['n_trees']
        T, C, inf = FX.build_T(nm); FX.seal_check(T, C, nm)
        T = T.assign(stk=G.attach_rows(T, 'nan'))
        b = FA.train(T, fa, ma, 7, n, dict(inf.get('t_layer', {})))
        b.save_model(mf)
        ps = pickle.load(open(os.path.join(STK, nm, 'pred.pkl'), 'rb'))
        dmax = {l: float(np.max(np.abs(b.predict(F.assign(stk=LS[l])[fa]) - ps['pred'][l][7][0]))) for l, F in base.items()}
        rep[nm] = dict(n_trees=n, maxabs_vs_pred_s7=dmax)
        log('refit', nm, n, max(dmax.values()))
    json.dump(rep, open(os.path.join(OUT, 'refit', 'identity.json'), 'w'), indent=1)


# ------------------------------------------------------------------ score
def truth_pop(lane, mids):
    F = feat(lane)
    t = F[F.y.astype(bool)].groupby('molecule_id')['pop'].max()
    return t.reindex(mids).values


def band_of(p):
    return np.where(np.isnan(p), 'na', np.where(p <= B1, 'low', np.where(p <= B2, 'mid', 'high')))


def ev1_arrays(pdir):
    """腕の pred.pkl の置き場 → 守りつき・なしの分子ごとの RR (5 割り × 2 半分の交差、4 seed)、割りごと"""
    E, ke, mk = FX.frame()
    ss = FX.seal_sets()['near']
    XRv = {'on': {}, 'off': {}}; REC = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            pr = pickle.load(open(os.path.join(pdir, nm, 'pred.pkl'), 'rb'))
            assert pr['seeds'][:4] == SEEDS4
            rr[h] = FX.agg_arm(nm, TH[nm], ke, n=4, pr=pr)
        for g in ('on', 'off'):
            XRv[g][r], u0, u1 = FX.combine(E, rr[0][g], rr[1][g], C0, C1_, n0, n1)
        REC[r] = ({hh: dict(fire=rr[hh]['fire'], p0=rr[hh]['p0'], on=rr[hh]['on'], off=rr[hh]['off']) for hh in (0, 1)}, u0, u1)
    XB = {g: np.mean([XRv[g][r] for r in SPL], 0) for g in XRv}
    return XB, XRv, REC


def band_table(E, xa, xb, band, nwin):
    lay = E.layer.values
    out = {}
    for c in LAY:
        for bd in ('low', 'mid', 'high', 'na'):
            m = (lay == c) & (band == bd)
            if m.sum() < 5:
                continue
            d = xa[m] - xb[m]
            out[f'{c}|{bd}'] = dict(n=int(m.sum()), d=round(float(d.mean()), 5), se=round(float(d.std(ddof=1) / np.sqrt(m.sum())), 5),
                                    base=round(float(xb[m].mean()), 4), win_rows_med=float(np.median(nwin[m])))
    return out


def g2_static():
    nbf = os.path.join(XR.MAIN, 'processed/kaggle_push/casmi26-p136d-src/casmi26-p136d.ipynb')
    nb = json.load(open(nbf))
    s = ''.join(nb['cells'][17]['source'])
    i_cap, i_pp = s.find('_e1r125 = list(scs)'), s.find('if POOLPOP_MU > 0 and len(scs) > 1')
    a = 0 <= i_cap < i_pp and s.count('_e1r125 = [_e1r125[i] for i in o_]') >= 1 and 'E1RAW125[str(mid)] = (list(smis), _e1r125)' in s
    s50 = ''.join(nb['cells'][50]['source'])
    import inspect
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import c125.feat as CF
    src_l = inspect.getsource(CF.e1_long)
    b = '_CF125.e1_long(E1RAW125' in s50 and "float(z), i + 1" in src_l
    import e1_up1 as E
    src_w = inspect.getsource(E.window)
    c = 'float(s[j]), i + 1' in src_w and 'order_list(s,' in src_w
    bad = ('pop', 'pcl', 'tier', 'sid', 'pmid')
    rks = {}
    for k in 'ms':
        f = pickle.load(open(os.path.join(XR.MAIN, f'processed/p136/ranker/ranker_{k}.pkl'), 'rb'))['features']
        rks[k] = [x for x in f if any(t in x.lower() for t in bad)]
    d = not rks['m'] and not rks['s']
    return dict(a_nb_cell17_capture_before_poolpop=a, b_c125_e1_long_raw=b, c_window_raw_and_rank_after=c,
                d_ranker_no_pop_cols=d, ranker_pop_like_cols=rks, nb=os.path.relpath(nbf, XR.MAIN), passed=bool(a and b and c))


def g2_desc():
    F = feat('ev1'); W = G.win('ev1')
    D = pd.DataFrame(dict(m=F.molecule_id.values, pop=F['pop'].values, raw=W.e1_raw.values, rank=W.e1_rank.values)).dropna(subset=['raw'])
    rho = []
    for _, g in D.groupby('m'):
        g = g.dropna(subset=['pop'])
        if len(g) >= 5 and g.raw.nunique() > 1 and g['pop'].nunique() > 1:
            rho.append(g.raw.rank().corr(g['pop'].rank()))
    top_raw = D.loc[D.groupby('m').raw.idxmax()].set_index('m')['rank']
    return dict(spearman_raw_pop_within_mol_median=round(float(np.median(rho)), 4), n_mol=len(rho),
                frac_mol_rawmax_not_rank1=round(float((top_raw != 1).mean()), 4))


def g3a():
    import lightgbm as lgb
    feats, _ = FA.feats_mono(); fa = feats + ['stk']
    base = FA.lane_frames(feats)
    S2.set_partner(G.E1W_R)
    rng = np.random.default_rng(145)
    out, pooled = {}, {'on': [], 'off': []}
    BST = {nm: lgb.Booster(model_file=os.path.join(OUT, 'refit', f'{nm}_s7.txt')) for nm in arms()}
    for l, sname in [(l, f'{l}_rs') for l in G3A] + [('e180_400', 'e180_400_sfull')]:
        Wm = G.win(l); Ws = pd.read_parquet(os.path.join(OUT, 'win', f'{sname}_w.parquet'))
        assert (Wm.key.values == Ws.key.values).all()
        both = Wm.e1_raw.notna().values & Ws.e1_raw.notna().values
        a, b = Wm.e1_raw.values[both], Ws.e1_raw.values[both]
        mid = Wm.molecule_id.astype(str).values
        F = feat(l); y = F.y.values.astype(bool)
        rho = pd.DataFrame(dict(m=mid[both], a=a, b=b)).groupby('m').apply(lambda g: g.a.rank().corr(g.b.rank()) if len(g) >= 3 else np.nan).dropna()
        t1 = lambda W: pd.DataFrame(dict(m=mid, k=Wm.key.values, s=W.e1_raw.values)).dropna().sort_values(['m', 's'], ascending=[True, False]).groupby('m').k.first()
        tm, ts = t1(Wm), t1(Ws)
        rec = dict(present_m=round(float(Wm.e1_raw.notna().mean()), 4), present_s=round(float(Ws.e1_raw.notna().mean()), 4),
                   present_agree=round(float((Wm.e1_raw.notna() == Ws.e1_raw.notna()).mean()), 4),
                   smd=round(float((b.mean() - a.mean()) / a.std()), 4), q_m=[round(float(x), 3) for x in np.quantile(a, [.1, .5, .9])],
                   q_s=[round(float(x), 3) for x in np.quantile(b, [.1, .5, .9])], spearman_within_mol_median=round(float(rho.median()), 4),
                   top1_same=round(float((tm == ts.reindex(tm.index)).mean()), 4))
        yb = y[both]
        if yb.any():
            rec['truth_mean_m'], rec['truth_mean_s'] = round(float(a[yb].mean()), 3), round(float(b[yb].mean()), 3)
            rec['nontruth_mean_m'], rec['nontruth_mean_s'] = round(float(a[~yb].mean()), 3), round(float(b[~yb].mean()), 3)
        # C の影響: stk = s の点 vs m の点、守りの相手は両方 R_m
        ke = sorted(set(FX.fe_lane(l).molecule_id))
        dd = {'on': [], 'off': []}; fire = []
        for nm, bst in BST.items():
            Fm = base[l].assign(stk=Wm.e1_raw.values.astype(float)); Fs = base[l].assign(stk=Ws.e1_raw.values.astype(float))
            pm = dict(seeds=[7], n_trees=None, pred={l: {7: (bst.predict(Fm[fa]), bst.predict(Fm[fa], raw_score=True))}})
            ps = dict(seeds=[7], n_trees=None, pred={l: {7: (bst.predict(Fs[fa]), bst.predict(Fs[fa], raw_score=True))}})
            am = FX.agg_arm(nm, TH[nm], ke, n=1, lane=l, pr=pm); as_ = FX.agg_arm(nm, TH[nm], ke, n=1, lane=l, pr=ps)
            for g in ('on', 'off'):
                dd[g].append(np.asarray(as_[g]) - np.asarray(am[g]))
            fire.append((float(np.mean(am['fire'])), float(np.mean(as_['fire']))))
        for g in ('on', 'off'):
            v = np.mean(dd[g], 0)
            bs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
            rec[f'd_{g}'] = dict(n_mol=len(v), pt=round(float(v.mean()), 5), ci95=[round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
                                 n_up=int((v > 1e-9).sum()), n_down=int((v < -1e-9).sum()))
            if l.startswith('mm2a') and sname.endswith('_rs'):
                pooled[g].append(v)
        rec['fire_m_s'] = [round(float(np.mean([f[0] for f in fire])), 4), round(float(np.mean([f[1] for f in fire])), 4)]
        if l.startswith('mm2a') and sname.endswith('_rs'):
            pooled.setdefault('a', []).append(a); pooled.setdefault('b', []).append(b)
        out[sname] = rec
        log('G3', sname, {k: v for k, v in rec.items() if k in ('smd', 'top1_same', 'd_on', 'd_off')})
    a, b = np.concatenate(pooled['a']), np.concatenate(pooled['b'])
    mm = dict(smd=round(float((b.mean() - a.mean()) / a.std()), 4))
    for g in ('on', 'off'):
        v = np.concatenate(pooled[g]); bs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
        mm[f'd_{g}'] = dict(n_mol=len(v), pt=round(float(v.mean()), 5), ci95=[round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)])
    out['mm2a_pooled'] = mm
    return out


TH = {}


def stage_score():
    pj = os.path.join(EVD, 'g0.json')
    assert not os.path.exists(pj), pj
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    S2.set_partner(G.E1W_R)   # θ は守りの相手の窓に依る (e1stack_r_g0.stage_score と同じ順)
    for nm in arms():
        th = FX.theta_of(os.path.join(G.ARMS_R, nm, 'oof.pkl'))
        assert abs(th['theta_value'] - S34['theta'][nm]['R']['value']) < 1e-3, nm
        TH[nm] = th['theta_value']
    S2.set_partner(G.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    mids = E.molecule_id.astype(str).values
    tp = truth_pop('ev1', mids); band = band_of(tp)
    W = G.win('ev1'); nwin = pd.Series(W.e1_raw.notna().values, index=W.molecule_id.astype(str).values).groupby(level=0).sum().reindex(mids).fillna(0).values
    Bb, XRb, RECb = ev1_arrays(G.ARMS_R)
    Bs, XRs, RECs = ev1_arrays(STK)
    Bp, XRp, RECp = ev1_arrays(os.path.join(OUT, 'pop'))
    e1ok = S2.partner_top1_correct(ke)
    rd = dict(stack=S2.pair_read(E, Bs['on'], Bb['on'], cells, lay, XRs['on'], XRb['on'], TAU),
              pop=S2.pair_read(E, Bp['on'], Bb['on'], cells, lay, XRp['on'], XRb['on'], TAU),
              pop_off=S2.pair_read(E, Bp['off'], Bb['off'], cells, lay, XRp['off'], XRb['off'], TAU),
              stack_minus_pop=S2.pair_read(E, Bs['on'], Bp['on'], cells, lay, XRs['on'], XRp['on'], TAU))
    short = lambda x: {c: (x[c]['pt'], x[c]['lo'], x[c]['hi']) for c in ('np', 'C1', 'C2a', 'C2b', 'D_EV1x')}
    bands = dict(stack_on=band_table(E, Bs['on'], Bb['on'], band, nwin), stack_off=band_table(E, Bs['off'], Bb['off'], band, nwin),
                 pop_on=band_table(E, Bp['on'], Bb['on'], band, nwin))
    band_n = {c: {bd: int(((lay == c) & (band == bd)).sum()) for bd in ('low', 'mid', 'high', 'na')} for c in LAY}
    pinfo = [json.load(open(os.path.join(OUT, 'pop', nm, 'info.json'))) for nm in arms()]
    g1 = dict(reads={k: short(v) for k, v in rd.items()}, reads_full=rd, bands=bands, band_n=band_n,
              guard_counts=dict(base=S2.guard_rec(RECb, lay, e1ok), stack=S2.guard_rec(RECs, lay, e1ok), pop=S2.guard_rec(RECp, lay, e1ok)),
              pop_fit=dict(n_trees={nm: p['n_trees'] for nm, p in zip(arms(), pinfo)}, gain_share_pop_mean=float(np.mean([p['gain_share_pop'] for p in pinfo]))))
    sD, pD = rd['stack']['D_EV1x']['pt'], rd['pop']['D_EV1x']['pt']
    low = bands['stack_on'].get('C2a|low', {}).get('d', np.nan)
    L1 = bool(pD >= 0.5 * sD); L2 = bool(low <= 0.005)
    g1.update(L1_copy=L1, L2_low_zero=L2, ratio_pop_over_stack=round(pD / sD, 3) if sD else None)
    log('G1', g1['reads'], 'C2a low', low, 'L1', L1, 'L2', L2)
    g2 = dict(static=g2_static(), desc=g2_desc())
    log('G2', g2)
    g3 = g3a()
    mm = g3['mm2a_pooled']
    blk = mm['d_on']['pt'] <= -0.010
    fix = abs(mm['smd']) >= 0.2 or abs(mm['d_on']['pt']) >= 0.005
    g3.update(block=bool(blk), needs_fix=bool(fix))
    go = (not L1) and (not L2) and g2['static']['passed'] and not blk
    rule = json.load(open(os.path.join(EVD, 'rule.json')))
    idn = json.load(open(os.path.join(OUT, 'refit', 'identity.json')))
    rep = dict(id='p145-g0', prop='PROP-145', rule_file='experiments/evidence/p145-g0/rule.json', seeds=SEEDS4, pythonhashseed=os.environ.get('PYTHONHASHSEED'),
               G1=g1, G2=g2, G3=g3, refit_identity_maxabs=max(max(v['maxabs_vs_pred_s7'].values()) for v in idn.values()),
               verdict_key='go' if go else 'no_go', verdict=rule['verdict']['go' if go else 'no_go'], secs=round(time.time() - T0, 1))
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('verdict', rep['verdict_key'], 'G3', mm, 'block', blk, 'fix', fix)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['pop', 'win', 'refit', 'score'])
    a = ap.parse_args()
    dict(pop=stage_pop, win=stage_win, refit=stage_refit, score=stage_score)[a.stage]()
