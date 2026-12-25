"""PROP-145 知名度の筋の 2 検査 (p145-pop)。読みは experiments/evidence/p145-pop/rule.json に値の前に固定 (commit 7beb5d51)。
土台・器は p145-g0 (scripts/p145/g0.py) と c1104-e1stack-r-g0 のまま。
  --stage dist           : 検査 (1) 評価の組ごとの正解の知名度の分布 → evidence p145-pop/dist.json
  --stage fit --arm A    : A = mono|clip の C (10 本 × 4 seed) → data/processed/p145/s2/<A>/<NPX_*>/pred.pkl
  --stage oof --arm A    : A = pop|mono|clip|base4 の H の OOF (先頭 4 seed × 5 割り)。base4 は土台の oof.pkl の先頭 4 seed の写し
  --stage off            : 足し算の腕 (raw + w·pop0) の pred.pkl・oof.pkl
  --stage score          : 検査 (2) → evidence p145-pop/arms.json
usage: P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p145/pop.py --stage ...
"""
import argparse, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import g0 as G0  # noqa: E402  (sys.path に chk1113・p136・p134 を足す)

G, XR, FX, S2, FA = G0.G, G0.XR, G0.FX, G0.S2, G0.FA
OUT = os.path.join(G0.OUT, 's2')
EVD = os.path.join(ROOT, 'experiments/evidence/p145-pop')
SEEDS4, SPL, LAY = G0.SEEDS4, G0.SPL, G0.LAY
CLIP = 6.03
ARMS = ('pop', 'mono', 'clip', 'off')
PANELS = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400']
T0 = time.time()


def log(*a):
    print(f'[p145 pop {time.time()-T0:.0f}s]', *a, flush=True)


def tf(arm, v):
    v = np.asarray(v, float)
    return np.minimum(v, CLIP) if arm == 'clip' else v


def pred_dir(arm):
    return dict(base=G.ARMS_R, pop=os.path.join(G0.OUT, 'pop')).get(arm, os.path.join(OUT, arm))


def oof_path(arm, nm):
    d = dict(base8=G.ARMS_R).get(arm, os.path.join(OUT, f'oof_{arm}'))
    return os.path.join(d, nm, 'oof.pkl')


def arm_T(arm, nm):
    T, C, inf = FX.build_T(nm)
    FX.seal_check(T, C, nm)
    T = T.assign(stk=tf(arm, G0.attach_pop(T)))
    assert T.stk.notna().mean() > 0.5 and float(np.nanstd(T.stk.values)) > 0
    return T, dict(inf.get('t_layer', {}))


def fa_ma(arm):
    feats, mv = FA.feats_mono()
    assert len(feats) == 155 and 'pop' not in feats
    return feats + ['stk'], list(mv) + [1 if arm == 'mono' else 0]


# ------------------------------------------------------------------ 検査 (1)
def q3(v):
    v = v[~np.isnan(v)]
    return [round(float(x), 3) for x in np.quantile(v, [.25, .5, .75])] if len(v) else None


def lane_ranks(l):
    F = G0.feat(l); W = G.win(l)
    assert len(F) == len(W) and (F.molecule_id.values == W.molecule_id.values).all() and (F.key.values == W.key.values).all(), l
    y = np.asarray(F.y.values, dtype=bool); w = np.asarray(W.e1_raw.notna().values, dtype=bool)
    D = pd.DataFrame(dict(m=F.molecule_id.values, pop=np.asarray(F['pop'].values, dtype=float), y=y, w=w))
    tp = D[D.y].groupby('m')['pop'].max()
    tpr = np.asarray(D.m.map(tp).values, dtype=float)
    D['tp'] = tpr
    gt = np.asarray(D['pop'].values > tpr, dtype=bool)  # nan は比べて False (欠けの候補は数えない)
    D['gt'] = gt
    D['gtw'] = gt & w
    D['yw'] = y & w
    g = D.groupby('m')
    R = pd.DataFrame(dict(tp=tp.reindex(g.size().index).values, has_y=g.y.any(), y_in_w=g.yw.any(),
                          r_all=1 + g.gt.sum(), r_win=1 + g.gtw.sum(), nwin=g.w.sum(),
                          win_pop_med=D[D.w].groupby('m')['pop'].median().reindex(g.size().index)), index=g.size().index)
    R.loc[R.tp.isna(), ['r_all', 'r_win']] = np.nan
    R.loc[~R.y_in_w, 'r_win'] = np.nan
    return R


def summ(R):
    tp = R.tp.values.astype(float)
    bd = G0.band_of(tp)
    ra, rw = R.r_all.values.astype(float), R.r_win.values.astype(float)
    return dict(n_mol=int(len(R)), truth_in_cand=round(float(R.has_y.mean()), 4), truth_in_win=round(float(R.y_in_w.mean()), 4),
                pop_na=round(float(np.isnan(tp[R.has_y.values]).mean()), 4) if R.has_y.any() else None,
                truth_pop_q=q3(tp), band_share={b: round(float((bd == b).mean()), 3) for b in ('low', 'mid', 'high', 'na')},
                rank_all_med=float(np.nanmedian(ra)) if (~np.isnan(ra)).any() else None,
                rank_all_top1=round(float((ra[~np.isnan(ra)] == 1).mean()), 4) if (~np.isnan(ra)).any() else None,
                rank_win_med=float(np.nanmedian(rw)) if (~np.isnan(rw)).any() else None,
                rank_win_top1=round(float((rw[~np.isnan(rw)] == 1).mean()), 4) if (~np.isnan(rw)).any() else None,
                win_pop_med=round(float(np.nanmedian(R.win_pop_med.values.astype(float))), 3))


def stage_dist():
    pj = os.path.join(EVD, 'dist.json')
    assert not os.path.exists(pj), pj
    E, ke, mk = FX.frame()
    cells = FX.s1_cells(E, mk)
    R0 = lane_ranks('ev1'); em = E.molecule_id.astype(str).values
    n_nocand = len(set(em) - set(R0.index))
    assert n_nocand <= 5, ('EV1 の分子が feat_r に無い', n_nocand)   # 候補 0 件の分子 (正解は候補に居ない側に数える)
    Rv = R0.reindex(em)
    Rv['has_y'] = Rv.has_y.fillna(False).astype(bool); Rv['y_in_w'] = Rv.y_in_w.fillna(False).astype(bool)
    out = {}
    for c in ('C1', 'C2a', 'C2b', 'np', 'unused', 'test', 'unused_test', 'np|ref>100', 'np|ref11-100', 'np|ref<=10'):
        if c in cells:
            out[f'EV1.{c}'] = summ(Rv[np.asarray(cells[c][0], bool)])
    mm = [lane_ranks(l) for l in ('mm2a_0', 'mm2a_1', 'mm2a_2')]
    out['MM2-A'] = summ(pd.concat(mm))
    for l in ('mb32', 'e180_400', 'e180_rest1172'):
        out[l] = summ(lane_ranks(l))
    for k, v in out.items():
        log(k, v)
    ref = out['EV1.C2a']
    rd = {}
    for k in ('MM2-A', 'mb32', 'e180_400', 'e180_rest1172', 'EV1.test', 'EV1.unused_test'):
        v = out[k]
        dm = ref['truth_pop_q'][1] - v['truth_pop_q'][1] if v['truth_pop_q'] else None
        dt = (ref['rank_win_top1'] - v['rank_win_top1']) if v['rank_win_top1'] is not None else None
        rd[k] = dict(median_gap_vs_C2a=round(dm, 3) if dm is not None else None, top1_win_gap_vs_C2a=round(dt, 4) if dt is not None else None,
                     less_famous=bool((dm is not None and dm >= 1) or (dt is not None and dt >= 0.10)))
    json.dump(dict(id='p145-pop-dist', prop='PROP-145', rule_file='experiments/evidence/p145-pop/rule.json', panels=out, read=rd, ev1_no_cand=n_nocand,
                   secs=round(time.time() - T0, 1)), open(pj, 'w'), indent=1, ensure_ascii=False)
    log('read', rd)


# ------------------------------------------------------------------ 検査 (2) の学習
def stage_fit(arm):
    assert arm in ('mono', 'clip')
    fa, ma = fa_ma(arm)
    feats = fa[:-1]
    base = FA.lane_frames(feats)
    FL = {}
    for l, F in base.items():
        P = G0.feat(l); assert len(P) == len(F)
        FL[l] = F.assign(stk=tf(arm, P['pop'].values))
    for nm in G0.arms():
        AD = os.path.join(OUT, arm, nm)
        if os.path.exists(os.path.join(AD, 'pred.pkl')):
            log(arm, nm, '済み'); continue
        os.makedirs(AD, exist_ok=True)
        T, t = arm_T(arm, nm)
        nb = [int(FA.train(T[T.f != k], fa, ma, 7, None, t, V=T[T.f == k]).best_iteration) for k in range(5)]
        n = max(1, int(np.median(nb)))
        pred = {l: {} for l in FA.LANES}; gain = []
        for sd in SEEDS4:
            b = FA.train(T, fa, ma, sd, n, t)
            assert b.current_iteration() == n
            g = b.feature_importance('gain'); gain.append(float(g[-1] / g.sum()))
            for l, F in FL.items():
                pred[l][sd] = (b.predict(F[fa]), b.predict(F[fa], raw_score=True))
        pickle.dump(dict(pred=pred, seeds=SEEDS4, n_trees=n), open(os.path.join(AD, 'pred.pkl'), 'wb'))
        info = dict(n_trees=n, n_trees_by_fold=nb, gain_share_stk=float(np.mean(gain)))
        json.dump(info, open(os.path.join(AD, 'info.json'), 'w'), indent=1)
        log('fit', arm, nm, info)


def stage_oof(arm):
    for nm in G0.arms():
        op = oof_path(arm, nm)
        if os.path.exists(op):
            log('oof', arm, nm, '済み'); continue
        os.makedirs(os.path.dirname(op), exist_ok=True)
        if arm == 'base4':
            o = pickle.load(open(oof_path('base8', nm), 'rb'))
            assert all(s in o['oof'] for s in SEEDS4)
            pickle.dump(dict(o, oof={s: o['oof'][s] for s in SEEDS4}), open(op, 'wb'))
            continue
        fa, ma = fa_ma(arm)
        T, t = arm_T(arm, nm)
        hi = np.where(T.kind.values == 'H')[0]
        oof = {}
        for sd in SEEDS4:
            pr_, rw_ = np.full(len(T), np.nan), np.full(len(T), np.nan)
            for k in range(5):
                b = FA.train(T[T.f != k], fa, ma, sd, None, t, V=T[T.f == k])
                ev = np.where(T.f.values == k)[0]
                pr_[ev] = b.predict(T.iloc[ev][fa], num_iteration=b.best_iteration)
                rw_[ev] = b.predict(T.iloc[ev][fa], num_iteration=b.best_iteration, raw_score=True)
            oof[sd] = (pr_[hi], rw_[hi])
        assert all(np.isfinite(v[0]).all() for v in oof.values())
        pickle.dump(dict(oof=oof, qid=T.qid.values[hi], key=T.key.values[hi], molecule_id=T.molecule_id.values[hi]), open(op, 'wb'))
        log('oof', arm, nm)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def stage_off():
    feats, _ = FA.feats_mono()
    base = FA.lane_frames(feats)
    P0 = {}
    for l, F in base.items():
        P = G0.feat(l); assert len(P) == len(F)
        P0[l] = np.nan_to_num(P['pop'].values.astype(float), nan=0.0)
    rep = {}
    for nm in G0.arms():
        AD = os.path.join(OUT, 'off', nm); op = oof_path('off', nm)
        if os.path.exists(os.path.join(AD, 'pred.pkl')):
            log('off', nm, '済み'); continue
        ob, opp = pickle.load(open(oof_path('base4', nm), 'rb')), pickle.load(open(oof_path('pop', nm), 'rb'))
        assert (ob['qid'] == opp['qid']).all() and (ob['key'] == opp['key']).all()
        T, _ = arm_T('pop', nm)
        hi = np.where(T.kind.values == 'H')[0]
        assert (T.qid.values[hi] == ob['qid']).all() and (T.key.values[hi] == ob['key']).all(), (nm, 'OOF と T の行の順')
        pp = T.stk.values[hi]
        dr = np.mean([opp['oof'][s][1] for s in SEEDS4], 0) - np.mean([ob['oof'][s][1] for s in SEEDS4], 0)
        D = pd.DataFrame(dict(q=ob['qid'], p=pp, d=dr)).dropna(subset=['p'])
        D['p'] -= D.groupby('q').p.transform('mean'); D['d'] -= D.groupby('q').d.transform('mean')
        b = float((D.p * D.d).sum() / (D.p ** 2).sum())
        assert np.isfinite(b) and b != 0
        w = 0.5 * b
        p0h = np.nan_to_num(pp, nan=0.0)
        oo = {s: (sig(ob['oof'][s][1] + w * p0h), ob['oof'][s][1] + w * p0h) for s in SEEDS4}
        os.makedirs(os.path.dirname(op), exist_ok=True); os.makedirs(AD, exist_ok=True)
        pickle.dump(dict(ob, oof=oo), open(op, 'wb'))
        pb = pickle.load(open(os.path.join(G.ARMS_R, nm, 'pred.pkl'), 'rb'))
        pred = {l: {s: (sig(pb['pred'][l][s][1] + w * P0[l]), pb['pred'][l][s][1] + w * P0[l]) for s in SEEDS4} for l in FA.LANES}
        # sigmoid(raw) が土台の確率と合うか (binary の C であることの確認)
        err = float(np.max(np.abs(sig(pb['pred']['ev1'][7][1]) - pb['pred']['ev1'][7][0])))
        assert err < 1e-6, ('C の確率が sigmoid(raw) でない', err)
        pickle.dump(dict(pred=pred, seeds=SEEDS4, n_trees=pb['n_trees']), open(os.path.join(AD, 'pred.pkl'), 'wb'))
        rep[nm] = dict(b=round(b, 5), w=round(w, 5), n_rows=int(len(D)))
        log('off', nm, rep[nm])
    if rep:
        json.dump(rep, open(os.path.join(OUT, 'off', 'w.json'), 'w'), indent=1)


# ------------------------------------------------------------------ 検査 (2) の採点
def boot(v, rng):
    bs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return dict(n_mol=int(len(v)), pt=round(float(v.mean()), 5), ci95=[round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)])


def panel_rr(arm, TH):
    """守りの組の分子ごとの RR (守りつき、10 本平均)"""
    out = {}
    for l in PANELS:
        ke = sorted(set(FX.fe_lane(l).molecule_id))
        v = []
        for nm in G0.arms():
            pr = pickle.load(open(os.path.join(pred_dir(arm), nm, 'pred.pkl'), 'rb'))
            v.append(np.asarray(FX.agg_arm(nm, TH[nm], ke, n=4, lane=l, pr=pr)['on']))
        out[l] = np.mean(v, 0)
    return out


def low_D(bt):
    W = G.W
    ds = [(W[c], bt.get(f'{c}|low')) for c in LAY]
    if any(x is None for _, x in ds):
        return None
    return dict(d=round(sum(w * x['d'] for w, x in ds), 5), se=round(float(np.sqrt(sum((w * x['se']) ** 2 for w, x in ds))), 5))


def stage_score():
    pj = os.path.join(EVD, 'arms.json')
    assert not os.path.exists(pj), pj
    rng = np.random.default_rng(1451)
    S2.set_partner(G.E1W_R)    # θ は守りの相手の窓に依る (g0 と同じ順)
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    THs = {}
    for a in ('base8', 'base4') + ARMS:
        THs[a] = {}
        for nm in G0.arms():
            th = FX.theta_of(oof_path(a, nm))
            THs[a][nm] = dict(value=th['theta_value'], sel=th['theta_sel'], fallback=th['theta_fallback'])
    for nm in G0.arms():
        assert abs(THs['base8'][nm]['value'] - S34['theta'][nm]['R']['value']) < 1e-3, nm
    S2.set_partner(G.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    mids = E.molecule_id.astype(str).values
    band = G0.band_of(G0.truth_pop('ev1', mids))
    W = G.win('ev1')
    nwin = pd.Series(W.e1_raw.notna().values, index=W.molecule_id.astype(str).values).groupby(level=0).sum().reindex(mids).fillna(0).values
    e1ok = S2.partner_top1_correct(ke)

    def arrays(arm, tha):
        G0.TH.clear(); G0.TH.update({nm: tha[nm]['value'] for nm in tha})
        return G0.ev1_arrays(pred_dir(arm))

    short = lambda x: {c: (x[c]['pt'], x[c]['lo'], x[c]['hi']) for c in ('np', 'unused', 'test', 'unused_test', 'C1', 'C2a', 'C2b', 'D_EV1x') if c in x}
    Bb, XRb, RECb = arrays('base', THs['base4'])
    Bb8, XRb8, _ = arrays('base', THs['base8'])
    Pb = panel_rr('base', {nm: THs['base4'][nm]['value'] for nm in G0.arms()})
    res = dict(base=dict(theta=THs['base4'], theta8=THs['base8'], guard=S2.guard_rec(RECb, lay, e1ok),
                         base4_minus_base8=short(S2.pair_read(E, Bb['on'], Bb8['on'], cells, lay, XRb['on'], XRb8['on'], TAU)),
                         panels_rr={l: round(float(v.mean()), 4) for l, v in Pb.items()}))
    for a in ARMS:
        Ba, XRa, RECa = arrays(a, THs[a])
        rd = S2.pair_read(E, Ba['on'], Bb['on'], cells, lay, XRa['on'], XRb['on'], TAU)
        rdo = S2.pair_read(E, Ba['off'], Bb['off'], cells, lay, XRa['off'], XRb['off'], TAU)
        bt = G0.band_table(E, Ba['on'], Bb['on'], band, nwin)
        Bf, XRf, _ = arrays(a, THs['base8'])
        rdf = S2.pair_read(E, Bf['on'], Bb8['on'], cells, lay, XRf['on'], XRb8['on'], TAU)
        Pa = panel_rr(a, {nm: THs[a][nm]['value'] for nm in G0.arms()})
        pan = {l: boot(Pa[l] - Pb[l], rng) for l in PANELS}
        pan['MM2-A'] = boot(np.concatenate([Pa[l] - Pb[l] for l in PANELS[:3]]), rng)
        res[a] = dict(theta=THs[a], read=short(rd), read_full=rd, read_off=short(rdo), read_theta_fixed=short(rdf), bands=bt, low_D=low_D(bt),
                      guard=S2.guard_rec(RECa, lay, e1ok), panels=pan)
        log(a, res[a]['read']['D_EV1x'], 'low', res[a]['low_D'], 'MM2-A', pan['MM2-A'], 'θ sel', [THs[a][nm]['sel'] for nm in G0.arms()])
    # LB に推す腕 (rule.json check2.lb_pick)
    ok = []
    for a in ARMS:
        r = res[a]
        if r['read']['D_EV1x'][1] > 0 and r['low_D'] and r['low_D']['d'] >= -0.003 and r['panels']['MM2-A']['ci95'][1] >= 0:
            ok.append(a)
    pick = None
    if ok:
        best = max(res[a]['low_D']['d'] for a in ok)
        pick = next(a for a in ('off', 'clip', 'mono', 'pop') if a in ok and res[a]['low_D']['d'] >= best - 0.002)
    wj = os.path.join(OUT, 'off', 'w.json')
    json.dump(dict(id='p145-pop-arms', prop='PROP-145', rule_file='experiments/evidence/p145-pop/rule.json', seeds=SEEDS4,
                   pythonhashseed=os.environ.get('PYTHONHASHSEED'), arms=res, off_w=json.load(open(wj)) if os.path.exists(wj) else None,
                   lb_pick=dict(eligible=ok, pick=pick), secs=round(time.time() - T0, 1)),
              open(pj, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('lb_pick', ok, pick)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['dist', 'fit', 'oof', 'off', 'score'])
    ap.add_argument('--arm')
    a = ap.parse_args()
    if a.stage in ('fit', 'oof'):
        dict(fit=stage_fit, oof=stage_oof)[a.stage](a.arm)
    else:
        dict(dist=stage_dist, off=stage_off, score=stage_score)[a.stage]()
