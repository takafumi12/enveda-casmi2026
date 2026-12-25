"""PROP-145 段 1 (p145-s1): R-fz (PROP-143 の主の腕) の土台で off (raw + w·pop0) を読む。規則 = experiments/evidence/p145-s1/rule.json
(値の前に固定、commit f4cbebb6、ledger p145-rule)。器は p145-pop (scripts/p145/pop.py・g0.py) を P136XR_VAR=R-fz で使う。
  --stage oofpop : R-fz の C + pop の列の H の OOF (SEEDS16[:4] × 5 割り) → data/processed/p145/s1/oof_pop/<NPX_*>/oof.pkl
  --stage b      : b_fz と w の決定 (rule.w_line) → data/processed/p145/s1/w.json
  --stage off    : off の pred・oof (既存 8 seed と新しい 8 seed) → data/processed/p145/s1/{off,off_s8}/<NPX_*>/
  --stage score  : identity・主・帯・守り・守りの組・宿題 ①〜③ → experiments/evidence/p145-s1/s1.json
usage: PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p145/s1.py --stage ...
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ['P136XR_VAR'] = 'R-fz'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import fit_xr as XR  # noqa: E402  (先に R-fz で読む。g0・e1stack は env を R に替えるが module は cache のまま)
assert XR.VAR == 'R-fz' and XR.FAM == 'fz'
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import g0 as G0  # noqa: E402
import pop as P  # noqa: E402

G, FX, S2, FA = G0.G, G0.FX, G0.S2, G0.FA
assert G.XR is XR and FX.OUT == XR.OUTD, (FX.OUT, XR.OUTD)
MAIN = XR.MAIN
ARMS = dict(fz=os.path.join(MAIN, 'processed/p136/fit_xr/R-fz/arms'), fz8=os.path.join(MAIN, 'processed/p143/fit_xr/R-fz_s8/arms'),
            r=os.path.join(MAIN, 'processed/p136/fit_xr/R/arms'))
OUT = os.path.join(MAIN, 'processed/p145/s1')
EVD = os.path.join(ROOT, 'experiments/evidence/p145-s1')
RULE = json.load(open(os.path.join(EVD, 'rule.json')))
SEEDS4 = FX.SEEDS16[:4]
LAY, SPL = G0.LAY, G0.SPL
PANELS = P.PANELS
W0, LO, HI = 0.15, 0.105, 0.195
T0 = time.time()
G.ARMS_R = ARMS['fz']          # pop.py の base8 / base の置き場を R-fz に
P.OUT = OUT


def log(*a):
    print(f'[p145 s1 {time.time()-T0:.0f}s]', *a, flush=True)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def T_pop(nm):
    T, C, inf = FX.build_T(nm)
    FX.seal_check(T, C, nm)
    T = T.assign(stk=G0.attach_pop(T))
    assert T.stk.notna().mean() > 0.5 and float(np.nanstd(T.stk.values)) > 0
    return T, dict(inf.get('t_layer', {}))


# ------------------------------------------------------------------ b の腕
def stage_oofpop():
    fa, ma = P.fa_ma('pop')
    assert len(fa) == 156 and fa[-1] == 'stk'
    for nm in G0.arms():
        op = os.path.join(OUT, 'oof_pop', nm, 'oof.pkl')
        if os.path.exists(op):
            log('oofpop', nm, '済み'); continue
        os.makedirs(os.path.dirname(op), exist_ok=True)
        T, t = T_pop(nm)
        hi = np.where(T.kind.values == 'H')[0]
        ob = pickle.load(open(os.path.join(ARMS['fz'], nm, 'oof.pkl'), 'rb'))
        assert (T.qid.values[hi] == ob['qid']).all() and (T.key.values[hi] == ob['key']).all(), (nm, 'OOF と T の行の順')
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
        pickle.dump(dict(oof=oof, qid=T.qid.values[hi], key=T.key.values[hi], molecule_id=T.molecule_id.values[hi], pop=T.stk.values[hi]),
                    open(op, 'wb'))
        log('oofpop', nm)


def stage_b():
    rep = {}
    for nm in G0.arms():
        opp = pickle.load(open(os.path.join(OUT, 'oof_pop', nm, 'oof.pkl'), 'rb'))
        ob = pickle.load(open(os.path.join(ARMS['fz'], nm, 'oof.pkl'), 'rb'))
        assert (ob['qid'] == opp['qid']).all() and (ob['key'] == opp['key']).all()
        dr = np.mean([opp['oof'][s][1] for s in SEEDS4], 0) - np.mean([ob['oof'][s][1] for s in SEEDS4], 0)
        D = pd.DataFrame(dict(q=ob['qid'], p=opp['pop'], d=dr)).dropna(subset=['p'])
        D['p'] -= D.groupby('q').p.transform('mean'); D['d'] -= D.groupby('q').d.transform('mean')
        b = float((D.p * D.d).sum() / (D.p ** 2).sum())
        assert np.isfinite(b) and b != 0
        rep[nm] = dict(b=round(b, 5), n_rows=int(len(D)))
    bm = float(np.mean([v['b'] for v in rep.values()]))
    hw = 0.5 * bm
    w = W0 if LO <= hw <= HI else round(hw, 3)
    out = dict(rule='experiments/evidence/p145-s1/rule.json w_line', by_split=rep, b_fz_mean=round(bm, 5), half_b=round(hw, 5),
               band=[LO, HI], inside=bool(LO <= hw <= HI), w=w, b_R_ref=0.29837)
    json.dump(out, open(os.path.join(OUT, 'w.json'), 'w'), indent=1)
    log('b', out)


# ------------------------------------------------------------------ off の腕
def lane_pop0():
    P0 = {}
    for l in FA.LANES:
        Fv = pd.read_parquet(os.path.join(XR.FEAT_V, f'{l}.parquet'), columns=['molecule_id', 'key'])
        F = G0.feat(l)
        assert len(Fv) == len(F) and (Fv.molecule_id.astype(str).values == F.molecule_id.values).all() and (Fv.key.values == F.key.values).all(), l
        P0[l] = np.nan_to_num(F['pop'].values.astype(float), nan=0.0)
    return P0


def stage_off():
    w = json.load(open(os.path.join(OUT, 'w.json')))['w']
    P0 = lane_pop0()
    for tag, src in (('off', ARMS['fz']), ('off_s8', ARMS['fz8'])):
        for nm in G0.arms():
            AD = os.path.join(OUT, tag, nm)
            if os.path.exists(os.path.join(AD, 'pred.pkl')):
                log(tag, nm, '済み'); continue
            os.makedirs(AD, exist_ok=True)
            ob = pickle.load(open(os.path.join(src, nm, 'oof.pkl'), 'rb'))
            opp = pickle.load(open(os.path.join(OUT, 'oof_pop', nm, 'oof.pkl'), 'rb'))
            assert (ob['qid'] == opp['qid']).all() and (ob['key'] == opp['key']).all(), (tag, nm)
            p0h = np.nan_to_num(np.asarray(opp['pop'], float), nan=0.0)
            pickle.dump(dict(ob, oof={s: (sig(r + w * p0h), r + w * p0h) for s, (_, r) in ob['oof'].items()}), open(os.path.join(AD, 'oof.pkl'), 'wb'))
            pb = pickle.load(open(os.path.join(src, nm, 'pred.pkl'), 'rb'))
            err = float(np.max(np.abs(sig(pb['pred']['ev1'][pb['seeds'][0]][1]) - pb['pred']['ev1'][pb['seeds'][0]][0])))
            assert err < 1e-6, ('C の確率が sigmoid(raw) でない', err)
            for l in FA.LANES:
                assert len(pb['pred'][l][pb['seeds'][0]][1]) == len(P0[l]), (l, '行の数')
            pred = {l: {s: (sig(pb['pred'][l][s][1] + w * P0[l]), pb['pred'][l][s][1] + w * P0[l]) for s in pb['seeds']} for l in FA.LANES}
            pickle.dump(dict(pred=pred, seeds=pb['seeds'], n_trees=pb['n_trees'], w=w), open(os.path.join(AD, 'pred.pkl'), 'wb'))
            log(tag, nm, 'w', w)


# ------------------------------------------------------------------ 採点
def ev1_arr(pdir, TH, n=8):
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
            assert len(pr['seeds']) >= n
            rr[h] = FX.agg_arm(nm, TH[nm], ke, n=n, pr=pr)
        for g in ('on', 'off'):
            XRv[g][r], u0, u1 = FX.combine(E, rr[0][g], rr[1][g], C0, C1_, n0, n1)
        REC[r] = ({hh: dict(fire=rr[hh]['fire'], p0=rr[hh]['p0'], on=rr[hh]['on'], off=rr[hh]['off']) for hh in (0, 1)}, u0, u1)
    return {g: np.mean([XRv[g][r] for r in SPL], 0) for g in XRv}, XRv, REC


def panel_rr(pdir, TH, n=8):
    out = {}
    for l in PANELS:
        ke = sorted(set(FX.fe_lane(l).molecule_id))
        v = [np.asarray(FX.agg_arm(nm, TH[nm], ke, n=n, lane=l, pr=pickle.load(open(os.path.join(pdir, nm, 'pred.pkl'), 'rb')))['on'])
             for nm in G0.arms()]
        out[l] = (np.array([str(x) for x in ke]), np.mean(v, 0))
    return out


def thetas(pdir):
    return {nm: FX.theta_of(os.path.join(pdir, nm, 'oof.pkl')) for nm in G0.arms()}


def rel_stratum(R):
    rw = R.r_win.values.astype(float)
    return np.where(np.isnan(rw), 'na', np.where(rw == 1, 'r1', np.where(rw <= 5, 'r2_5', 'r6p')))


STR = ('r1', 'r2_5', 'r6p', 'na')


def hw1_missing(E):
    """宿題 ①: pop の欠け × 源の旗 × 層 × 正解の行"""
    FL = ['f_pool', 'from_pc', 'f_pconly', 'f_e2', 'f_train', 'f_lib', 'f_coco']
    lay_of = dict(zip(E.molecule_id.astype(str), E.layer))
    out = {}

    def summ(D):
        r = dict(rows=int(len(D)), na=round(float(D.na.mean()), 4), na_win=round(float(D.na[D.w].mean()), 4) if D.w.any() else None,
                 truth_rows=int(D.y.sum()), na_truth=round(float(D.na[D.y].mean()), 4) if D.y.any() else None)
        r['flags'] = {f: dict(share=round(float(D[f].mean()), 4), na=round(float(D.na[D[f]].mean()), 4) if D[f].any() else None,
                              na_truth=round(float(D.na[D[f] & D.y].mean()), 4) if (D[f] & D.y).any() else None, truth_n=int((D[f] & D.y).sum()))
                      for f in FL}
        return r

    frames = {}
    for l in ('ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400'):
        A = pd.read_parquet(os.path.join(G.AOUT, f'{l}.parquet'), columns=['molecule_id', 'key'] + FL)
        A['molecule_id'] = A.molecule_id.astype(str)
        F = G0.feat(l); Wd = G.win(l)
        assert not A.duplicated(['molecule_id', 'key']).any(), l
        Aj = F[['molecule_id', 'key']].merge(A, on=['molecule_id', 'key'], how='left', validate='one_to_one')   # a_out は A の集合の全行、feat_r は C の行
        assert len(Aj) == len(F) and Aj[FL[0]].notna().all(), (l, 'feat_r の行が a_out に無い', int(Aj[FL[0]].isna().sum()))
        D = pd.DataFrame(dict(m=F.molecule_id.values, na=F['pop'].isna().values, y=F.y.values.astype(bool), w=Wd.e1_raw.notna().values))
        for f in FL:
            D[f] = Aj[f].fillna(0).astype(bool).values
        frames[l] = D
    D = frames['ev1']; D['lay'] = D.m.map(lay_of)
    for c in LAY:
        out[f'EV1.{c}'] = summ(D[D.lay == c])
    out['MM2-A'] = summ(pd.concat([frames[l] for l in ('mm2a_0', 'mm2a_1', 'mm2a_2')]))
    out['mb32'], out['e180_400'] = summ(frames['mb32']), summ(frames['e180_400'])
    return out


def stage_score():
    pj = os.path.join(EVD, 's1.json')
    assert not os.path.exists(pj), pj
    rng = np.random.default_rng(1452)
    wj = json.load(open(os.path.join(OUT, 'w.json')))
    S2.set_partner(G.E1W_R)
    pd_ = dict(fz=ARMS['fz'], off=os.path.join(OUT, 'off'), fz8=ARMS['fz8'], off8=os.path.join(OUT, 'off_s8'), r=ARMS['r'])
    TH = {k: thetas(v) for k, v in pd_.items()}
    thv = {k: {nm: v[nm]['theta_value'] for nm in v} for k, v in TH.items()}
    S2.set_partner(G.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    e1ok = S2.partner_top1_correct(ke)
    short = lambda x: {c: (x[c]['pt'], x[c]['lo'], x[c]['hi']) for c in ('np', 'unused', 'test', 'unused_test', 'C1', 'C2a', 'C2b', 'D_EV1x') if c in x}
    A = {k: ev1_arr(v, thv[k]) for k, v in pd_.items()}
    rd = lambda a, b, g='on': S2.pair_read(E, A[a][0][g], A[b][0][g], cells, lay, A[a][1][g], A[b][1][g], TAU)
    # identity: R-fz − R (既存 8 seed) が p143-s1 の既存 8 seed の +0.0088
    idn = rd('fz', 'r')['D_EV1x']['pt']
    assert abs(idn - 0.0088) < 0.0002, ('identity が外れた', idn)
    log('identity R-fz − R', idn)
    res = dict(id='p145-s1', prop='PROP-145', rule_file='experiments/evidence/p145-s1/rule.json', w=wj, identity_fz_minus_r=round(float(idn), 5))
    main, main_full = short(rd('off', 'fz')), rd('off', 'fz')
    res['theta'] = {k: {nm: dict(value=round(TH[k][nm]['theta_value'], 4), sel=TH[k][nm]['theta_sel'], fb=TH[k][nm]['theta_fallback']) for nm in TH[k]}
                    for k in ('fz', 'off', 'fz8', 'off8')}
    # θ を土台の値に固定した形
    Af = ev1_arr(pd_['off'], thv['fz'])
    rdf = S2.pair_read(E, Af[0]['on'], A['fz'][0]['on'], cells, lay, Af[1]['on'], A['fz'][1]['on'], TAU)
    res['read'] = dict(main=main, main_full=main_full, guard_off=short(rd('off', 'fz', 'off')), new_seeds=short(rd('off8', 'fz8')),
                       theta_fixed=short(rdf), fz_minus_r=short(rd('fz', 'r')))
    log('main', main['D_EV1x'], 'new seeds', res['read']['new_seeds']['D_EV1x'])
    mids = E.molecule_id.astype(str).values
    band = G0.band_of(G0.truth_pop('ev1', mids))
    W = G.win('ev1')
    nwin = pd.Series(W.e1_raw.notna().values, index=W.molecule_id.astype(str).values).groupby(level=0).sum().reindex(mids).fillna(0).values
    xa, xb = A['off'][0]['on'], A['fz'][0]['on']
    bt = G0.band_table(E, xa, xb, band, nwin)
    res['bands'], res['low_D'] = bt, P.low_D(bt)
    res['guard'] = dict(fz=S2.guard_rec(A['fz'][2], lay, e1ok), off=S2.guard_rec(A['off'][2], lay, e1ok))
    # 守りの組
    Pa, Pb = panel_rr(pd_['off'], thv['off']), panel_rr(pd_['fz'], thv['fz'])
    pan = {l: P.boot(Pa[l][1] - Pb[l][1], rng) for l in PANELS}
    pan['MM2-A'] = P.boot(np.concatenate([Pa[l][1] - Pb[l][1] for l in PANELS[:3]]), rng)
    # 宿題 ③: e180_400 を正解が候補・窓に居る分子で
    Re = P.lane_ranks('e180_400')
    ids, de = Pa['e180_400'][0], Pa['e180_400'][1] - Pb['e180_400'][1]
    assert (ids == Pb['e180_400'][0]).all()
    hy = Re.has_y.reindex(ids).fillna(False).values.astype(bool); yw = Re.y_in_w.reindex(ids).fillna(False).values.astype(bool)
    pan['e180_400|truth_in_cand'] = P.boot(de[hy], rng) if hy.sum() >= 5 else dict(n_mol=int(hy.sum()))
    pan['e180_400|truth_in_win'] = P.boot(de[yw], rng) if yw.sum() >= 5 else dict(n_mol=int(yw.sum()))
    res['panels'] = pan
    # 宿題 ②: 相対の知名度の層
    R0 = P.lane_ranks('ev1').reindex(mids)
    st = rel_stratum(R0)
    d = xa - xb
    nl = {c: int((lay == c).sum()) for c in LAY}
    wi = np.array([G.W[c] / nl[c] if c in nl else 0.0 for c in lay])
    tab, ds = {}, {}
    for s in STR:
        m = st == s
        for c in LAY:
            mm = m & (lay == c)
            if mm.sum() >= 5:
                tab[f'{c}|{s}'] = dict(n=int(mm.sum()), d=round(float(d[mm].mean()), 5), se=round(float(d[mm].std(ddof=1) / np.sqrt(mm.sum())), 5))
        if m.sum():
            ww = wi[m]; mu = float((ww * d[m]).sum() / ww.sum())
            se = float(np.sqrt((ww ** 2 * (d[m] - mu) ** 2).sum()) / ww.sum())
            ds[s] = dict(n=int(m.sum()), d=round(mu, 5), se=round(se, 5), wshare=round(float(ww.sum() / wi.sum()), 4))
    sumW = sum(G.W[c] for c in LAY)
    self_chk = sumW * sum(ds[s]['wshare'] * ds[s]['d'] for s in ds)
    shares = {}
    for nmP, ls in (('MB32', ['mb32']), ('e180_400', ['e180_400']), ('MM2-A', ['mm2a_0', 'mm2a_1', 'mm2a_2'])):
        sp = rel_stratum(pd.concat([P.lane_ranks(l) for l in ls]))
        shares[nmP] = {s: round(float((sp == s).mean()), 4) for s in STR}
    h2 = {}
    for nmP, sh in shares.items():
        v = sumW * sum(sh[s] * ds[s]['d'] for s in STR if s in ds)
        se = sumW * float(np.sqrt(sum((sh[s] * ds[s]['se']) ** 2 for s in STR if s in ds)))
        h2[nmP] = dict(d=round(v, 5), se=round(se, 5))
    h2c = float(np.mean([h2['MB32']['d'], h2['e180_400']['d']]))
    res['relative'] = dict(cells=tab, strata=ds, self_check_vs_D=round(self_chk, 5), shares=shares, H2prime=h2, H2prime_center=round(h2c, 5),
                           H2_lb=dict(rho=[0.1, 0.35, 0.6], lb=[round(h2c * r, 5) for r in (0.1, 0.35, 0.6)]))
    res['missing'] = hw1_missing(E)
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('low_D', res['low_D'], 'MM2-A', pan['MM2-A'], 'H2prime', h2, 'self', self_chk)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['oofpop', 'b', 'off', 'score'])
    a = ap.parse_args()
    dict(oofpop=stage_oofpop, b=stage_b, off=stage_off, score=stage_score)[a.stage]()
