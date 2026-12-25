"""PROP-148: PROP-147 段 2 の C (B2・B1、+pop) の上の 2 セル (守り・ROUTER)。読みは rule.json の addenda p148-rule-b147 (値の前に登録)。

器は s1.py と同じ (mol_feats・fit_pred・win_rr・FX.agg_arm・FX.combine・S2.pair_read)。土台 X ごとに:
  X の H の OOF (8 seed 平均) から分子の要約 30 列 → LightGBM 8 seed (重み W_l/n_l) → X の EV1 の予測の要約に当てて p ≥ 0.5 なら
  R_m の 60 の窓を raw の順、他は X の list (守りなし)。X+守り は 147 と同じ θ (FX.theta_of)
identity: A の RT = p148-s1 の RT_H、A の on・off = s1 の base・OFF、各 X の on・off = 147 の ev1_s2(_pop).parquet
147 の側のファイルは読むだけ。出力: experiments/evidence/p148-b147/b147.json (上書きしない)、分子ごとの表は data/processed/p148/b147/ (git 外)
usage: PYTHONHASHSEED=0 PYTHONPATH=src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p148/b147.py
"""
import itertools, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1 as P  # noqa: E402  (os.environ P136XR_VAR=R と器の import は s1 が行う)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FX, S2, XR = P.FX, P.S2, P.XR
PR, ROOT = P.PR, P.ROOT
B147 = os.path.join(PR, 'p147/fit_b')
BASES = {  # 名前 → (arms の dir, 腕の接頭辞, 147 の per-mol の列の接頭辞, 147 の per-mol の表)
    'A': (P.ARMS_R, 'NPX', 'A', 'ev1_s2.parquet'),
    'B1': (os.path.join(B147, 'arms'), 'B1', 'B1', 'ev1_s2.parquet'),
    'B2': (os.path.join(B147, 'arms'), 'B2', 'B2', 'ev1_s2.parquet'),
    'Ap': (os.path.join(B147, 'pop/A'), 'NPX', 'Ap', 'ev1_s2_pop.parquet'),
    'B1p': (os.path.join(B147, 'pop/B1'), 'B1', 'B1p', 'ev1_s2_pop.parquet'),
    'B2p': (os.path.join(B147, 'pop/B2'), 'B2', 'B2p', 'ev1_s2_pop.parquet'),
}
VS = ('on', 'off', 'RT', 'RTg', 'ORC', 'dl_a', 'dl_b', 'sent')
EVD = os.path.join(ROOT, 'experiments/evidence/p148-b147')
OUTP = os.path.join(PR, 'p148/b147')
LAY, W, THR, SEEDS, SPL, F30 = P.LAY, P.W, P.THR, P.SEEDS, P.SPL, P.F30
T0 = time.time()


def log(*a):
    print(f'[p148 b147 {time.time()-T0:.0f}s]', *a, flush=True)


def main():
    pj = os.path.join(EVD, 'b147.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    os.makedirs(EVD, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values; src = E.source.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    ss = FX.seal_sets()['near']
    X, inT = FX.h_x_y()
    TH_, WH = P.h_tables(X, inT)
    Xi = X[inT].reset_index(drop=True)
    hq = Xi.drop_duplicates('qid').set_index('qid')
    hmids = sorted(set(TH_.m))
    hlay = hq.layer.reindex(hmids).astype(str).values
    yh = (hlay == 'C2a').astype(int); wh = P.wts(hlay)
    TE, ye, WE = P.lane_tables('ev1')
    etruth = P.truth_of(TE.assign(y=ye))
    keS = [str(m) for m in ke]
    rr_raw = P.win_rr(WE, etruth, keS, 'raw')
    c2a = lay == 'C2a'
    GT = {l: P.lane_tables(l) for l in P.GLANES}
    ixh = {(q, k): i for i, (q, k) in enumerate(zip(Xi.qid.astype(str), Xi.key))}
    XRv = {b: {v: {} for v in VS} for b in BASES}
    PS = {b: {} for b in BASES}; CACHE = {b: {} for b in BASES}; ACC = {b: {} for b in BASES}; GL = {b: {} for b in BASES}
    TH0 = {b: {} for b in BASES}
    for b, (adir, pre, _, _) in BASES.items():
        for r in SPL:
            C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
            n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
            rr = {}
            for h in (0, 1):
                nm = f'{pre}_{r}_h{h}'
                op = os.path.join(adir, nm, 'oof.pkl')
                th = FX.theta_of(op)
                TH0[b][nm] = dict(sel=th['theta_sel'], value=round(float(th['theta_value']), 4))
                o = pickle.load(open(op, 'rb'))
                pos_ = np.array([ixh[(str(q), k)] for q, k in zip(o['qid'], o['key'])])
                assert len(set(pos_)) == len(pos_) == len(Xi), (b, nm, 'H の OOF が inT を覆わない')
                sh = np.full(len(Xi), np.nan)
                sh[pos_] = np.mean([v[0] for v in o['oof'].values()], 0)
                assert np.isfinite(sh).all(), (b, nm)
                FH = P.mol_feats(TH_, sh, drop_nosmiles=False).reindex(hmids)
                pr = pickle.load(open(os.path.join(adir, nm, 'pred.pkl'), 'rb'))
                assert len(pr['seeds']) >= 8, (b, nm, pr['seeds'])
                se = np.mean([pr['pred']['ev1'][x][0] for x in pr['seeds'][:8]], 0)
                FE = P.mol_feats(TE, se, drop_nosmiles=True).reindex(keS)
                a = FX.agg_arm(nm, th['theta_value'], ke, pr=pr)
                off, on = a['off'], a['on']
                my_off = P.c_off_rr(TE, se, ye, keS, drop_nosmiles=True)
                assert np.abs(my_off - off).max() < 1e-12, (b, nm, 'C の list の RR が agg_arm の off と違う')
                FG = {}; gl_ok = [l for l in P.GLANES if l in pr['pred']]
                for l in gl_ok:
                    Tg, yg, Wg = GT[l]
                    FG[l] = P.mol_feats(Tg, np.mean([pr['pred'][l][x][0] for x in pr['seeds'][:8]], 0), drop_nosmiles=True)
                pm, g = P.fit_pred(FH, yh, wh, [FE] + [FG[l] for l in gl_ok], F30)
                hasF = FE.n.notna().values
                PS[b][nm] = pm[0]
                p = np.where(hasF, pm[0].mean(0), 0.0)
                send = p >= THR
                RR = dict(on=on, off=off, RT=np.where(send, rr_raw, off), RTg=np.where(send, rr_raw, on), ORC=np.where(c2a, rr_raw, off),
                          dl_a=np.where(send & ~c2a, off - rr_raw, 0.0), dl_b=np.where(~send & c2a, rr_raw - off, 0.0), sent=send.astype(float))
                assert np.allclose(RR['ORC'] - RR['RT'], RR['dl_a'] + RR['dl_b'])
                CACHE[b][nm] = (off, hasF)
                rr[h] = RR
                use = ~np.isin(E.key.values, list((C0 if h == 0 else C1_).train_np | set(n0 if h == 0 else n1)))
                uu = use & hasF
                jal = uu & np.isin(lay, ['C2a', 'C2b']) & (src == 'j_alt')
                gd = {}
                for i, l in enumerate(gl_ok):
                    try:
                        Tg, yg, Wg = GT[l]
                        mids_g = list(FG[l].index)
                        pg = pm[1 + i].mean(0)
                        ag = FX.agg_arm(nm, th['theta_value'], mids_g, lane=l, pr=pr)
                        rg = P.win_rr(Wg, P.truth_of(Tg.assign(y=yg)), mids_g, 'raw')
                        x = np.where(pg >= THR, rg, ag['off'])
                        gd[l] = dict(n=len(mids_g), sent=int((pg >= THR).sum()), RT_minus_on=float((x - ag['on']).mean()),
                                     RT_minus_off=float((x - ag['off']).mean()))
                    except Exception as ex:  # 記述だけ。落ちたら「未測」と理由を残す
                        gd[l] = dict(err=f'未測: {type(ex).__name__}: {ex}'[:300]); log(b, nm, l, gd[l]['err'])
                for l in P.GLANES:
                    gd.setdefault(l, dict(err='未測: pred.pkl にこの lane が無い'))
                ACC[b][nm] = dict(auc_all=P.auc(c2a[uu].astype(int), p[uu]),
                                  auc_j_alt=P.auc(c2a[jal].astype(int), p[jal]), n_sent_use=int((send & uu).sum()), n_use=int(uu.sum()),
                                  fire_guard=int(np.asarray(a['fire']).sum()) if a.get('fire') is not None else None, guard_sets=gd,
                                  gain_top5=sorted(g.items(), key=lambda kv: -kv[1])[:5])
                cnt = {}
                for c in LAY:
                    k_ = (lay == c) & use
                    cnt[c] = dict(n=int(k_.sum()), sent=int((send & k_).sum()), sent_gain=int((send & k_ & (rr_raw > off)).sum()),
                                  sent_loss=int((send & k_ & (rr_raw < off)).sum()), sent_ctop_ok=int((send & k_ & (off == 1)).sum()),
                                  notsent_e1raw_ok=int((~send & k_ & (rr_raw == 1)).sum()))
                GL[b][nm] = cnt
                log(b, nm, 'θ', round(float(th['theta_value']), 3), th['theta_sel'], '送り', int(send.sum()), 'AUC', round(ACC[b][nm]['auc_all'], 3),
                    'D(RT−on) 腕', round(P.dw(RR['RT'] - on, lay), 4))
            for v in VS:
                XRv[b][v][r], _, _ = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
    XB = {b: {v: np.mean([XRv[b][v][r] for r in SPL], 0) for v in VS} for b in BASES}
    # ---- identity
    S1 = pd.read_parquet(os.path.join(PR, 'p148/s1/ev1_mol.parquet'))
    assert (S1.molecule_id.astype(str).values == np.array(keS)).all()
    idn = dict(A_RT_vs_s1=float(np.abs(XB['A']['RT'] - S1.RT_H.values).max()), A_on_vs_s1=float(np.abs(XB['A']['on'] - S1.base.values).max()),
               A_off_vs_s1=float(np.abs(XB['A']['off'] - S1.OFF.values).max()), A_RTg_vs_s1=float(np.abs(XB['A']['RTg'] - S1.RT_Hg.values).max()),
               A_ORC_vs_s1=float(np.abs(XB['A']['ORC'] - S1.ORC_raw.values).max()))
    for b, (_, _, col, f) in BASES.items():
        Q = pd.read_parquet(os.path.join(B147, f))
        assert (Q.molecule_id.astype(str).values == np.array(keS)).all()
        idn[f'{b}_on_vs_147'] = float(np.abs(XB[b]['on'] - Q[f'{col}_on'].values).max())
        idn[f'{b}_off_vs_147'] = float(np.abs(XB[b]['off'] - Q[f'{col}_off'].values).max())
    log('identity', idn)
    assert idn['A_RT_vs_s1'] < 1e-9 and idn['A_on_vs_s1'] < 1e-12 and idn['A_off_vs_s1'] < 1e-12, idn
    for b in BASES:
        assert idn[f'{b}_on_vs_147'] < 1e-12 and idn[f'{b}_off_vs_147'] < 1e-12, (b, idn)
    # ---- 読み
    rd = {}
    for b in BASES:
        for x, y_ in (('RT', 'on'), ('RT', 'A:on'), ('RT', 'off'), ('RTg', 'on'), ('ORC', 'on'), ('off', 'on'), ('on', 'A:on')):
            yb, yv = (y_.split(':') if ':' in y_ else (b, y_))
            if b == 'A' and yb == 'A' and y_.startswith('A:'):
                continue
            k = f'{b}:{x}-{yb}:{yv}'
            rd[k] = S2.pair_read(E, XB[b][x], XB[yb][yv], cells, lay, XRv[b][x], XRv[yb][yv], TAU)
            rd[k]['cells'] = {c: round(v, 5) for c, v in FX.s1_points(XB[b][x], XB[yb][yv], cells, lay).items() if '|' in c}
        log(b, {kk: {c: (rd[kk][c]['pt'], rd[kk][c]['lo'], rd[kk][c]['hi']) for c in ('D_EV1x', 'C1', 'C2a', 'C2b')} for kk in rd if kk.startswith(b + ':')})
    # τ_R (B2 の ROUTER、8 seed を 4/4 の 35 通り)
    taur = {}
    for b in ('B2', 'B1'):
        pre = BASES[b][1]; out = []
        for A_ in itertools.combinations(SEEDS, 4):
            if 0 not in A_:
                continue
            B_ = [s_ for s_ in SEEDS if s_ not in A_]
            va = []; vb = []
            for r in SPL:
                C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
                n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
                ra = {}; rb = {}
                for h in (0, 1):
                    nm = f'{pre}_{r}_h{h}'
                    off, hasF = CACHE[b][nm]
                    pa = np.where(hasF, PS[b][nm][list(A_)].mean(0), 0.0); pb = np.where(hasF, PS[b][nm][B_].mean(0), 0.0)
                    ra[h] = np.where(pa >= THR, rr_raw, off); rb[h] = np.where(pb >= THR, rr_raw, off)
                va.append(FX.combine(E, ra[0], ra[1], C0, C1_, n0, n1)[0]); vb.append(FX.combine(E, rb[0], rb[1], C0, C1_, n0, n1)[0])
            out.append(FX.s1_points(np.mean(va, 0), np.mean(vb, 0), cells, lay)['D_EV1x'])
        assert len(out) == 35
        taur[b] = float(np.sqrt(np.mean(np.square(out))) / np.sqrt(2))
    tau_used = TAU['D_EV1x'] if taur['B2'] <= 0.0011 else float(np.sqrt(TAU['D_EV1x'] ** 2 + taur['B2'] ** 2))
    main_ = S2.pair_read(E, XB['B2']['RT'], XB['B2']['on'], cells, lay, XRv['B2']['RT'], XRv['B2']['on'], dict(TAU, D_EV1x=tau_used))
    m = main_['D_EV1x']
    st = sum(ACC['B2'][nm]['n_sent_use'] for nm in ACC['B2']); nt = sum(ACC['B2'][nm]['n_use'] for nm in ACC['B2'])
    if st == 0 or st == nt:
        vk = 'invalid'
    elif m['lo'] > 0 and m['pt'] >= 0.0022:
        vk = 'positive'
    elif m['hi'] < 0:
        vk = 'stop'
    else:
        vk = 'tie'
    rec = ('続ける' if vk == 'positive' else '続ける候補 (tie、LB 1 回の既定)' if (vk == 'tie' and m['pt'] >= 0.0022) else
           '要調査' if vk == 'invalid' else '閉じるを推奨')
    # 併記
    from casmi import zpopw as ZP
    zp = {f'{b}:{x}-{y_}': ZP.read(E.molecule_id, lay, XB[b][x], XB[b][y_], extra_from=rd[f'{b}:{x}-{b}:{y_}'])
          for b in ('B2', 'B1', 'A') for x, y_ in (('RT', 'on'),)}
    sent_rate = {b: {c: round(float(XB[b]['sent'][m_].mean()), 4) for c, m_ in
                     (('C1', lay == 'C1'), ('C2a', lay == 'C2a'), ('C2b', lay == 'C2b'), ('np', cells['np'][0]), ('unused', cells['unused'][0]))}
                 for b in BASES}
    dl = {}
    for b in BASES:
        dl[b] = {c: dict(total=round(float((XB[b]['ORC'] - XB[b]['RT'])[lay == c].mean()), 5), a_sent_wrong=round(float(XB[b]['dl_a'][lay == c].mean()), 5),
                         b_notsent_C2a=round(float(XB[b]['dl_b'][lay == c].mean()), 5)) for c in LAY}
        dl[b]['D'] = dict(total=round(P.dw(XB[b]['ORC'] - XB[b]['RT'], lay), 5), a=round(P.dw(XB[b]['dl_a'], lay), 5), b=round(P.dw(XB[b]['dl_b'], lay), 5))
    cnt = {b: {c: {x: round(float(np.mean([GL[b][nm][c][x] for nm in GL[b]])), 2) for x in GL[b][next(iter(GL[b]))][c]} for c in LAY} for b in BASES}
    guard = {}
    for b in BASES:
        guard[b] = {}
        for l in P.GLANES:
            vals = [ACC[b][nm]['guard_sets'][l] for nm in ACC[b]]
            guard[b][l] = ({x: round(float(np.mean([v[x] for v in vals])), 5) for x in ('n', 'sent', 'RT_minus_on', 'RT_minus_off')}
                           if all('err' not in v for v in vals) else '未測')
    aucs = {b: {k: round(float(np.mean([ACC[b][nm][k] for nm in ACC[b] if ACC[b][nm][k] is not None])), 4) for k in ('auc_all', 'auc_j_alt')} for b in BASES}
    from scipy.stats import norm
    sE = m['s']
    power = {f'{d_:+.3f}': dict(positive=round(float(1 - norm.cdf(max((0.0022 - d_) / sE, (0 - d_) / sE + 1.96))), 4),
                                stop=round(float(norm.cdf((0 - d_) / sE - 1.96)), 4)) for d_ in (-0.01, 0.0, 0.005)}
    pd.DataFrame(dict(molecule_id=keS, layer=lay, source=src, **{f'{b}_{v}': XB[b][v] for b in BASES for v in VS})).to_parquet(
        os.path.join(OUTP, 'ev1_mol.parquet'), index=False)
    pickle.dump(dict(PS=PS), open(os.path.join(OUTP, 'p.pkl'), 'wb'))
    rep = dict(id='p148-b147', prop='PROP-148', rule='experiments/evidence/p148-rule/rule.json#addenda/p148-rule-b147',
               pythonhashseed=os.environ.get('PYTHONHASHSEED'), verdict_key=vk, recommend=rec, main=main_,
               tau=dict(tau_C=TAU['D_EV1x'], tau_R=taur, used=round(tau_used, 6)), identity=idn, reads=rd,
               zpopw={k: dict(D=v['D_EV1'], Dw=v['D_EV1w'], line=ZP.summary_line(v)) for k, v in zp.items()},
               sent_rate=sent_rate, disc_loss=dl, counts=cnt, guard_sets=guard, auc=aucs, theta=TH0,
               levels={b: {v: FX.lvx(XB[b][v], {c: lay == c for c in LAY}) for v in ('on', 'off', 'RT', 'RTg', 'ORC')} for b in BASES},
               power=power, per_arm=ACC, secs=round(time.time() - T0, 1))
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('verdict', vk, rec, m)


if __name__ == '__main__':
    main()
