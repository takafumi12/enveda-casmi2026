"""PROP-147 段 2 の判定の残り (読みは experiments/evidence/p147-rule/rule.json に値の前に固定)。.venv、CPU。

  --stage side : 併記 (§3.2、判定に使わない)。scripts/p147/s1_side.py の器を段 2 の対に写す: 低い帯・C2a 抜き・D(f)・D_EV1^w (zpopw)・
                 遠い帯 (farband)・守り 3 組 (MM2-A・MB32・E180) と拒否の層 E180 兄弟なし・守りなしの腕の C2a (p147-rule-guard-note-from-p146)
                 → experiments/evidence/p147-s2/side.json・zpopw_*.json・farband_*.json
  --stage pop  : 2×2 (知名度の 1 項、PROP-145 の off の型、w = 0.15 固定)。A・B1・B2 の保存の pred・oof の raw に w·pop0 (feat_r の pop、欠けは 0) を足し、
                 確率は sigmoid、θ は足した後の H の OOF で腕ごとの規則で選び直す → data/processed/p147/fit_b/pop/<集合>/<腕>/ と
                 experiments/evidence/p147-s2/pop2x2.json (I = (B2+pop − B2) − (A+pop − A) ほか)
  --stage g3p  : G3′ (addenda p147-rule-g3p)。MM2-A (mm2a_0〜2 の合算) の R_m の窓の特徴に ranker_s を当てた e1_raw (p145/win/<lane>_rs_w) と
                 ranker_m を当てた e1_raw (p136/e1_up1_m/<lane>_w) で stk を作り、B2 の 10 本 × 8 seed の保存の C に当てて d = G_s − G_m (守りつき)。
                 z の形は B2z (stkz、seed 7 だけ・木の数は B2 のまま、10 本) を学んで同じ d (記述)。MB32 は記述
                 → experiments/evidence/p147-s2/g3p.json
usage: PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/s2_side.py --stage ...
"""
import argparse, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_b as FB  # noqa: E402
import s1_side as S1  # noqa: E402

XR, FX, S2, FA = FB.XR, FB.FX, FB.S2, FB.FA
MAIN = XR.MAIN
EV = os.path.join(ROOT, 'experiments/evidence/p147-s2')
PM = os.path.join(MAIN, 'processed/p147/fit_b/ev1_s2.parquet')
ARMS_A, ARMS_B = FB.ARMS_A, os.path.join(FB.OUTB, 'arms')
POPD = os.path.join(FB.OUTB, 'pop')
W_POP = 0.15
P145W = os.path.join(MAIN, 'processed/p145/win')
G3L = ['mm2a_0', 'mm2a_1', 'mm2a_2']
SPL = FX.SPL
T0 = time.time()
PAIRS2 = [('B2_on', 'B1_on'), ('B2_on', 'A_on'), ('B2e_on', 'B2_on'), ('B2e_on', 'B1e_on'), ('B2a_on', 'B1_on'), ('B2b_on', 'B1_on'),
          ('B3_on', 'B1all_on'), ('B2_off', 'B2_on'), ('B2_off', 'A_on')]


def log(*a):
    print(f'[p147 s2_side {time.time()-T0:.0f}s]', *a, flush=True)


def names(prefix):
    return [f'{prefix}_{r}_h{h}' for r in SPL for h in (0, 1)]


def arm_dir(st):
    return (ARMS_A, 'NPX') if st == 'A' else (ARMS_B, st)


def score_json():
    return json.load(open(os.path.join(EV, 'score.json')))


def thetas(sts):
    """腕ごとの規則の θ (fit_b.stage_score と同じ相手・同じ oof)。score.json の θ と一致を assert"""
    S = score_json(); TH = {}
    for st in sts:
        d, p = arm_dir(st)
        for nm in names(p):
            TH[nm] = FX.theta_of(os.path.join(d, nm, 'oof.pkl'))
            assert abs(TH[nm]['theta_value'] - S['theta'][st][nm]['value']) < 1e-4, (nm, TH[nm]['theta_value'], S['theta'][st][nm])
    return TH


# ---------------------------------------------------------------- 併記
def guard_vec(st, TH, which):
    d, p = arm_dir(st)
    G = FX.F4.guard_frame(); out = {}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        lv = np.mean([FX.agg_arm(nm, TH[nm]['theta_value'], kl, lane=l, pr=pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb')))[which]
                      for nm in names(p)], 0)
        out[l] = (np.asarray(G.layer[G.new_lane == l].values), np.asarray(G.molecule_id[G.new_lane == l].astype(str).values), np.asarray(lv))
    return out


def guards2(rng):
    TH = thetas(('A', 'B1', 'B1e', 'B2', 'B2e'))
    gv = {st: guard_vec(st, TH, 'on') for st in ('A', 'B1', 'B1e', 'B2', 'B2e')}
    gv['B2_off'] = guard_vec('B2', TH, 'off')
    log('守りの組の点', 'done')
    PRD = os.path.join(MAIN, 'processed')
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(tm) == 1572 and tm.molecule_id.nunique() == 1572
    is_sib = dict(zip(tm.molecule_id.astype(str), tm.tc_max >= 0.7))
    res = {}
    for x, y in (('B2', 'B1'), ('B2', 'A'), ('B2e', 'B2'), ('B2e', 'B1e'), ('B2_off', 'B2'), ('B2_off', 'A'), ('B2_off', 'B1')):
        r = {}
        for p, ls in (('MM2-A', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('MB32', ['mb32']), ('E180', ['e180_400', 'e180_rest1172'])):
            dx = np.concatenate([gv[x][l][2] for l in ls]); dy = np.concatenate([gv[y][l][2] for l in ls])
            lay = np.concatenate([gv[x][l][0] for l in ls]); mid = np.concatenate([gv[x][l][1] for l in ls])
            assert all((gv[x][l][1] == gv[y][l][1]).all() for l in ls)
            dd = dx - dy
            r[p] = S1.boot(dd, rng)
            r[p]['layers'] = {c: int((lay == c).sum()) for c in np.unique(lay)}
            r[p]['by_layer'] = {c: S1.boot(dd[lay == c], rng) for c in np.unique(lay)}
            if p == 'E180':
                assert len(mid) == 1572 and all(m in is_sib for m in mid)
                sm = np.array([bool(is_sib[m]) for m in mid])
                r['E180_nosib'] = S1.boot(dd[~sm], rng); r['E180_sib'] = S1.boot(dd[sm], rng)
                assert r['E180_nosib']['n'] == 1025, r['E180_nosib']['n']
                q = r['E180_nosib']
                r['E180_nosib']['reject_hit'] = bool(q['moved'] >= 10 and q['hi'] < 0)
        res[f'{x}-{y}'] = r
    return res


def stage_side():
    pj = os.path.join(EV, 'side.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    S1.PAIRS, S1.EV, S1.PM = PAIRS2, EV, PM
    rng = np.random.default_rng(S1.BSEED)
    X = pd.read_parquet(PM); X['molecule_id'] = X.molecule_id.astype(str)
    S = score_json()
    rep = dict(prop='PROP-147', id='p147-s2 (併記)', rule='experiments/evidence/p147-rule/rule.json', per_mol=os.path.relpath(PM, MAIN),
               note='判定に使わない (§3.2)。帯・守りの組の CI は分子の bootstrap (τ・割りの揺れを含まない、狭い側)')
    rep['bands'], rep['band_n'] = S1.bands(X, rng)
    log('帯', {k: (v['C2a|low'].get('pt'), v['C2b|low'].get('pt'), v['D_low_3layer']['pt']) for k, v in rep['bands'].items()})
    rep['c2a_out_Df'] = S1.c2a_out_df(S)
    rep['zpopw'] = {'B2-B1': S1.cli('zpopw', 'B2_on', 'B1_on', 'B2-B1'), 'B2-A': S1.cli('zpopw', 'B2_on', 'A_on', 'B2-A'),
                    'B2e-B2': S1.cli('zpopw', 'B2e_on', 'B2_on', 'B2e-B2'), 'B2off-Aon': S1.cli('zpopw', 'B2_off', 'A_on', 'B2off-Aon')}
    rep['farband'] = {'B2-B1': S1.cli('farband', 'B2_on', 'B1_on', 'B2-B1', verdict='positive'),
                      'B2-A': S1.cli('farband', 'B2_on', 'A_on', 'B2-A', verdict='positive'),
                      'B2e-B2': S1.cli('farband', 'B2e_on', 'B2_on', 'B2e-B2', verdict='tie')}
    log('zpopw', rep['zpopw']['B2-B1']['line'][:300]); log('farband', rep['farband']['B2-B1']['line'][:300])
    # 守りなしの腕の C2a (p147-rule-guard-note-from-p146): 守りなしの C2a − 今の土台 (A) の守りつきの C2a
    lv = S['levels']
    rep['guard_note_c2a'] = {st: dict(off_C2a=lv[st]['off']['C2a'], A_on_C2a=lv['A']['on']['C2a'], diff=round(lv[st]['off']['C2a'] - lv['A']['on']['C2a'], 5),
                                      own_on_C2a=lv[st]['on']['C2a']) for st in ('B1', 'B2', 'B2e', 'B3')}
    rep['guards3'] = guards2(rng)
    log('守り', {k: {p: (v[p]['pt'], v[p]['lo'], v[p]['hi'], v[p].get('reject_hit')) for p in v if p != 'E180_sib'} for k, v in rep['guards3'].items()})
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('書いた', pj)


# ---------------------------------------------------------------- 2×2 (知名度の 1 項)
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def pop_lane(l):
    P = pd.read_parquet(os.path.join(XR.FEAT_R, f'{l}.parquet'), columns=['molecule_id', 'key', 'pop'])
    P['molecule_id'] = P.molecule_id.astype(str)
    return P


def h_pop_lookup():
    P = pd.concat([pop_lane('h'), pop_lane('h_c1')], ignore_index=True)
    # h と h_c1 は同じ分子の (molecule_id, key) を両方に持つ (18,393 行)。pop は候補の構造だけで決まり両 lane で同じ値を assert して 1 つに
    g = P.assign(p=P['pop'].fillna(-9.0)).groupby(['molecule_id', 'key']).p.nunique()
    assert (g == 1).all(), ('h と h_c1 で pop が違う行', int((g > 1).sum()))
    P = P.drop_duplicates(['molecule_id', 'key'])
    ix =pd.Series(np.nan_to_num(P['pop'].values.astype(float), nan=0.0), index=pd.MultiIndex.from_arrays([P.molecule_id.values, P.key.values]))
    assert ix.index.is_unique
    return ix


def stage_pop_make():
    feats, _ = FA.feats_mono()
    FL = FA.lane_frames(feats)
    P0 = {}
    for l, F in FL.items():
        P = pop_lane(l); assert len(P) == len(F)
        K = pd.read_parquet(os.path.join(FX.F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key'])
        assert (P.molecule_id.values == K.molecule_id.astype(str).values).all() and (P.key.values == K.key.values).all(), (l, '行の順')
        P0[l] = np.nan_to_num(P['pop'].values.astype(float), nan=0.0)
    hp = h_pop_lookup()
    rep = {}
    for st in ('A', 'B1', 'B2'):
        d, p = arm_dir(st)
        for nm in names(p):
            AD = os.path.join(POPD, st, nm)
            if os.path.exists(os.path.join(AD, 'pred.pkl')):
                log('pop', nm, '済み'); continue
            ob = pickle.load(open(os.path.join(d, nm, 'oof.pkl'), 'rb'))
            ph = hp.reindex(pd.MultiIndex.from_arrays([pd.Series(ob['molecule_id']).astype(str).values, ob['key']])).values
            assert np.isfinite(ph).all(), (nm, 'H の OOF の行に pop が無い', int((~np.isfinite(ph)).sum()))
            oo = {s: (sig(ob['oof'][s][1] + W_POP * ph), ob['oof'][s][1] + W_POP * ph) for s in ob['oof']}
            pb = pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb'))
            err = float(np.max(np.abs(sig(pb['pred']['ev1'][7][1]) - pb['pred']['ev1'][7][0])))
            assert err < 1e-6, ('C の確率が sigmoid(raw) でない', nm, err)
            pred = {l: {s: (sig(pb['pred'][l][s][1] + W_POP * P0[l]), pb['pred'][l][s][1] + W_POP * P0[l]) for s in pb['seeds']} for l in pb['pred']}
            os.makedirs(AD, exist_ok=True)
            pickle.dump(dict(ob, oof=oo), open(os.path.join(AD, 'oof.pkl'), 'wb'))
            pickle.dump(dict(pred=pred, seeds=pb['seeds'], n_trees=pb['n_trees']), open(os.path.join(AD, 'pred.pkl'), 'wb'))
            rep[nm] = dict(n_oof=int(len(ph)), pop_pos_frac=round(float((ph > 0).mean()), 4))
    log('pop の腕', len(rep))


def stage_pop():
    pj = os.path.join(EV, 'pop2x2.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    stage_pop_make()
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    TAU = score_json()['tau']
    Rr = {}
    for st in ('A', 'B1', 'B2'):
        d, p = arm_dir(st)
        Rr[st] = XR.run_arms(E, ke, d, prefix=p)
        Rr[st + 'p'] = XR.run_arms(E, ke, os.path.join(POPD, st), prefix=p)
        log('run_arms', st)
    S = score_json()
    for st in ('A', 'B1', 'B2'):       # 土台の側は score.json と同じ点 (器の一致)
        assert abs(FX.lvx(Rr[st][2]['on'], {c: lay == c for c in FX.LAY})['D_EV1'] - S['levels'][st]['on']['D_EV1']) < 1e-12, st

    def pr(a, b, v='on'):
        return S2.pair_read(E, Rr[a][2][v], Rr[b][2][v], cells, lay, Rr[a][1][v], Rr[b][1][v], TAU)

    def inter(a, ap, b, bp, v='on'):
        # I = (a+pop − a) − (b+pop − b) を pair_read に x = a+pop + b、基準 = a + b+pop で渡す (差だけが読まれる)
        x = Rr[ap][2][v] + Rr[b][2][v]; y = Rr[a][2][v] + Rr[bp][2][v]
        XRx = {r: Rr[ap][1][v][r] + Rr[b][1][v][r] for r in SPL}; XRy = {r: Rr[a][1][v][r] + Rr[bp][1][v][r] for r in SPL}
        return S2.pair_read(E, x, y, cells, lay, XRx, XRy, TAU)
    rep = dict(prop='PROP-147', id='p147-s2 2×2 (知名度の 1 項)', w=W_POP,
               rule='PROP-145 の off の型: C の raw + w·pop0 (feat_r の pop、欠けは 0)、確率は sigmoid。θ は足した後の H の OOF で腕ごとの規則 (選び直し)',
               theta={st: {nm: dict(sel=v['theta_sel'], value=round(v['theta_value'], 4)) for nm, v in Rr[st][0].items()} for st in ('Ap', 'B1p', 'B2p')},
               levels={st: {v: FX.lvx(Rr[st][2][v], {c: lay == c for c in FX.LAY}) for v in ('on', 'off')} for st in Rr}, pairs={})
    for v in ('on', 'off'):
        rep['pairs'][v] = {'Apop-A': pr('Ap', 'A', v), 'B1pop-B1': pr('B1p', 'B1', v), 'B2pop-B2': pr('B2p', 'B2', v),
                           'B2pop-B1pop': pr('B2p', 'B1p', v), 'B2pop-Apop': pr('B2p', 'Ap', v), 'B2pop-A': pr('B2p', 'A', v),
                           'I_B2': inter('B2', 'B2p', 'A', 'Ap', v), 'I_B1': inter('B1', 'B1p', 'A', 'Ap', v),
                           'I_B2vsB1': inter('B2', 'B2p', 'B1', 'B1p', v)}
    e1ok = S2.partner_top1_correct(ke)
    rep['guard_counts'] = {st: S2.guard_rec(Rr[st][3], lay, e1ok) for st in ('Ap', 'B1p', 'B2p')}
    pm = pd.read_parquet(PM)
    for st in ('Ap', 'B1p', 'B2p'):
        pm[f'{st}_on'] = Rr[st][2]['on']; pm[f'{st}_off'] = Rr[st][2]['off']
    pm.to_parquet(os.path.join(FB.OUTB, 'ev1_s2_pop.parquet'), index=False)
    rep['per_mol'] = os.path.relpath(os.path.join(FB.OUTB, 'ev1_s2_pop.parquet'), MAIN)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('2x2', {k: (x['D_EV1x']['pt'], x['D_EV1x']['lo'], x['D_EV1x']['hi']) for k, x in rep['pairs']['on'].items()})


# ---------------------------------------------------------------- G3′
def boot2(v, rng):
    bs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return dict(n_mol=int(len(v)), pt=round(float(v.mean()), 5), ci95=[round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
                n_up=int((v > 1e-9).sum()), n_down=int((v < -1e-9).sum()))


def stage_g3p():
    import lightgbm as lgb
    pj = os.path.join(EV, 'g3p.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    TH = thetas(('B2',))
    FB.bind('B2', out=os.path.join(FB.OUTB, '_g3p'), ev=os.path.join(FB.OUTB, '_g3p', 'ev'))
    feats, _ = FA.feats_mono(); assert feats[-1] == 'stk' and len(feats) == 156
    base = FB._lf0(feats[:-1])
    lanes = G3L + ['mb32']
    W = {}
    for l in lanes:
        Wm = pd.read_parquet(os.path.join(XR.E1W_R, f'{l}_w.parquet')); Ws = pd.read_parquet(os.path.join(P145W, f'{l}_rs_w.parquet'))
        K = pd.read_parquet(os.path.join(FX.F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key'])
        for Wd in (Wm, Ws):
            Wd['molecule_id'] = Wd.molecule_id.astype(str)
            assert len(Wd) == len(K) == len(base[l]) and (Wd.molecule_id.values == K.molecule_id.astype(str).values).all() and (Wd.key.values == K.key.values).all(), (l, '行の順')
        W[l] = dict(m=Wm, s=Ws, stk_m=FB.stk_q(Wm), stk_s=FB.stk_q(Ws), z_m=FB.stkz_q(Wm), z_s=FB.stkz_q(Ws))
    rng = np.random.default_rng(147)
    rep = dict(prop='PROP-147', id='p147-s2 G3′', rule='rule.json の addenda p147-rule-g3p', lanes={}, theta={nm: TH[nm]['theta_value'] for nm in TH})
    # 窓の行の点の水準 (C に依らない)
    pa, pb = [], []
    for l in lanes:
        Wm, Ws = W[l]['m'], W[l]['s']
        both = Wm.e1_raw.notna().values & Ws.e1_raw.notna().values
        a, b = Wm.e1_raw.values[both], Ws.e1_raw.values[both]
        rep['lanes'][l] = dict(present_m=round(float(Wm.e1_raw.notna().mean()), 4), present_s=round(float(Ws.e1_raw.notna().mean()), 4),
                               present_agree=round(float((Wm.e1_raw.notna() == Ws.e1_raw.notna()).mean()), 4),
                               smd=round(float((b.mean() - a.mean()) / a.std()), 4),
                               stk_same_frac=round(float(np.mean(np.isclose(np.nan_to_num(W[l]['stk_m'], nan=-1), np.nan_to_num(W[l]['stk_s'], nan=-1)))), 4))
        if l in G3L:
            pa.append(a); pb.append(b)
    a, b = np.concatenate(pa), np.concatenate(pb)
    rep['mm2a_window_smd'] = round(float((b.mean() - a.mean()) / a.std()), 4)
    # 主の形 (順位): 保存の B2 の 10 本 × 8 seed
    dd = {l: {g: [] for g in ('on', 'off', 'on_s7', 'off_s7')} for l in lanes}
    ident = 0.0
    for nm in names('B2'):
        pr0 = pickle.load(open(os.path.join(ARMS_B, nm, 'pred.pkl'), 'rb'))
        BST = {sd: lgb.Booster(model_file=os.path.join(ARMS_B, nm, 'models', f'{nm}_crossonly_s{sd}.txt')) for sd in pr0['seeds']}
        for l in lanes:
            ke = sorted(set(FX.fe_lane(l).molecule_id))
            Fm = base[l].assign(stk=W[l]['stk_m'])[feats]; Fs = base[l].assign(stk=W[l]['stk_s'])[feats]
            pm = {sd: (b_.predict(Fm), b_.predict(Fm, raw_score=True)) for sd, b_ in BST.items()}
            ps = {sd: (b_.predict(Fs), b_.predict(Fs, raw_score=True)) for sd, b_ in BST.items()}
            ident = max(ident, max(float(np.abs(pm[sd][1] - pr0['pred'][l][sd][1]).max()) for sd in pm))
            for tag, n in (('', 8), ('_s7', 1)):
                am = FX.agg_arm(nm, TH[nm]['theta_value'], ke, n=n, lane=l, pr=dict(seeds=pr0['seeds'], n_trees=pr0['n_trees'], pred={l: pm}))
                as_ = FX.agg_arm(nm, TH[nm]['theta_value'], ke, n=n, lane=l, pr=dict(seeds=pr0['seeds'], n_trees=pr0['n_trees'], pred={l: ps}))
                for g in ('on', 'off'):
                    dd[l][g + tag].append(np.asarray(as_[g]) - np.asarray(am[g]))
        log('G3′ 順位', nm, 'ident maxabs', ident)
    assert ident < 1e-9, ('保存の pred と当て直しが合わない (窓の列・行の順)', ident)
    rep['ident_saved_pred_maxabs'] = ident
    # z の形 (記述): B2z を seed 7・B2 の木の数で 10 本
    FB.bind('B2z', out=os.path.join(FB.OUTB, '_g3p'), ev=os.path.join(FB.OUTB, '_g3p', 'ev'))
    fz, mvz = FA.feats_mono(); assert fz[-1] == 'stkz' and fz[:-1] == feats[:-1]
    zinfo = {}
    for g in ('z_on', 'z_off'):
        for l in lanes:
            dd[l][g] = []
    for nm in names('B2'):
        nz = nm.replace('B2_', 'B2z_')
        n = int(pickle.load(open(os.path.join(ARMS_B, nm, 'pred.pkl'), 'rb'))['n_trees'])
        T, C, info = FB.build_T_b(nz)
        bst = FA.train(T, fz, mvz, 7, n, dict(info.get('t_layer', {})))
        assert bst.current_iteration() == n
        os.makedirs(os.path.join(FB.OUTB, '_g3p', 'B2z'), exist_ok=True)
        bst.save_model(os.path.join(FB.OUTB, '_g3p', 'B2z', f'{nz}_s7.txt'))
        zinfo[nz] = dict(n_trees=n, n_rows=int(len(T)), stkz_present=round(float(np.isfinite(T.stkz.values).mean()), 4))
        for l in lanes:
            ke = sorted(set(FX.fe_lane(l).molecule_id))
            Fm = base[l].assign(stkz=W[l]['z_m'])[fz]; Fs = base[l].assign(stkz=W[l]['z_s'])[fz]
            pm = {7: (bst.predict(Fm), bst.predict(Fm, raw_score=True))}; ps = {7: (bst.predict(Fs), bst.predict(Fs, raw_score=True))}
            am = FX.agg_arm(nz, TH[nm]['theta_value'], ke, n=1, lane=l, pr=dict(seeds=[7], n_trees=n, pred={l: pm}))
            as_ = FX.agg_arm(nz, TH[nm]['theta_value'], ke, n=1, lane=l, pr=dict(seeds=[7], n_trees=n, pred={l: ps}))
            dd[l]['z_on'].append(np.asarray(as_['on']) - np.asarray(am['on'])); dd[l]['z_off'].append(np.asarray(as_['off']) - np.asarray(am['off']))
        log('G3′ z', nz, zinfo[nz])
    rep['B2z'] = zinfo
    for l in lanes:
        rep['lanes'][l]['d'] = {g: boot2(np.mean(v, 0), rng) for g, v in dd[l].items()}
    rep['mm2a_pooled'] = {g: boot2(np.concatenate([np.mean(dd[l][g], 0) for l in G3L]), rng) for g in dd[G3L[0]]}
    mm = rep['mm2a_pooled']
    blk = mm['on']['pt'] <= -0.010
    fix = abs(mm['on']['pt']) >= 0.005 or abs(rep['mm2a_window_smd']) >= 0.2
    rep.update(block=bool(blk), needs_fix=bool(fix), verdict='block' if blk else ('needs_fix' if fix else 'ok'),
               lines=dict(block='主の形の d (守りつき) の点 <= −0.010', needs_fix='|d| >= 0.005 か 窓の行の |SMD| >= 0.2'))
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('G3′', rep['verdict'], {g: (v['pt'], v['ci95']) for g, v in mm.items()}, 'smd', rep['mm2a_window_smd'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['side', 'pop', 'g3p'])
    a = ap.parse_args()
    dict(side=stage_side, pop=stage_pop, g3p=stage_g3p)[a.stage]()
