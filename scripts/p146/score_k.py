"""PROP-146 段 1-1 の判定の器 `p146-s1` (.venv、CPU)。p146-rule (rules.json) の規則で NPUX5+守り − NPX5+守り を D_EV1^x で読む。
137 の fit_x.combine (2 本) を K 割り (5 本) に、136 の s3_guard_rm.run_npx (相手 = R_m の窓) を K5 の割り 2 つに広げた形。

採点 (rules.json の scoring): 分子ごとに、その割りの 5 本の C のうち「学習側 ∪ near (台帳の割りの全部の学習側で数えた k5_seal_sets)」に
入らない C の RR の平均 (491 の分子は採点側の 1 本、C2・守りは 5 本の平均)。2 割りを平均。両腕で同じ割り・同じ fold・同じ分子。
θ は腕と本ごとに fit_x.theta_of (137 の stage_guard の規則)。選んだ分位が同じ位置の両腕で違えば、NPUX5 を NPX5 の分位にそろえた変種を併記。
s = √(se² + τ² + SD_rep²/2) (se: judge_arms.pair の塊の bootstrap、C1 の塊は K5 の群。τ: p137-s0/kagg の tau、D は床 0.0011 を下限。
SD_rep: 2 割りの差の SD、D は下限 0.0011)。

  --stage s1 [--dry r1f0] : 判定 (evidence p146-s1/s1.json、分子ごとの表は data/processed/p146/s1/)。--dry は 1 本の対だけで配線を確かめる (書かない)
usage: PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p146/score_k.py --stage s1
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_k as K  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FX, FA, R, XR, JA = K.FX, K.FA, K.R, K.XR, K.FX.JA
ROOT, MAIN = K.ROOT, K.MAIN
assert not K.PRE_RULE, 'p146-rule の前は判定しない'
RULE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p146-rule/rules.json')))
SPL = ('r1', 'r2'); FOLDS = range(5); ARMS = ('NPX5', 'NPUX5')
VARS = ('on', 'q50', 'off', 'aligned')
FLOOR_D, SDREP_MIN = 0.0011, 0.0011
TIE = RULE['read']['tie_line']
OUTS = os.path.join(MAIN, 'processed/p146/s1')
EVS = os.path.join(ROOT, 'experiments/evidence/p146-s1')
T0 = time.time()


def log(*a):
    print(f'[p146 score_k {time.time() - T0:.0f}s]', *a, flush=True)


def recipe_sha_now():
    feats, mv = FA.feats_mono()
    import hashlib
    return hashlib.sha256(json.dumps(dict(features=list(feats), mono=[int(x) for x in mv]), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cells_of(E, mk):
    cells = FX.s1_cells(E, mk)
    for b in ('ref>100', 'ref11-100', 'ref<=10'):
        for g in ('unused', 'C1'):
            m = mk[g] & (E.c1_ref.values == b)
            if m.any():
                cells[f'{g}|{b}'] = (m, 'C1')
    cells['unused_nontest'] = (mk['unused'] & mk['nontest'], 'C1')
    assert cells['unused_nontest'][0].sum() == 177
    return cells


def points(x, a, cells, lay):
    d = x - a
    o = {c: float(d[m].mean()) for c, (m, _) in cells.items()}
    W = FX.F4.W
    o['D_EV1x'] = float(sum(W[c] * d[lay == c].mean() for c in W))
    o['D_C2'] = float(0.3 * o['C2a'] + 0.3 * o['C2b'])
    return o


def arm_fold(nm, E, ke, C, near, TH, align_sel=None):
    """1 本の C の RR (守りつき・q50・なし・そろえた変種) と発火・上書き、採点してよい旗"""
    th = TH[nm]
    pr = FX.load_pred(nm)
    a = FX.agg_arm(nm, th['theta_value'], ke, pr=pr)
    q = a if th['theta_q50'] == th['theta_value'] else FX.agg_arm(nm, th['theta_q50'], ke, pr=pr)
    al = a
    if align_sel is not None and th['theta_sel'] != align_sel:
        al = FX.agg_arm(nm, th['grid'][FX.TL.index(align_sel)], ke, pr=pr)
    use = ~np.isin(E.key.values, list(set(C.train_keys) | set(near)))
    js = json.load(open(os.path.join(K.EVK, 'arms', f'{nm}.json')))
    learned = set(C.train_keys) & (set(R.np_keys()) if nm.startswith('NPX5') else set(R.learnable_keys_p146())) & pool_keys()
    for fn in list(js['models'])[:8]:
        R.assert_scorable(os.path.join(K.OUTK, 'arms', nm, 'models', fn), set(E.key.values[use]), learned=learned, near=set(near),
                          where=f'p146 s1 {nm}')
    return dict(on=a['on'], q50=q['on'], off=a['off'], aligned=al['on'], fire=a['fire'], p0=a['p0'], use=use, n_trees=a['n_trees'],
                pr=pr)


_PK = {}


def pool_keys():
    if 'k' not in _PK:   # fit_k.build_T_k と同じ: 学んだ key = 学習側 ∩ 問いの行がある key (使えない問い 2 は学ばない)
        _PK['k'] = set(pd.read_parquet(os.path.join(K.OUTK, 'pool_rows.parquet'), columns=['np_key']).np_key)
    return _PK['k']


def combine_k(rrs, uses):
    U = np.vstack(uses).astype(float)
    assert (U.sum(0) > 0).all(), ('どの C でも採点できない分子', int((U.sum(0) == 0).sum()))
    return (np.vstack(rrs) * U).sum(0) / U.sum(0)


def stage_s1(dry=None):
    pj = os.path.join(EVS, 's1.json')
    if not dry:
        assert not os.path.exists(pj), pj
    rsha = recipe_sha_now()
    assert rsha == RULE['base']['recipe_sha'], ('測る C の作りの sha が p146-rule の土台と違う', rsha)
    XR.S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame()
    lay = E.layer.values
    ks = K.k5().set_index('key')
    c1 = lay == 'C1'
    assert E.key[c1].isin(ks.index).all()
    E['cl'] = np.where(c1, 'k5:' + E.key.map(ks.grp).astype(str), E.cl.astype(str))   # C1 の bootstrap の塊 = K5 の群
    cells = cells_of(E, mk)
    nearK = K.k5_near()['near']
    TH, RECS = {}, {}
    XRk = {a: {v: {} for v in VARS} for a in ARMS}
    spl = [dry[:2]] if dry else SPL
    fol = [int(dry[3:])] if dry else list(FOLDS)
    for r in spl:
        rr = {a: {v: [] for v in VARS} for a in ARMS}; uu = {a: [] for a in ARMS}
        for f in fol:
            C = K.cross_k(f'p146-u5-{r}', f)
            nn = nearK[f'p146-u5-{r}/f{f}']
            for a in ARMS:
                nm = f'{a}_{r}_f{f}'
                assert set(json.load(open(os.path.join(K.EVK, 'arms', f'{nm}.json')))['near']) == set(nn), nm
                TH[nm] = FX.theta_of(os.path.join(K.OUTK, 'arms', nm, 'oof.pkl'))
            sel_x = TH[f'NPX5_{r}_f{f}']['theta_sel']
            for a in ARMS:
                nm = f'{a}_{r}_f{f}'
                o = arm_fold(nm, E, ke, C, nn, TH, align_sel=sel_x if a == 'NPUX5' else None)
                for v in VARS:
                    rr[a][v].append(o[v])
                uu[a].append(o['use'])
                RECS[nm] = dict(fire_rate={c: float(o['fire'][(lay == c) & o['use']].mean()) for c in FX.LAY},
                                overwrite={c: int(((o['p0'] == 1) & o['fire'] & o['use'])[lay == c].sum()) for c in FX.LAY},
                                n_scored=int(o['use'].sum()), n_trees=o['n_trees'])
                log('C', nm, TH[nm]['theta_sel'], round(TH[nm]['theta_value'], 4), RECS[nm]['overwrite'])
        for a in ARMS:
            for v in VARS:
                XRk[a][v][r] = combine_k(rr[a][v], uu[a]) if not dry else np.where(uu[a][0], rr[a][v][0], np.nan)
    if dry:
        m = ~np.isnan(XRk['NPX5']['on'][spl[0]])
        d = {c: float(np.nanmean((XRk['NPUX5']['on'][spl[0]] - XRk['NPX5']['on'][spl[0]])[mm & m])) for c, (mm, _) in cells.items()
             if c in ('np', 'unused', 'C2a', 'C2b')}
        log('dry (書かない、1 本の対の配線だけ)', dry, 'n_scored', int(m.sum()), {k: round(v, 4) for k, v in d.items()})
        return
    XB = {a: {v: np.mean([XRk[a][v][r] for r in SPL], 0) for v in VARS} for a in ARMS}
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = dict(on=KG['tau']['on'], q50=KG['tau']['on'], aligned=KG['tau']['on'], off=KG['tau']['off'])
    res = {}
    for v in VARS:
        x, a_ = XB['NPUX5'][v], XB['NPX5'][v]
        pt = points(x, a_, cells, lay)
        PER = {'X': np.vstack([x] * 2), 'A': np.vstack([a_] * 2)}
        full = JA.pair(E, PER, 'X', 'A')
        se = {c: full[c]['se'] for c in FX.LAY}
        se['D_EV1x'] = full['D_EV1']['se']; se['D_C2'] = float(np.hypot(0.3 * se['C2a'], 0.3 * se['C2b']))
        nn_ = {c: int(full[c]['n']) for c in FX.LAY}; nn_['D_EV1x'] = int(len(E)); nn_['D_C2'] = int(np.isin(lay, ['C2a', 'C2b']).sum())
        for c, (m, ly) in cells.items():
            if c in FX.LAY:
                continue
            q = JA.pair(E, PER, 'X', 'A', mask=m, cells=(ly,))[ly]
            se[c] = q['se']; nn_[c] = int(q['n'])
        sp = {r: points(XRk['NPUX5'][v][r], XRk['NPX5'][v][r], cells, lay) for r in SPL}
        ci = {}
        for c in pt:
            sd = float(np.std([sp[r][c] for r in SPL], ddof=1))
            if c == 'D_C2':
                tau = float(np.hypot(0.3 * TAU[v]['C2a'], 0.3 * TAU[v]['C2b']))
            else:
                k_, _pv = FX.tau_key(c if not c.startswith(('unused|', 'C1|', 'unused_nontest')) else
                                     ('unused' if c.startswith('unused') else 'C1'))
                tau = float(TAU[v][k_])
            if c == 'D_EV1x':
                tau = max(tau, FLOOR_D); sd = max(sd, SDREP_MIN)
            s = float(np.sqrt(se[c] ** 2 + tau ** 2 + sd ** 2 / 2))
            ci[c] = dict(pt=round(pt[c], 5), lo=round(pt[c] - 1.96 * s, 5), hi=round(pt[c] + 1.96 * s, 5), s=round(s, 6), se=round(se[c], 6),
                         tau=round(tau, 6), sd_rep=round(sd, 6), n=nn_.get(c), by_split={r: round(sp[r][c], 5) for r in SPL})
        dx = ci['D_EV1x']
        verdict = 'positive' if dx['lo'] > 0 and dx['pt'] >= TIE else ('rejected' if dx['hi'] < 0 else 'tie')
        res[v] = dict(cells=ci, verdict=verdict, lb_stage1='stop' if dx['hi'] < 0 else 'go',
                      level=dict(NPUX5=FX.lvx(x, {k: m for k, (m, _) in cells.items()}), NPX5=FX.lvx(a_, {k: m for k, (m, _) in cells.items()})))
        log(v, verdict, {c: (ci[c]['pt'], ci[c]['hi']) for c in ('D_EV1x', 'np', 'unused', 'test', 'C2a', 'C2b')})
    m = res['on']['cells']
    S2 = dict(D_pt_ge0=bool(m['D_EV1x']['pt'] >= 0), np_hi_ge0=bool(m['np']['hi'] >= 0), test314_pt_ge0=bool(m['test']['pt'] >= 0),
              recipe_measured_eq_base=bool(rsha == RULE['base']['recipe_sha']), recipe_nb='段 2 の NB で照らす (未)')
    S2['handset_ok'] = all(v for k, v in S2.items() if isinstance(v, bool))
    # ---- 上書き・θ
    ow = {a: {c: float(np.mean([RECS[f'{a}_{r}_f{f}']['overwrite'][c] for r in SPL for f in FOLDS])) for c in FX.LAY} for a in ARMS}
    ows = {a: {c: int(sum(RECS[f'{a}_{r}_f{f}']['overwrite'][c] for r in SPL for f in FOLDS)) for c in FX.LAY} for a in ARMS}
    thr = {nm: dict(sel=t['theta_sel'], value=round(t['theta_value'], 4), q50=round(t['theta_q50'], 4), fb=t['theta_fallback']) for nm, t in TH.items()}
    sel_diff = [f'{r}_f{f}' for r in SPL for f in FOLDS if TH[f'NPX5_{r}_f{f}']['theta_sel'] != TH[f'NPUX5_{r}_f{f}']['theta_sel']]
    # ---- 守り 3 つ (記録): 10 本の C の RR の平均の差
    G = FX.F4.guard_frame(); g3 = {}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l]); Gl = G[G.new_lane == l]
        vv = {}
        for a in ARMS:
            xs_on, xs_off = [], []
            for r in SPL:
                for f in FOLDS:
                    nm = f'{a}_{r}_f{f}'
                    b = FX.agg_arm(nm, TH[nm]['theta_value'], kl, lane=l)
                    xs_on.append(b['on']); xs_off.append(b['off'])
            vv[a] = (np.mean(xs_on, 0), np.mean(xs_off, 0))
        for c in sorted(set(Gl.layer)):
            mm = (Gl.layer == c).values
            g3[f'{l}|{c}'] = dict(n=int(mm.sum()), on=round(float((vv['NPUX5'][0] - vv['NPX5'][0])[mm].mean()), 5),
                                  off=round(float((vv['NPUX5'][1] - vv['NPX5'][1])[mm].mean()), 5),
                                  lvl_NPX5_on=round(float(vv['NPX5'][0][mm].mean()), 5))
        log('守り', l)
    # ---- 遠い帯 (§4.0.3、記述)
    from casmi import farband as FB
    PM = E[['molecule_id', 'layer', 'source']].copy()
    for a in ARMS:
        for v in VARS:
            PM[f'{a}_{v}'] = XB[a][v]
    fb = FB.band_contrast(PM.copy(), 'NPUX5_on', 'NPX5_on', d_ev1_verdict=res['on']['verdict'])
    # ---- 予言 (i)〜(iv)
    flo = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/floor.json')))['floor_rms']['on']
    pm136 = pd.read_parquet(os.path.join(MAIN, 'processed/p136/s3_4/ev1_s3_4.parquet')).set_index('molecule_id').reindex(E.molecule_id)
    lvl_npx5_np = float(XB['NPX5']['on'][mk['np']].mean()); lvl_npxR_np = float(pm136.R.values[mk['np']].mean())
    g = lambda c: m.get(c, {}).get('pt')  # noqa: E731
    pred = {
        '(i)': dict(unused=g('unused'), ref11_100=g('unused|ref11-100'), ref_gt100=g('unused|ref>100'), ref_le10=g('unused|ref<=10'),
                    nontest177=g('unused_nontest'), test73=g('unused_test'),
                    hit=bool(g('unused') > 0 and g('unused_nontest') > g('unused_test') and
                             g('unused|ref11-100') >= max(x for x in (g('unused|ref>100'), g('unused|ref<=10')) if x is not None))),
        '(ii)': dict(C1_ref_le10=g('C1|ref<=10'), unused_test73=g('unused_test'),
                     hit=bool(g('C1|ref<=10') >= 0 and g('unused_test') >= 0)),
        '(iii)': dict(np=g('np'), C2a=g('C2a'), C2b=g('C2b'), floor=dict(np=flo['np'], C2a=flo['C2a'], C2b=flo['C2b']),
                      overwrite_sum=ows, overwrite_diff={c: ows['NPUX5'][c] - ows['NPX5'][c] for c in FX.LAY},
                      hit=bool(abs(g('np')) <= flo['np'] and abs(g('C2a')) <= flo['C2a'] and abs(g('C2b')) <= flo['C2b'] and
                               all(abs(ows['NPUX5'][c] - ows['NPX5'][c]) <= 3 for c in FX.LAY))),
        '(iv)': dict(NPX5_np=lvl_npx5_np, NPX_R_np=lvl_npxR_np, d=lvl_npx5_np - lvl_npxR_np, floor=flo['np'],
                     hit=bool(lvl_npx5_np >= lvl_npxR_np - flo['np']))}
    rep = dict(prop='PROP-146', id='p146-s1', stage='段 1-1 交差の判定 (NPUX5+守り − NPX5+守り、D_EV1^x)', rule=dict(
        rules_sha=FX.file_sha(os.path.join(ROOT, 'experiments/evidence/p146-rule/rules.json')), recipe_sha=rsha),
        main=res['on'], verdict=res['on']['verdict'], lb_stage1=res['on']['lb_stage1'], S2_handset=S2,
        q50=res['q50'], aligned=res['aligned'], noguard=res['off'], theta=thr, theta_sel_differs=sel_diff,
        overwrite_mean_per_C=ow, overwrite_sum=ows, guard_rec=RECS, guards3=g3,
        farband=dict(summary=FB.summary_line(fb), D_far=fb.get('D_far'), reading=fb.get('reading'), F_minus_A=fb.get('F_minus_A'),
                     cells={c: fb['cells'][c] for c in ('C2a', 'C2b') if c in fb.get('cells', {})}),
        predictions=pred, floor=flo, n_trees={nm: v['n_trees'] for nm, v in RECS.items()}, secs=round(time.time() - T0, 1))
    os.makedirs(OUTS, exist_ok=True); os.makedirs(EVS, exist_ok=True)
    for a in ARMS:
        for v in VARS:
            for r in SPL:
                PM[f'{a}_{v}_{r}'] = XRk[a][v][r]
    PM.to_parquet(os.path.join(OUTS, 'ev1_s1.parquet'), index=False)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('s1.json', rep['verdict'], rep['lb_stage1'], S2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['s1'])
    ap.add_argument('--dry')
    g = ap.parse_args()
    stage_s1(g.dry)
