"""PROP-136 段 3 S3-2 (§2.6、p136-rule-s3 の s3_2_stop): 137 の保存の C (交差の NPX 10 本・NP_full) と p134 の δ_O の C はそのままにして、
守りの相手だけを R_m の engine 1 の 1 位 (data/processed/p136/e1_up1_m/<lane>_w.parquet、H と h_c1 は ranker_m の塊の OOF) に替える。
C の学び直しなし、CPU 数分。

  1. identity (相手 O): 137 の fit_x の器 (theta_of・agg_arm・combine) を p134/e1_up1 の相手で回し、137 の保存の s1/res.pkl の
     XB (on・q50・off)・θ (TH) と全分子・全桁で一致 (assert)。NP_full は p137-s2/s2.json の読みの点と一致 (assert)
  2. 相手 R_m: guard.E1W を p136/e1_up1_m に束縛し直し、器の cache を空けて同じ規則で θ を選び直す (C ごとに H の OOF の gap の格子)。
     θ の分位が 137 (相手 O) と違う C は「相手 O の分位にそろえた変種」(aligned) を併記
  3. 主 (S3-2 の線): NPX@相手R_m+守り − NPX@相手O+守り の D_EV1^x の paired 差、s = sqrt(SE_boot^2 + τ^2 + SD_split^2/5)
     (τ は 137 の kagg.json の on を借りる [上側])。hi_s の上端 < 0 なら S3-3 の前に司令へ
  4. 層ごとの守りの数 (C 10 本の平均): 発火・上書き (C の 1 位が正解 ∧ 発火)・救い (C の 1 位が誤り ∧ 発火 ∧ 相手の 1 位が正解)・RR の上げ下げ
  5. 記述: NP_full の (m-out) の差 (1,327 分子)・δ_O (p134-base の 8 本、θ は p134 の q50 のまま) の D_EV1 の差・守り 3 つ (MM2-A・MB32・E180)
出力: experiments/evidence/p136-s3/s3_2.json、分子ごとの表 data/processed/p136/s3_2/ev1_s3_2.parquet (git 外、遠い帯の CLI の入力)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/s3_guard_rm.py
"""
import json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137'))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402  (scripts/p137/fit_x.py、読むだけ: 137 の保存物は書かない)
import guard as GD  # noqa: E402  (scripts/p134/guard.py)

assert GD.__file__.endswith('scripts/p134/guard.py'), GD.__file__
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
E1W_O = GD.E1W
E1W_R = os.path.join(MAIN, 'processed/p136/e1_up1_m')
assert os.path.realpath(E1W_O) == os.path.join(MAIN, 'processed/p134/e1_up1'), E1W_O
EVO = os.path.join(ROOT, 'experiments/evidence/p136-s3'); PJ = os.path.join(EVO, 's3_2.json')
PMD = os.path.join(MAIN, 'processed/p136/s3_2')
SPL, LAY, VARS, TL = FX.SPL, FX.LAY, FX.VARS, FX.TL
T0 = time.time()


def log(*a):
    print(f'[p136 s3-2 {time.time()-T0:.0f}s]', *a, flush=True)


def set_partner(path):
    GD.E1W = path
    FX._FE.clear(); FX._HX.clear()


def partner_top1_correct(ke, lane='ev1'):
    Fe = FX.fe_lane(lane)
    ok = set(Fe.molecule_id[(Fe.e1_rank == 1).values & Fe.y.astype(bool).values])
    return np.isin(np.array(ke), list(ok))


def run_npx(E, ke, TH_fixed=None, align_to=None):
    """NPX の 10 本 (相手は今の束縛)。TH_fixed があればその θ、無ければ規則で選ぶ。align_to = 相手 O の TH (分位をそろえた変種)"""
    ss = FX.seal_sets()['near']
    TH = {}; XR = {v: {} for v in VARS + ('aligned',)}; REC = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            TH[nm] = TH_fixed[nm] if TH_fixed else FX.theta_of(os.path.join(FX.OUT, 'arms', nm, 'oof.pkl'))
            pr = FX.load_pred(nm)
            a = FX.agg_arm(nm, TH[nm]['theta_value'], ke, pr=pr)
            q = a if TH[nm]['theta_q50'] == TH[nm]['theta_value'] else FX.agg_arm(nm, TH[nm]['theta_q50'], ke, pr=pr)
            al = a
            if align_to is not None and TH[nm]['theta_sel'] != align_to[nm]['theta_sel']:
                al = FX.agg_arm(nm, TH[nm]['grid'][TL.index(align_to[nm]['theta_sel'])], ke, pr=pr)
            rr[h] = dict(on=a['on'], q50=q['on'], off=a['off'], aligned=al['on'], fire=a['fire'], p0=a['p0'])
        for v in VARS + ('aligned',):
            XR[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        REC[r] = (rr, u0, u1)
    XB = {v: np.mean([XR[v][r] for r in SPL], 0) for v in XR}
    return TH, XR, XB, REC


def guard_rec(REC, lay, e1ok):
    """C 10 本 (採点した分子) の層ごとの数の平均"""
    acc = {}
    for r, (rr, u0, u1) in REC.items():
        for h, u in ((0, u0), (1, u1)):
            a = rr[h]; f = a['fire'] & u; c_ok = a['p0'] == 1
            for c in LAY:
                k = lay == c
                d = dict(n=int((k & u).sum()), fire=int((f & k).sum()), overwrite=int((f & c_ok & k).sum()),
                         rescue=int((f & ~c_ok & e1ok & k).sum()), up=int(((a['on'] > a['off']) & u & k).sum()),
                         down=int(((a['on'] < a['off']) & u & k).sum()), partner_top1_ok=int((e1ok & u & k).sum()))
                for x, y in d.items():
                    acc.setdefault(c, {}).setdefault(x, []).append(y)
    return {c: {x: round(float(np.mean(y)), 2) for x, y in v.items()} for c, v in acc.items()}


def pair_read(E, x, a, cells, lay, XRx=None, XRa=None, tau=None, mask=None):
    """x − a の点・SE_boot (JA.pair、塊の bootstrap)・SD_split・s。cells は FX.s1_cells の形"""
    JA = FX.JA
    pt = FX.s1_points(x, a, cells, lay)
    PER = {'X': np.vstack([x] * 2), 'A': np.vstack([a] * 2)}
    full = JA.pair(E, PER, 'X', 'A') if mask is None else JA.pair(E, PER, 'X', 'A', mask=mask)
    se = {c: full[c]['se'] for c in LAY}; se['D_EV1x'] = full['D_EV1']['se']
    mo = JA.pair(E, PER, 'X', 'A', mask=~cells['np'][0])
    se['D_EV1_mout'] = mo['D_EV1']['se']
    for c in ('np', 'unused'):
        se[c] = JA.pair(E, PER, 'X', 'A', mask=cells[c][0], cells=('C1',))['C1']['se']
    out = {}
    for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout'):
        sd = float(np.std([FX.s1_points(XRx[r], XRa[r], cells, lay)[c] for r in SPL], ddof=1)) if XRx else 0.0
        t = tau.get(c, 0.0) if tau else 0.0
        s = float(np.sqrt(se[c] ** 2 + t ** 2 + sd ** 2 / 5))
        out[c] = dict(pt=round(pt[c], 5), se=round(se[c], 6), tau=round(t, 6), sd_split=round(sd, 6), s=round(s, 6),
                      lo=round(pt[c] - 1.96 * s, 5), hi=round(pt[c] + 1.96 * s, 5))
    out['by_split'] = {r: round(FX.s1_points(XRx[r], XRa[r], cells, lay)['D_EV1x'], 5) for r in SPL} if XRx else None
    return out


def main():
    assert not os.path.exists(PJ), PJ
    os.makedirs(EVO, exist_ok=True); os.makedirs(PMD, exist_ok=True)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    X137 = pickle.load(open(os.path.join(FX.S1D, 'res.pkl'), 'rb'))
    KG = json.load(open(os.path.join(FX.EV, 'kagg.json')))
    tau_on = KG['tau']['on']
    TAU = {c: tau_on[FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    rep = dict(prop='PROP-136', id='p136-s3-2', stage='段 3 S3-2 (C の学び直しなし、守りの相手だけ R_m)', rule='experiments/evidence/p136-rule-s3/rules_s3.json',
               partner=dict(O=os.path.relpath(E1W_O, MAIN), R_m=os.path.relpath(E1W_R, MAIN)),
               tau=dict(src='p137-s0/kagg.json の tau.on を借りた (NPX − A′ の C の seed の揺れ。同じ C で相手だけ替える対では打ち消す分だけ上側)', v=TAU))
    # ---- 1. identity (相手 O)
    set_partner(E1W_O)
    TH_O, XR_O, XB_O, REC_O = run_npx(E, ke)
    for nm, t in TH_O.items():
        s = X137['TH'][nm]
        assert t['theta_sel'] == s['theta_sel'] and abs(t['theta_value'] - s['theta_value']) < 1e-12, (nm, t['theta_sel'], s['theta_sel'])
    idn = {v: float(np.abs(XB_O[v] - X137['XB'][v]).max()) for v in VARS}
    assert all(x < 1e-12 for x in idn.values()), idn
    e1ok_O = partner_top1_correct(ke)
    pA = FX.load_pred('A_prime')
    A_O = FX.agg_arm('A_prime', FX.THETA_A, ke, pr=pA)
    assert np.abs(A_O['on'] - X137['A']['on']).max() < 1e-12
    # NP_full (相手 O): p137-s2 の点と一致
    NPK = FX.R.np_keys(); NF = set(FX.seal_sets()['near_full'])
    keys = E.key.values
    ok = ~mk['np'] & ~np.isin(keys, list(NF)); assert ok.sum() == 1327
    pN = FX.load_pred('NP_full')
    THN_O = FX.theta_of(os.path.join(FX.OUT, 'arms', 'NP_full', 'oof.pkl'))
    N_O = FX.agg_arm('NP_full', THN_O['theta_value'], ke, pr=pN)
    S2 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s2/s2.json')))
    W = FX.F4.W
    d2 = {c: float((N_O['on'] - A_O['on'])[(lay == c) & ok].mean()) for c in LAY}
    dm = float(sum(W[c] * d2[c] for c in W))
    assert abs(dm - S2['read']['on']['D_EV1_mout']['pt']) < 1e-5, (dm, S2['read']['on']['D_EV1_mout']['pt'])
    rep['identity'] = dict(npx_XB_maxabs=idn, theta_same=True, A_prime_same=True, NP_full_D_EV1_mout=round(dm, 5),
                           note='相手 O で 137 の s1/res.pkl の XB・TH と全分子一致、NP_full の (m-out) の点が p137-s2 と一致')
    log('identity 通過', idn)
    # ---- 2. 相手 R_m
    set_partner(E1W_R)
    TH_R, XR_R, XB_R, REC_R = run_npx(E, ke, align_to=TH_O)
    assert np.abs(XB_R['off'] - XB_O['off']).max() < 1e-12, '守りなし (θ = 0) が相手で変わった'
    e1ok_R = partner_top1_correct(ke)
    THN_R = FX.theta_of(os.path.join(FX.OUT, 'arms', 'NP_full', 'oof.pkl'))
    N_R = FX.agg_arm('NP_full', THN_R['theta_value'], ke, pr=pN)
    N_Ra = N_R if THN_R['theta_sel'] == THN_O['theta_sel'] else FX.agg_arm('NP_full', THN_R['grid'][TL.index(THN_O['theta_sel'])], ke, pr=pN)
    rep['theta'] = {nm: dict(O=dict(sel=TH_O[nm]['theta_sel'], value=round(TH_O[nm]['theta_value'], 4), fb=TH_O[nm]['theta_fallback']),
                             R_m=dict(sel=TH_R[nm]['theta_sel'], value=round(TH_R[nm]['theta_value'], 4), fb=TH_R[nm]['theta_fallback'],
                                      read_D_H=round(TH_R[nm]['read_D_H'], 5), q50=round(TH_R[nm]['theta_q50'], 4)))
                    for nm in TH_O}
    rep['theta']['NP_full'] = dict(O=dict(sel=THN_O['theta_sel'], value=round(THN_O['theta_value'], 4)),
                                   R_m=dict(sel=THN_R['theta_sel'], value=round(THN_R['theta_value'], 4), read_D_H=round(THN_R['read_D_H'], 5)))
    rep['theta_jumped'] = [nm for nm in TH_O if TH_R[nm]['theta_sel'] != TH_O[nm]['theta_sel']]
    log('θ', {nm: (TH_O[nm]['theta_sel'], TH_R[nm]['theta_sel']) for nm in TH_O})
    # ---- 3. 主
    rd = {}
    for v in ('on', 'q50', 'aligned'):
        a_v = 'on' if v == 'aligned' else v
        rd[v] = pair_read(E, XB_R[v], XB_O[a_v], cells, lay, XR_R[v], XR_O[a_v], TAU)
        log('主', v, {c: (rd[v][c]['pt'], rd[v][c]['hi']) for c in ('np', 'C1', 'C2a', 'C2b', 'D_EV1x')})
    rep['main'] = rd['on']; rep['q50'] = rd['q50']; rep['aligned'] = rd['aligned']
    hi = rd['on']['D_EV1x']['hi']
    rep['s3_2_stop'] = dict(D_EV1x_hi=hi, stop=bool(hi < 0), rule='hi_s の上端 < 0 なら S3-3 の前に司令へ')
    pt = rd['on']['D_EV1x']['pt']; lo = rd['on']['D_EV1x']['lo']
    rep['verdict_D_EV1x'] = 'positive' if lo > 0 and pt >= 0.0022 else ('rejected' if hi < 0 else 'tie')
    # ---- 4. 守りの数
    rep['guard_counts'] = dict(NPX_O=guard_rec(REC_O, lay, e1ok_O), NPX_Rm=guard_rec(REC_R, lay, e1ok_R),
                               partner_top1_ok=dict(O={c: int((e1ok_O & (lay == c)).sum()) for c in LAY}, R_m={c: int((e1ok_R & (lay == c)).sum()) for c in LAY}),
                               note='C 10 本ごとの採点した分子の数の平均。overwrite = C の 1 位が正解 ∧ 発火、rescue = C の 1 位が誤り ∧ 発火 ∧ 相手の 1 位が正解、up/down = 守りで RR が上がった/下がった')
    # ---- 5. 記述: NP_full (m-out)、δ_O (p134-base)、守り 3 つ
    cm = {'unused': (mk['unused'] & ok), 'C1': (mk['C1'] & ok), 'C2a': (mk['C2a'] & ok), 'C2b': (mk['C2b'] & ok)}
    JA = FX.JA

    def mout(x, a):
        d = x - a; o = {c: float(d[m].mean()) for c, m in cm.items()}
        o['D_EV1_mout'] = float(sum(W[c] * o[c] for c in W))
        PER = {'X': np.vstack([x] * 2), 'A': np.vstack([a] * 2)}
        full = JA.pair(E, PER, 'X', 'A', mask=ok)
        se = {c: full[c]['se'] for c in LAY}; se['D_EV1_mout'] = full['D_EV1']['se']; se['unused'] = se['C1']
        return {c: dict(pt=round(o[c], 5), se=round(se[c], 6), lo=round(o[c] - 1.96 * se[c], 5), hi=round(o[c] + 1.96 * se[c], 5)) for c in o}
    okm = ok
    rep['NP_full'] = dict(on=mout(N_R['on'], N_O['on']), aligned=mout(N_Ra['on'], N_O['on']),
                          counts={k: {c: int(((a['fire'] if k != 'overwrite' else a['fire'] & (a['p0'] == 1)) & okm & (lay == c)).sum()) for c in LAY}
                                  for k, a in (('fire', N_O), ('overwrite', N_O))},
                          counts_R={k: {c: int(((a['fire'] if k != 'overwrite' else a['fire'] & (a['p0'] == 1)) & okm & (lay == c)).sum()) for c in LAY}
                                    for k, a in (('fire', N_R), ('overwrite', N_R))},
                          note='NP_full+守り(相手 R_m) − NP_full+守り(相手 O)、np と near_full を除く 1,327 分子 (m-out)。s は SE_boot だけ (τ なし)')
    log('NP_full', {c: rep['NP_full']['on'][c]['pt'] for c in rep['NP_full']['on']})
    # 守り 3 つ: 10 本の C の RR の平均 (相手 R_m − 相手 O)
    G = FX.F4.guard_frame(); g3 = {}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l]); lv = {}
        for nm_p, path, TH in (('O', E1W_O, TH_O), ('R_m', E1W_R, TH_R)):
            set_partner(path)
            lv[nm_p] = np.mean([FX.agg_arm(nm, TH[nm]['theta_value'], kl, lane=l, pr=FX.load_pred(nm))['on'] for nm in TH], 0)
        Gl = G[G.new_lane == l]
        for c in sorted(set(Gl.layer)):
            mm = (Gl.layer == c).values
            g3[f'{l}|{c}'] = dict(n=int(mm.sum()), O=round(float(lv['O'][mm].mean()), 5), R_m=round(float(lv['R_m'][mm].mean()), 5),
                                  d=round(float((lv['R_m'] - lv['O'])[mm].mean()), 5))
    rep['guards3'] = g3
    log('守り 3 つ', {k: v['d'] for k, v in g3.items()})
    # δ_O (p134-base の δ@up1 の先頭 8 本、θ は p134 の q50 で固定、記述)
    try:
        rep['delta_O'] = delta_o()
    except Exception as e:  # 記述の腕。落ちたら理由を残す (主の判定は上で済んでいる)
        rep['delta_O'] = dict(error=repr(e)[:300])
    # ---- 分子ごとの表 (git 外) と json
    pm = E[['molecule_id', 'layer', 'source']].copy()
    pm['npx_O'] = XB_O['on']; pm['npx_Rm'] = XB_R['on']; pm['npx_Rm_aligned'] = XB_R['aligned']; pm['npx_off'] = XB_O['off']
    pm.to_parquet(os.path.join(PMD, 'ev1_s3_2.parquet'), index=False)
    rep['per_mol'] = os.path.relpath(os.path.join(PMD, 'ev1_s3_2.parquet'), MAIN)
    rep['secs'] = round(time.time() - T0, 1)
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('書いた', PJ, 'D_EV1x', rd['on']['D_EV1x'], 'stop', rep['s3_2_stop'])


def delta_o():
    import lightgbm as lgb
    FIT = GD.FIT
    RG = json.load(open(os.path.join(GD.EVR, 'guard_rule.json'))); RF = json.load(open(os.path.join(GD.EVR, 'fit_rule.json')))
    th = RG['theta']['grid'][RG['theta']['labels'].index('q50')]
    feats = RF['features']
    models = {sd: lgb.Booster(model_file=os.path.join(GD.OUT, 'models', f'delta_up1_s{sd}.txt')) for sd in GD.SEEDS8}
    Ev = FIT.ev1_frame(); Ev['molecule_id'] = Ev.molecule_id.astype(str)
    kev = list(zip(Ev.lane, Ev.molecule_id)); layv = Ev.layer.values
    rr = {}
    for nm_p, path in (('O', E1W_O), ('R_m', E1W_R)):
        GD.E1W = path
        GP = {}
        for l in GD.LANES:
            F = pd.read_parquet(os.path.join(GD.FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
            F = GD.attach_e1(F, l).reset_index(drop=True)
            for sd, b in models.items():
                mids, pos, fire = GD.guard_pos_ids(F.molecule_id.values, F, b.predict(F[feats]), b.predict(F[feats], raw_score=True), [th])
                GP[(sd, l)] = dict(zip(mids, pos[0]))
        rr[nm_p] = np.array([GD.FT.rr([GP[(sd, l)].get(m, 0) for l, m in kev]) for sd in GD.SEEDS8]).mean(0)
    GD.E1W = E1W_O
    ref = pd.read_parquet(os.path.join(GD.OUT, 'pred', 'ev1_guard_per_mol.parquet')).set_index('molecule_id')
    assert np.allclose(rr['O'], ref.g8.reindex(Ev.molecule_id).values), 'δ_O の identity (g8) が合わない'
    Ev['O'] = rr['O']; Ev['R_m'] = rr['R_m']
    return dict(theta_q50=th, D_EV1_O=FIT.d_ev1(Ev, 'O'), D_EV1_Rm=FIT.d_ev1(Ev, 'R_m'), diff=FIT.d_ev1(Ev, 'R_m') - FIT.d_ev1(Ev, 'O'),
                cells={c: round(float((Ev.R_m - Ev.O)[layv == c].mean()), 5) for c in GD.W},
                note='p134-base の δ@up1 の先頭 8 本、θ は p134 の q50 で固定 (相手 R_m でも選び直さない、記述)。identity: 相手 O で ev1_guard_per_mol の g8 と一致')


if __name__ == '__main__':
    main()
