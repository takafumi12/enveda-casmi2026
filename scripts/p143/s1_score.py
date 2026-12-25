"""PROP-143 段 1 の判定の器 (p143-rule、experiments/evidence/p143-rule/rule.json)。.venv、CPU、学習なし (保存の腕を読むだけ)。

主 = 新しい seed (SEEDS16[8:16]) の R-fz+守り − NPX@R+守り の D_EV1^x (相手は両腕とも R_m、θ は腕ごとの規則)。
併記: 既存の 8 seed (identity = p136-s3-4-fam の fz.json の R_minus_v_on を符号を返して再現)・16 seed の併合・層・C1 の np / unused・
test 型のマス 314 / 177・θ の分位・上書きの数・守り 3 つ (分子の bootstrap の 95%)・揺れの床 (p137-s0/floor.json)・R-fzviews・遠い帯 (farband.py)。
identity の学び直し (R-fz_ident0 の NPX_r1_h0) が既存の腕と全桁一致、新しい seed の腕の木の数が既存と同じ、も assert。
→ experiments/evidence/p143-s1/s1.json・farband.json、分子ごとの表 data/processed/p143/s1/ev1_s1.parquet (git 外)
usage: P136XR_VAR=R-fz PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p143/s1_score.py
"""
import json, os, pickle, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
assert os.environ.get('P136XR_VAR') == 'R-fz' and not os.environ.get('P143_TAG'), '採点は P136XR_VAR=R-fz (TAG なし) で import する'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import fit_xr as XR  # noqa: E402
import numpy as np  # noqa: E402

FX, S2, JA = XR.FX, XR.S2, XR.FX.JA
SPL, LAY, TL = FX.SPL, FX.LAY, FX.TL
P136 = os.path.join(XR.MAIN, 'processed/p136/fit_xr'); P143 = os.path.join(XR.MAIN, 'processed/p143/fit_xr')
EV = os.path.join(ROOT, 'experiments/evidence/p143-s1'); PMD = os.path.join(XR.MAIN, 'processed/p143/s1')
NAMES = [f'NPX_{r}_h{h}' for r in SPL for h in (0, 1)]
DIRS = dict(Rfz8=f'{P136}/R-fz/arms', R8=f'{P136}/R/arms', Rfz_s8=f'{P143}/R-fz_s8/arms', R_s8=f'{P143}/R_s8/arms',
            Rfz16=f'{P143}/R-fz_m16/arms', R16=f'{P143}/R_m16/arms', Rfzviews8=f'{P143}/R-fzviews/arms')
CELLS_X = ('np', 'unused', 'test', 'nontest', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')
NB, BSEED = 2000, 20261113


def log(*a):
    print('[p143 s1]', *a, flush=True)


def merge16(v):
    """既存の 8 seed と新しい 8 seed の pred・oof を 1 つの腕に (木の数が同じことを assert)"""
    a8, s8, out = DIRS[v + '8'], DIRS[v + '_s8'], DIRS[v + '16']
    for nm in NAMES:
        od = os.path.join(out, nm); os.makedirs(od, exist_ok=True)
        pa, pb = (pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb')) for d in (a8, s8))
        assert pa['n_trees'] == pb['n_trees'], (v, nm, pa['n_trees'], pb['n_trees'])
        assert pa['seeds'] == FX.SEEDS16[:8] and pb['seeds'] == FX.SEEDS16[8:], (pa['seeds'], pb['seeds'])
        assert set(pa['pred']) == set(pb['pred'])
        pred = {l: {**pa['pred'][l], **pb['pred'][l]} for l in pa['pred']}
        assert all(len(pred[l]) == len(pa['pred'][l]) + len(pb['pred'][l]) for l in pred)
        pickle.dump(dict(pred=pred, seeds=pa['seeds'] + pb['seeds'], n_trees=pa['n_trees']), open(os.path.join(od, 'pred.pkl'), 'wb'))
        oa, ob = (pickle.load(open(os.path.join(d, nm, 'oof.pkl'), 'rb')) for d in (a8, s8))
        assert all((oa[k] == ob[k]).all() for k in ('qid', 'key')) and not set(oa['oof']) & set(ob['oof'])
        o = dict(oa); o['oof'] = {**oa['oof'], **ob['oof']}
        pickle.dump(o, open(os.path.join(od, 'oof.pkl'), 'wb'))


def run_arms(E, ke, d, n, align_to=None):
    """XR.run_arms と同じ (相手は今の束縛)、ただし seed の本数 n を渡す"""
    ss = FX.seal_sets()['near']
    TH = {}; XRr = {v: {} for v in FX.VARS + ('aligned',)}; REC = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            TH[nm] = FX.theta_of(os.path.join(d, nm, 'oof.pkl'))
            pr = pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb'))
            assert len(pr['seeds']) == n, (d, nm, pr['seeds'])
            a = FX.agg_arm(nm, TH[nm]['theta_value'], ke, n=n, pr=pr)
            q = a if TH[nm]['theta_q50'] == TH[nm]['theta_value'] else FX.agg_arm(nm, TH[nm]['theta_q50'], ke, n=n, pr=pr)
            al = a
            if align_to is not None and TH[nm]['theta_sel'] != align_to[nm]['theta_sel']:
                al = FX.agg_arm(nm, TH[nm]['grid'][TL.index(align_to[nm]['theta_sel'])], ke, n=n, pr=pr)
            rr[h] = dict(on=a['on'], q50=q['on'], off=a['off'], aligned=al['on'], fire=a['fire'], p0=a['p0'])
        for v in FX.VARS + ('aligned',):
            XRr[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        REC[r] = (rr, u0, u1)
    XB = {v: np.mean([XRr[v][r] for r in SPL], 0) for v in XRr}
    return dict(TH=TH, XR=XRr, XB=XB, REC=REC)


def pair_ext(E, A, B, cells, lay, TAU, v='on', vb=None):
    """A − B (S2.pair_read) に test 型のマス 314 / 177 を足す (τ は np・unused から借りる)"""
    vb = vb or v
    out = S2.pair_read(E, A['XB'][v], B['XB'][vb], cells, lay, A['XR'][v], B['XR'][vb], TAU)
    PER = {'X': np.vstack([A['XB'][v]] * 2), 'A': np.vstack([B['XB'][vb]] * 2)}
    for c in ('test', 'nontest'):
        pt = FX.s1_points(A['XB'][v], B['XB'][vb], cells, lay)[c]
        se = JA.pair(E, PER, 'X', 'A', mask=cells[c][0], cells=('C1',))['C1']['se']
        sd = float(np.std([FX.s1_points(A['XR'][v][r], B['XR'][vb][r], cells, lay)[c] for r in SPL], ddof=1))
        t = TAU[c]; s = float(np.sqrt(se ** 2 + t ** 2 + sd ** 2 / 5))
        out[c] = dict(pt=round(pt, 5), se=round(se, 6), tau=round(t, 6), sd_split=round(sd, 6), s=round(s, 6),
                      lo=round(pt - 1.96 * s, 5), hi=round(pt + 1.96 * s, 5), n=int(cells[c][0].sum()), tau_borrowed=True)
    out['n'] = {c: int(cells[c][0].sum()) for c in ('np', 'unused', 'test', 'nontest', 'C1', 'C2a', 'C2b')}
    return out


def verdict(d):
    pt, lo, hi = d['pt'], d['lo'], d['hi']
    return 'positive' if lo > 0 and pt >= 0.0022 else ('rejected' if hi < 0 else 'tie')


def guard_vec(A, d, rng_):
    """守り 3 つの分子ごとの RR (C 10 本の平均、θ は腕の規則)"""
    G = FX.F4.guard_frame(); out = {}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        lv = np.mean([FX.agg_arm(nm, A['TH'][nm]['theta_value'], kl, lane=l,
                                 pr=pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb')))['on'] for nm in NAMES], 0)
        out[l] = (np.asarray(G.layer[G.new_lane == l].values), np.asarray(lv))
    return out


def guards3(gx, ga, rng):
    pan = dict(MM2A=(['mm2a_0', 'mm2a_1', 'mm2a_2'], 'C1'), MB32=(['mb32'], 'C2a'), E180=(['e180_400', 'e180_rest1172'], 'C2b'))
    res = {}
    for p, (ls, c) in pan.items():
        x = np.concatenate([gx[l][1][gx[l][0] == c] for l in ls]); a = np.concatenate([ga[l][1][ga[l][0] == c] for l in ls])
        dd = x - a
        b = dd[rng.integers(0, len(dd), (NB, len(dd)))].mean(1)
        lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        res[p] = dict(layer=c, n=int(len(dd)), x=round(float(x.mean()), 5), a=round(float(a.mean()), 5), d=round(float(dd.mean()), 5),
                      lo=round(lo, 5), hi=round(hi, 5), clear_negative=bool(hi < 0), n_up=int((dd > 0).sum()), n_down=int((dd < 0).sum()))
    return res


def main():
    PJ = os.path.join(EV, 's1.json'); assert not os.path.exists(PJ), PJ
    os.makedirs(EV, exist_ok=True); os.makedirs(PMD, exist_ok=True)
    rep = dict(prop='PROP-143', id='p143-s1', rule='experiments/evidence/p143-rule/rule.json', selection='post-hoc on EV1',
               dirs={k: os.path.relpath(v, XR.MAIN) for k, v in DIRS.items()}, partner=os.path.relpath(XR.E1W_R, XR.MAIN))
    # ---- identity (1): 学び直し 1 本が既存の腕と全桁一致
    a, b = (pickle.load(open(os.path.join(d, 'NPX_r1_h0', 'pred.pkl'), 'rb')) for d in (f'{P143}/R-fz_ident0/arms', DIRS['Rfz8']))
    assert a['seeds'] == b['seeds'] and a['n_trees'] == b['n_trees']
    mx = max(float(np.abs(a['pred'][l][s][k] - b['pred'][l][s][k]).max()) for l in a['pred'] for s in a['seeds'] for k in (0, 1))
    oa, ob = (pickle.load(open(os.path.join(d, 'NPX_r1_h0', 'oof.pkl'), 'rb')) for d in (f'{P143}/R-fz_ident0/arms', DIRS['Rfz8']))
    mo = max(float(np.abs(oa['oof'][s][k] - ob['oof'][s][k]).max()) for s in oa['oof'] for k in (0, 1))
    assert mx == 0.0 and mo == 0.0, ('学び直しが既存の腕と違う', mx, mo)
    rep['identity_retrain'] = dict(arm='R-fz NPX_r1_h0 (SEEDS16[:8])', pred_maxabs=mx, oof_maxabs=mo)
    # ---- 新しい seed の木の数 = 既存 (seed 7 の早期停止)
    for v in ('Rfz', 'R'):
        for nm in NAMES:
            p8, s8 = (pickle.load(open(os.path.join(DIRS[v + k], nm, 'pred.pkl'), 'rb')) for k in ('8', '_s8'))
            assert p8['n_trees'] == s8['n_trees'] and s8['seeds'] == FX.SEEDS16[8:], (v, nm, p8['n_trees'], s8['n_trees'], s8['seeds'])
        merge16(v)
    log('identity の学び直し・木の数 通過、16 seed を併合')
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(XR.EV137, 'kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in CELLS_X}
    rep['tau'] = dict(src='p137-s0/kagg.json tau.on (8 seed)、test・nontest は np・unused から借りる', v=TAU)
    S2.set_partner(XR.E1W_R)
    e1ok = S2.partner_top1_correct(ke)
    A = {}
    for k in ('R8', 'Rfz8', 'R_s8', 'Rfz_s8', 'R16', 'Rfz16', 'Rfzviews8'):
        A[k] = run_arms(E, ke, DIRS[k], 16 if k.endswith('16') else 8)
        log('腕', k, {nm: A[k]['TH'][nm]['theta_sel'] for nm in NAMES})
    for x, b in (('Rfz_s8', 'R_s8'), ('Rfz16', 'R16')):          # θ の分位が違えばそろえた変種 (x の分位を b にそろえる)
        A[x + '|al'] = run_arms(E, ke, DIRS[x], 16 if x.endswith('16') else 8, align_to=A[b]['TH'])
    # ---- identity (2): 既存の 8 seed の R-fz − R が fz.json の R_minus_v_on の符号を返した値
    FZ = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4_fam/fz.json')))
    old = pair_ext(E, A['Rfz8'], A['R8'], cells, lay, TAU)
    for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout'):
        f = FZ['R_minus_v_on'][c]
        assert abs(old[c]['pt'] + f['pt']) < 1e-12 and abs(old[c]['s'] - f['s']) < 1e-12, (c, old[c], f)
    rep['identity_old8'] = 'R-fz − R (既存の 8 seed) が fz.json の R_minus_v_on の点 (符号を返す)・s と全桁一致 (7 セル)'
    log('identity (fz.json) 通過')
    # ---- 主と併記
    main_ = pair_ext(E, A['Rfz_s8'], A['R_s8'], cells, lay, TAU)
    rep['main'] = main_; rep['verdict'] = verdict(main_['D_EV1x'])
    rep['main_off'] = pair_ext(E, A['Rfz_s8'], A['R_s8'], cells, lay, TAU, v='off')
    rep['main_q50'] = pair_ext(E, A['Rfz_s8'], A['R_s8'], cells, lay, TAU, v='q50')
    rep['main_aligned'] = pair_ext(E, A['Rfz_s8|al'], A['R_s8'], cells, lay, TAU, v='aligned', vb='on')
    rep['old8'] = old; rep['verdict_old8'] = verdict(old['D_EV1x'])
    rep['merged16'] = pair_ext(E, A['Rfz16'], A['R16'], cells, lay, TAU); rep['verdict_merged16'] = verdict(rep['merged16']['D_EV1x'])
    rep['merged16_aligned'] = pair_ext(E, A['Rfz16|al'], A['R16'], cells, lay, TAU, v='aligned', vb='on')
    rep['fzviews_minus_R'] = pair_ext(E, A['Rfzviews8'], A['R8'], cells, lay, TAU)
    rep['fzviews_minus_Rfz'] = pair_ext(E, A['Rfzviews8'], A['Rfz8'], cells, lay, TAU)
    rep['seed_sets_Rfz_s8_minus_Rfz8'] = pair_ext(E, A['Rfz_s8'], A['Rfz8'], cells, lay, TAU)   # 同じ腕の seed の組の差 (揺れの記述)
    rep['seed_sets_R_s8_minus_R8'] = pair_ext(E, A['R_s8'], A['R8'], cells, lay, TAU)
    rep['test_cell_line'] = dict(hi=main_['test']['hi'], downside_visible=bool(main_['test']['hi'] < 0))
    rep['theta'] = {k: {nm: A[k]['TH'][nm]['theta_sel'] for nm in NAMES} for k in ('R8', 'Rfz8', 'R_s8', 'Rfz_s8', 'R16', 'Rfz16', 'Rfzviews8')}
    rep['theta_same_main'] = all(A['Rfz_s8']['TH'][nm]['theta_sel'] == A['R_s8']['TH'][nm]['theta_sel'] for nm in NAMES)
    rep['levels'] = {k: FX.lvx(A[k]['XB']['on'], {c: lay == c for c in LAY}) for k in ('R_s8', 'Rfz_s8', 'R8', 'Rfz8')}
    rep['guard_counts'] = {k: S2.guard_rec(A[k]['REC'], lay, e1ok) for k in ('R_s8', 'Rfz_s8', 'R8', 'Rfz8')}
    FL = json.load(open(os.path.join(XR.EV137, 'floor.json')))
    rep['floor'] = dict(src='p137-s0/floor.json floor_rms.on (差 a − b の RMS、5 対。1 本の揺れの SD は /√2)', v=FL['floor_rms']['on'])
    rng = np.random.default_rng(BSEED)
    gv = {k: guard_vec(A[k], DIRS[k], rng) for k in ('R_s8', 'Rfz_s8', 'R8', 'Rfz8')}
    rep['guards3'] = guards3(gv['Rfz_s8'], gv['R_s8'], rng)
    rep['guards3_old8'] = guards3(gv['Rfz8'], gv['R8'], rng)
    log('主', {c: (main_[c]['pt'], main_[c]['lo'], main_[c]['hi']) for c in CELLS_X}, rep['verdict'])
    log('守り 3 つ', rep['guards3'])
    # ---- 分子ごとの表 (git 外) → 遠い帯
    pm = E[['molecule_id', 'layer', 'source']].copy()
    for k in ('R8', 'Rfz8', 'R_s8', 'Rfz_s8', 'R16', 'Rfz16', 'Rfzviews8'):
        pm[k] = A[k]['XB']['on']
    pp = os.path.join(PMD, 'ev1_s1.parquet'); pm.to_parquet(pp, index=False)
    rep['per_mol'] = os.path.relpath(pp, XR.MAIN)
    fj = os.path.join(EV, 'farband.json')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts/farband.py'), pp, 'Rfz_s8', 'R_s8', '--verdict', rep['verdict'], '--json', fj],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rep['farband'] = dict(json='experiments/evidence/p143-s1/farband.json', line=r.stdout.strip()[-1500:])
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('書いた', PJ, rep['verdict'], r.stdout.strip()[-400:])


if __name__ == '__main__':
    main()
