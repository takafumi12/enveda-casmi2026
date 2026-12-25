"""PROP-139 段 2 (.venv・CPU、学習なし): 腕 I (NPX の交差の 10 本はそのまま、EV1 の N1p の行の GL の 4 列を段 1 の proxy の GLACIER で埋める)
を凍結した規則 (experiments/evidence/p139-rule/rule.json、sha を照合) で採点する。

主  : D_EV1^x の paired 差 (I+守り − NPX+守り)、s = sqrt(se² + τ_seed² + SD_split²/5)、positive = lo > 0 ∧ 点 ≥ 0.0022 / rejected = hi < 0 / tie
記述: N1p の層 (C1・C2a・C2b、ICE 有り/無し、NH4 だけ/WL を含む、層 × ICE 無し)・守りなし・上書き数と発火率・D_far・守り 3 つ (段 1 の
      lane の表がある分だけ)・I-sim (EV1 の MH ∧ 付け替えのできる分子 90 で [M+H]+ を抜いた proxy: 実の GL / 空 / proxy × ICE 有り / 欠け)・
      proxy の 4 列と MH の 4 列の分布・proxy と実の MH の GL の Spearman (模擬の分子、止める線 0.3 の手元の版)
4 列の作りは p139/gate_u.fill_gl (= c125.feat.grp_z・p128_table.mol_rank_gap)。identity control は gate_u と同じ 3 つ。
出力: experiments/evidence/p139-s2/judge.json、分子ごとの表は data/processed/p139/s2/ (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p139/judge.py [--stage main|guards]
      (guards は段 1 の守りの lane の表が全部揃ってから、guards3.json に)
"""
import hashlib
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402
import gate0_count as G0  # noqa: E402
import gate_u as GU  # noqa: E402
import lightgbm as lgb  # noqa: E402

FA, F4, JA = FX.FA, FX.F4, FX.JA
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EV = os.path.join(ROOT, 'experiments/evidence/p139-s2')
OUTP = os.path.join(PR, 'p139/s2')
N1GL = os.path.join(PR, 'p139/n1gl')
RULE_P = os.path.join(ROOT, 'experiments/evidence/p139-rule/rule.json')
RULE_SHA = 'e3a6e2ecf712f0aec3a20fb43229a8c8074001b887339229d314c5cb5173b612'
GL4, ICE4 = GU.GL4, GU.ICE4
SPL, LAY, W = FX.SPL, ('C1', 'C2a', 'C2b'), F4.W
TIE = 0.0022
T0 = time.time()


def log(*a):
    print(f'[p139 judge {time.time() - T0:.0f}s]', *a, flush=True)


def px_raw(lane, mids_rows, smiles_rows, prefix=''):
    """段 1 の表 → 行ごとの raw の proxy の点 (無ければ NaN)"""
    P = pd.read_parquet(os.path.join(N1GL, f'{lane}.parquet'))
    d = dict(zip(zip(P.molecule_id.astype(str), P.smiles), P.gl_px.astype(float)))
    return np.array([d.get((prefix + m, s), np.nan) for m, s in zip(mids_rows, smiles_rows)], float)


def dev1(d, lay, nl, m=None):
    m = np.ones(len(d), bool) if m is None else m
    return float(sum(W[c] * d[(lay == c) & m].sum() / nl[c] for c in LAY))


def boot_mean(d, n=2000, seed=139):
    d = np.asarray(d, float)
    if len(d) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def main():
    assert hashlib.sha256(open(RULE_P, 'rb').read()).hexdigest() == RULE_SHA, 'rule.json が凍結の後に変わった'
    pj = os.path.join(EV, 'judge.json'); assert not os.path.exists(pj), ('判定済み', pj)
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    feats, _ = FA.feats_mono()
    E, ke, mk = FX.frame(); lay = E.layer.values
    nl = {c: int((lay == c).sum()) for c in LAY}
    X = pickle.load(open(os.path.join(PR, 'p137/fit/s1/res.pkl'), 'rb')); TH = X['TH']
    assert list(X['E'].molecule_id) == ke
    Fe = FX.fe_lane('ev1')
    A = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=sorted(set(feats) | {'molecule_id', 'formula', 'gl'}))
    A['molecule_id'] = A.molecule_id.astype(str)
    assert len(A) == len(Fe) and (A.molecule_id.values == Fe.molecule_id.values).all()
    y = Fe.y.values.astype(bool)
    T = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    T['molecule_id'] = T.molecule_id.astype(str)
    mt = G0.mol_type(T)
    n1p = set(mt.index[mt == 'N1p']); mh = set(mt.index[mt == 'MH'])
    pos = T.ionization_mode.astype(str).str.lower().str.startswith('pos')
    sim = sorted(mh & set(T.molecule_id[pos & T.adduct.isin(G0.PROXY)]))
    assert len(n1p) == 176 and len(sim) == 90, (len(n1p), len(sim))
    Tp = T[T.molecule_id.isin(n1p) & T.adduct.isin(G0.PROXY)]
    kinds = Tp.groupby('molecule_id').adduct.agg(lambda a: 'NH4_only' if set(a) == {'[M+NH4]+'} else ('WL_only' if set(a) == {'[M-H2O+H]+'} else 'both'))
    ice_mol = A.assign(i=A[ICE4].notna().any(axis=1)).groupby('molecule_id').i.any()
    rows_n1p = np.where(A.molecule_id.isin(n1p).values)[0]
    rows_sim = np.where(A.molecule_id.isin(sim).values)[0]
    assert A.iloc[rows_n1p][GL4].notna().sum().sum() == 0
    # ---- 埋める点
    raw_I = px_raw('ev1', A.molecule_id.values[rows_n1p], Fe.smiles.values[rows_n1p])
    raw_S = px_raw('ev1_sim', A.molecule_id.values[rows_sim], Fe.smiles.values[rows_sim], prefix='sim:')
    cov = pd.DataFrame(dict(m=A.molecule_id.values[rows_n1p], f=np.isfinite(raw_I))).groupby('m').f.agg(['sum', 'size'])
    scored_mol = int((cov['sum'] > 0).sum())
    assert scored_mol >= 1, '点の付いた N1p が 0 (配線切れと区別できない)'
    covS = pd.DataFrame(dict(m=A.molecule_id.values[rows_sim], f=np.isfinite(raw_S))).groupby('m').f.agg(['sum', 'size'])
    VAR = {'I': (rows_n1p, GU.fill_gl(A, A.index[rows_n1p], raw_I), None)}
    e4 = A.loc[A.index[rows_sim], GL4].copy(); e4[:] = np.nan
    i4 = A.loc[A.index[rows_sim], ICE4].copy(); i4[:] = np.nan
    fS = GU.fill_gl(A, A.index[rows_sim], raw_S)
    VAR['sim_empty'] = (rows_sim, e4, None); VAR['sim_px'] = (rows_sim, fS, None)
    VAR['sim_real_noice'] = (rows_sim, None, i4); VAR['sim_empty_noice'] = (rows_sim, e4, i4); VAR['sim_px_noice'] = (rows_sim, fS, i4)
    # Spearman: 模擬の分子で proxy と実の MH の GL (止める線 0.3 の手元の版)
    gl_real = A.gl.values[rows_sim]
    rho = []
    for m, g in pd.DataFrame(dict(m=A.molecule_id.values[rows_sim], p=raw_S, r=gl_real)).groupby('m'):
        g = g.dropna()
        if len(g) >= 4 and g.p.std() > 0 and g.r.std() > 0:
            rho.append(float(g.p.rank().corr(g.r.rank())))
    # ---- 10 本の C で予測し直す (8 seed 平均と seed ごと)
    ss = FX.seal_sets()['near']
    keys = ['base'] + list(VAR)
    res = {k: {v: {} for v in ('on', 'off')} for k in keys}
    seedres = {k: {i: {} for i in range(8)} for k in ('base', 'I')}
    fire = {k: {} for k in keys}; p0s = {k: {} for k in keys}; ident = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {k: {} for k in keys}; rrs = {k: {i: {} for i in range(8)} for k in seedres}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            pr = FX.load_pred(nm); sd = pr['seeds'][:8]
            P_ = np.vstack([pr['pred']['ev1'][x][0] for x in sd]); R_ = np.vstack([pr['pred']['ev1'][x][1] for x in sd])
            th = TH[nm]['theta_value']
            md = os.path.join(FX.OUT, 'arms', nm, 'models')
            B = [lgb.Booster(model_file=os.path.join(md, f'{nm}_crossonly_s{x}.txt')) for x in sd]
            ident[nm] = max(float(np.max(np.abs(b.predict(A.iloc[rows_n1p][feats], raw_score=True) - R_[i][rows_n1p]))) for i, b in enumerate(B))
            assert ident[nm] < 1e-9, (nm, ident[nm])
            PK = {'base': (P_, R_)}
            for k, (rw, g4, i4_) in VAR.items():
                Xk = A.iloc[rw][feats].copy()
                if g4 is not None:
                    Xk[GL4] = g4.values
                if i4_ is not None:
                    Xk[ICE4] = i4_.values
                Pk, Rk = P_.copy(), R_.copy()
                for i, b in enumerate(B):
                    Pk[i][rw] = b.predict(Xk); Rk[i][rw] = b.predict(Xk, raw_score=True)
                PK[k] = (Pk, Rk)
            for k, (Pk, Rk) in PK.items():
                on, off, fr, p0 = FX.rr_agg(Pk.mean(0), Rk.mean(0), th, ke)
                rr[k][h] = dict(on=on, off=off); fire[k][nm] = fr; p0s[k][nm] = p0
                if k in seedres:
                    for i in range(8):
                        on_i, _, _, _ = FX.rr_agg(Pk[i], Rk[i], th, ke)
                        rrs[k][i][h] = on_i
            log(nm, '済み')
        for k in keys:
            for v in ('on', 'off'):
                res[k][v][r], _, _ = FX.combine(E, rr[k][0][v], rr[k][1][v], C0, C1_, n0, n1)
        for k in seedres:
            for i in range(8):
                seedres[k][i][r], _, _ = FX.combine(E, rrs[k][i][0], rrs[k][i][1], C0, C1_, n0, n1)
    XB = {k: {v: np.mean([res[k][v][r] for r in SPL], 0) for v in ('on', 'off')} for k in keys}
    d2 = max(float(np.max(np.abs(XB['base'][v] - X['XB'][v]))) for v in ('on', 'off'))
    assert d2 < 1e-12, ('NPX+守りの作り直しが p137-s1 と違う', d2)
    kearr = np.array(ke)
    is_n1p = np.isin(kearr, list(n1p)); is_sim = np.isin(kearr, sim)
    dI = XB['I']['on'] - XB['base']['on']
    assert (np.abs(dI[~is_n1p]) < 1e-12).all(), ('N1p 以外の分子の RR が動いた (配線の誤り)', int((np.abs(dI[~is_n1p]) >= 1e-12).sum()))
    for k in VAR:
        if k.startswith('sim'):
            dd = XB[k]['on'] - XB['base']['on']
            assert (np.abs(dd[~is_sim]) < 1e-12).all(), (k, '模擬の分子以外が動いた')
    # ---- 主の量と s
    pt = dev1(dI, lay, nl)
    XS = {k: np.vstack([np.mean([seedres[k][i][r] for r in SPL], 0) for i in range(8)]) for k in seedres}
    d_seed = np.array([dev1(XS['I'][i] - XS['base'][i], lay, nl) for i in range(8)])
    d_split = np.array([dev1(res['I']['on'][r] - res['base']['on'][r], lay, nl) for r in SPL])
    tau_seed = float(d_seed.std(ddof=1) / np.sqrt(8)); sd_split = float(d_split.std(ddof=1))
    cells = {f'n1p|{c}': (is_n1p & (lay == c), c) for c in LAY}
    se = FX._se_cells(E, XB['I']['on'], XB['base']['on'], cells)
    s = float(np.sqrt(se['D_EV1x'] ** 2 + tau_seed ** 2 + sd_split ** 2 / 5))
    lo, hi = pt - 1.96 * s, pt + 1.96 * s
    verdict = 'positive' if (lo > 0 and pt >= TIE) else ('rejected' if hi < 0 else 'tie')
    main_ = dict(pt=round(pt, 5), lo=round(lo, 5), hi=round(hi, 5), s=round(s, 6), se=round(se['D_EV1x'], 6), tau_seed=round(tau_seed, 6),
                 sd_split=round(sd_split, 6), by_seed=[round(x, 5) for x in d_seed], by_split={r: round(x, 5) for r, x in zip(SPL, d_split)},
                 verdict=verdict)
    log('主', json.dumps(main_, ensure_ascii=False))
    # ---- 記述: 層
    ice = np.array([bool(ice_mol.get(m, False)) for m in ke]); kd = np.array([kinds.get(m, '') for m in ke])
    grp = dict(n1p=is_n1p, n1p_ice=is_n1p & ice, n1p_noice=is_n1p & ~ice, n1p_nh4only=is_n1p & (kd == 'NH4_only'), n1p_wl=is_n1p & (kd != 'NH4_only'))
    for c in LAY:
        grp[f'n1p_{c}'] = is_n1p & (lay == c); grp[f'n1p_noice_{c}'] = grp['n1p_noice'] & (lay == c)
    desc = {}
    for v in ('on', 'off'):
        d = XB['I'][v] - XB['base'][v]
        desc[v] = {g: dict(n=int(m.sum()), dD_EV1=round(dev1(d, lay, nl, m), 5), dRR=round(float(d[m].mean()), 4), ci95=boot_mean(d[m]),
                           rr_base=round(float(XB['base'][v][m].mean()), 4), up=int((d[m] > 1e-9).sum()), down=int((d[m] < -1e-9).sum()))
                   for g, m in grp.items() if m.any()}
        desc[v]['D_EV1x'] = round(dev1(d, lay, nl), 5)
    for c in LAY:
        desc['on'][f'n1p_{c}']['se_cluster'] = round(se[f'n1p|{c}'], 5)
    # ---- 守りの発火・上書き (10 本の C ごと・採点した分子、平均)
    US = X['USE']
    def gstat(k):
        o = {}
        for g in ('n1p', 'n1p_ice', 'n1p_noice'):
            m = grp[g]; fr, ow = [], []
            for r in SPL:
                for h in (0, 1):
                    nm = f'NPX_{r}_h{h}'; u = US[r][h] & m
                    fr.append(float(fire[k][nm][u].mean())); ow.append(int(((p0s[k][nm] == 1) & fire[k][nm] & u).sum()))
            o[g] = dict(fire_rate=round(float(np.mean(fr)), 4), overwrite=round(float(np.mean(ow)), 2))
        return o
    guard = {k: gstat(k) for k in ('base', 'I')}
    # ---- D_far
    try:
        import casmi.farband as FB
        tc = FB.load_tc(E.molecule_id).tc_up.values
        Xf = E[['molecule_id', 'layer', 'cl']].assign(_a=XB['I']['on'], _b=XB['base']['on'])
        fb = FB.band_contrast(Xf, '_a', '_b', tc=tc, d_ev1_verdict=verdict, seeds=(XS['I'], XS['base']))
        fb.pop('bands5', None); fb['summary'] = FB.summary_line(fb)
    except Exception as e:   # 記述。失敗は記録して続ける (主の判定は変えない)
        fb = dict(error=repr(e)[:300])
    # ---- I-sim (取り返し率): 模擬の 90 分子の RR、D_EV1 の単位と分子の平均
    simr = {}
    for k in ['base'] + [k for k in VAR if k.startswith('sim')]:
        simr[k] = dict(rr=round(float(XB[k]['on'][is_sim].mean()), 4), dD_EV1=round(dev1(XB[k]['on'] - XB['base']['on'], lay, nl, is_sim), 5))
    def rec(px, emp, real):
        a, b = simr[px]['rr'] - simr[emp]['rr'], simr[real]['rr'] - simr[emp]['rr']
        return dict(num=round(a, 4), den=round(b, 4), ratio=round(a / b, 3) if abs(b) > 1e-9 else None)
    simr['recovery_ice_kept'] = rec('sim_px', 'sim_empty', 'base')
    simr['recovery_ice_missing'] = rec('sim_px_noice', 'sim_empty_noice', 'sim_real_noice')
    simr['note'] = ('①ICE は残す (学習に有る形)・②ICE を欠けにする。②の frag の列は MH の分子に無い (表に frag の点が付かない) ので欠けのまま = '
                    'doc の形 ② (frag を NB の規則で付ける) とは違う (要確認)。e1・照合の列は MH を見たまま')
    # ---- 分布 (4 列・raw)
    def q(x):
        x = np.asarray(x, float); f = np.isfinite(x)
        return dict(fin=round(float(f.mean()), 3), q=[round(float(v), 4) for v in np.quantile(x[f], [.1, .5, .9])] if f.any() else None)
    rows_mh = np.where(A.molecule_id.isin(mh).values)[0]
    dist = dict(raw_px_n1p=q(raw_I), raw_gl_mh=q(A.gl.values[rows_mh]), raw_px_sim=q(raw_S), raw_gl_sim_real=q(gl_real))
    for c in GL4:
        dist[f'{c}|n1p_px'] = q(VAR['I'][1][c].values); dist[f'{c}|mh'] = q(A[c].values[rows_mh])
    # ---- 守り 3 つ (段 1 の lane の表がある分)
    g3 = '別の段 (--stage guards → experiments/evidence/p139-s2/guards3.json)'
    rep = dict(prop='PROP-139', id='p139-s2', rule_sha=RULE_SHA, main_arm='I', main=main_, desc=desc, guard=guard, farband=fb, isim=simr,
               spearman_sim=dict(n=len(rho), median=round(float(np.median(rho)), 3) if rho else None, line=0.3),
               coverage=dict(n1p=len(n1p), n1p_scored=scored_mol, n1p_half=int(((cov['sum'] > 0) & (cov['sum'] < cov['size'])).sum()),
                             rows_scored=int(np.isfinite(raw_I).sum()), rows=len(raw_I),
                             sim=len(sim), sim_scored=int((covS['sum'] > 0).sum())),
               dist=dist, guards3=g3, identity=dict(pred_pkl_max_abs_raw=ident, xb_max_abs=d2, non_n1p_moved=0), secs=round(time.time() - T0, 1))
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    pd.DataFrame(dict(molecule_id=ke, layer=lay, n1p=is_n1p, sim=is_sim, ice=ice, kind=kd, base_on=XB['base']['on'], I_on=XB['I']['on'],
                      base_off=XB['base']['off'], I_off=XB['I']['off'])).to_parquet(os.path.join(OUTP, 'ev1_per_mol.parquet'), index=False)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('judge.json', verdict, json.dumps(dict(main=main_, n1p=desc['on']['n1p'], guard=guard, isim=simr, cov=rep['coverage'],
                                                 spearman=rep['spearman_sim'], guards3=g3), ensure_ascii=False, default=float))


def guards3(feats, TH):
    """守りの lane: 10 本の C の RR の平均 (I − base)。段 1 の表が無い lane は '未'"""
    G = F4.guard_frame()
    import n1gl as NG
    out = {}
    for l in FX.GLANES:
        pq = os.path.join(N1GL, f'{l}.parquet')
        if not os.path.exists(pq):
            out[l] = '未 (段 1 の表が無い)'; continue
        kl = list(G.molecule_id[G.new_lane == l])
        Fl = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'), columns=sorted(set(feats) | {'molecule_id', 'formula', 'gl'}))
        Fl['molecule_id'] = Fl.molecule_id.astype(str)
        Fe = FX.fe_lane(l)
        assert (Fl.molecule_id.values == Fe.molecule_id.values).all()
        te = pd.read_parquet(os.path.join(PR, NG.TE[l])); te['molecule_id'] = te.molecule_id.astype(str)
        mt = NG.mol_type(te[te.molecule_id.isin(set(Fl.molecule_id))])
        tg = set(mt.index[mt == 'N1p'])
        rw = np.where(Fl.molecule_id.isin(tg).values)[0]
        if not len(rw):
            out[l] = dict(n1p=0); continue
        raw = px_raw(l, Fl.molecule_id.values[rw], Fe.smiles.values[rw])
        f4 = GU.fill_gl(Fl, Fl.index[rw], raw)
        Xk = Fl.iloc[rw][feats].copy(); Xk[GL4] = f4.values
        b_on, i_on, b_off, i_off = [], [], [], []
        for r in SPL:
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                pr = FX.load_pred(nm); sd = pr['seeds'][:8]
                P_ = np.vstack([pr['pred'][l][x][0] for x in sd]); R_ = np.vstack([pr['pred'][l][x][1] for x in sd])
                md = os.path.join(FX.OUT, 'arms', nm, 'models')
                Pk, Rk = P_.copy(), R_.copy()
                for i, x in enumerate(sd):
                    b = lgb.Booster(model_file=os.path.join(md, f'{nm}_crossonly_s{x}.txt'))
                    Pk[i][rw] = b.predict(Xk); Rk[i][rw] = b.predict(Xk, raw_score=True)
                th = TH[nm]['theta_value']
                on, off, _, _ = FX.rr_agg(P_.mean(0), R_.mean(0), th, kl, l); b_on.append(on); b_off.append(off)
                on, off, _, _ = FX.rr_agg(Pk.mean(0), Rk.mean(0), th, kl, l); i_on.append(on); i_off.append(off)
        bo, io_ = np.mean(b_on, 0), np.mean(i_on, 0)
        isn = np.isin(np.array(kl), list(tg))
        assert (np.abs((io_ - bo)[~isn]) < 1e-12).all(), (l, 'N1p 以外が動いた')
        Gl = G[G.new_lane == l]
        o = dict(n_mol=len(kl), n1p=int(isn.sum()), d_on=round(float((io_ - bo).mean()), 5), d_off=round(float((np.mean(i_off, 0) - np.mean(b_off, 0)).mean()), 5),
                 d_on_n1p=round(float((io_ - bo)[isn].mean()), 4), ci95_n1p=boot_mean((io_ - bo)[isn]))
        for c in sorted(set(Gl.layer)):
            mm = (Gl.layer == c).values
            o[f'layer|{c}'] = dict(n=int(mm.sum()), n1p=int((mm & isn).sum()), d=round(float((io_ - bo)[mm].mean()), 5))
        out[l] = o
        log('守り', l, json.dumps(o, ensure_ascii=False))
    return out


def stage_guards():
    pj = os.path.join(EV, 'guards3.json'); assert not os.path.exists(pj), pj
    missing = [l for l in FX.GLANES if not os.path.exists(os.path.join(N1GL, f'{l}.parquet'))]
    assert not missing, ('段 1 の表が無い lane', missing)
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    feats, _ = FA.feats_mono()
    TH = pickle.load(open(os.path.join(PR, 'p137/fit/s1/res.pkl'), 'rb'))['TH']
    g3 = guards3(feats, TH)
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(prop='PROP-139', id='p139-s2', part='守り 3 つ (記述)', guards3=g3, secs=round(time.time() - T0, 1)), open(pj, 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='main', choices=['main', 'guards'])
    a = ap.parse_args()
    sys.exit(main() if a.stage == 'main' else stage_guards())
