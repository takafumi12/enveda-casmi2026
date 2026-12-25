"""PROP-139 考察の段 (偽陰性の検討、11-12 ユーザー指示、.venv・CPU・学習なし): 腕 I の tie が「本当は効くのに見えない」偽陰性かを
data/processed/p139_fn_task.txt の 6 点で数える。判定 (p139-s2) は変えない。全部記述 (値を見た後の腕は事後選択と明記)。

 (1) 検出力: s = p139-s2 の s で、真の効き目 μ ごとに「点 ≤ 観測 −0.00021」「tie」「rejected」の確率。LB の物差しの SE も
 (3) 装置・付け替えの種類: EV1 の N1p と模擬 90 分子を装置の型 (timsTOF / QTOF / FT・Orbitrap / 他) に分け、ΔRR・proxy の強さ
     (正解が同じ式の群の 1 位の率)・proxy と実の MH の GL の Spearman。test 型 (J-np・E180) の構成と並べる (p097-prep の数)
 (4) D(f): N1p の層 (C1・C2a・C2b) × 種類 (NH4 だけ / WL を含む) の ΔRR を、test の層の配分の格子で重み直す (分子の bootstrap)
 (5) 損の機序: 照合の最大 (lib の分子の最大) の帯ごとの ΔRR、範囲を絞った腕 (C2 だけ・照合の弱い分子だけ) の D_EV1 (分子ごとに独立なので
     per_mol の差に印を掛けるだけ。値を見た後の腕 = 事後選択)
 ⓪  frag の検査: 保存の 10 本の C で、N1p の行の frag の 4 列を欠けにした腕 (base_nf・I_nf) を予測し直す。I_nf − base_nf と I − base を並べ、
     「GLACIER 有り ∧ ICE 欠け ∧ frag 有り」(学習に無い組み合わせ) が損を作るか (§7.4 ⓪) を見る
出力: experiments/evidence/p139-fn/fn.json、分子ごとの表 data/processed/p139/fn/ (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p139/fn_check.py
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137')); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
import fit_x as FX  # noqa: E402
import gate0_count as G0  # noqa: E402
import gate_u as GU  # noqa: E402
import judge as JG  # noqa: E402
import lightgbm as lgb  # noqa: E402

FA, F4 = FX.FA, FX.F4
PR = JG.PR
EV = os.path.join(ROOT, 'experiments/evidence/p139-fn')
OUTP = os.path.join(PR, 'p139/fn')
GL4, ICE4 = GU.GL4, GU.ICE4
FRAG4 = ['frag_z', 'frag_gap', 'frag_mrank', 'frag_mz']
SPL, LAY, W = FX.SPL, ('C1', 'C2a', 'C2b'), F4.W
TIE = 0.0022
T0 = time.time()


def log(*a):
    print(f'[p139 fn {time.time() - T0:.0f}s]', *a, flush=True)


def inst_class(s):
    s = str(s).lower()
    if 'tims' in s:
        return 'timsTOF'
    if 'orbitrap' in s or 'ft' in s:
        return 'FT'
    if 'tof' in s:
        return 'QTOF'
    return 'other'


def bmean(d, n=4000, seed=139):
    return JG.boot_mean(d, n=n, seed=seed)


def power(pt, s):
    out = {}
    for mu in (0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0045):
        p_le_obs = norm.cdf((pt - mu) / s)
        # 点 ~ N(mu, s): positive = lo > 0 ∧ 点 ≥ TIE、rejected = hi < 0
        p_pos = 1 - norm.cdf((max(TIE, 1.96 * s) - mu) / s)
        p_rej = norm.cdf((-1.96 * s - mu) / s)
        out[f'{mu:+.4f}'] = dict(p_point_le_obs=round(float(p_le_obs), 5), p_tie=round(float(1 - p_pos - p_rej), 4),
                                 p_positive=round(float(p_pos), 4), p_rejected=round(float(p_rej), 5))
    # 観測からの片側の上限 (正規): μ がこの値より大きいと観測以下が出る確率 < 5%・1%
    out['mu_upper_95'] = round(pt + 1.645 * s, 5); out['mu_upper_99'] = round(pt + 2.326 * s, 5)
    return out


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    J = json.load(open(os.path.join(ROOT, 'experiments/evidence/p139-s2/judge.json')))
    pt, s = J['main']['pt'], J['main']['s']
    rep = dict(prop='PROP-139', id='p139-fn', base='p139-s2', power=power(pt, s))
    PM = pd.read_parquet(os.path.join(PR, 'p139/s2/ev1_per_mol.parquet'))
    lay = PM.layer.values; nl = {c: int((lay == c).sum()) for c in LAY}
    d_on = (PM.I_on - PM.base_on).values; d_off = (PM.I_off - PM.base_off).values
    n1p = PM.n1p.values
    assert abs(JG.dev1(d_on, lay, nl) - pt) < 1e-5, 'per_mol と judge.json の主の値が合わない'
    # ---------------- 表と分子の属性
    feats, _ = FA.feats_mono()
    E, ke, mk = FX.frame()
    assert list(PM.molecule_id) == list(ke)
    Fe = FX.fe_lane('ev1')
    A = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=sorted(set(feats) | {'molecule_id', 'formula', 'gl'}))
    A['molecule_id'] = A.molecule_id.astype(str)
    assert len(A) == len(Fe) and (A.molecule_id.values == Fe.molecule_id.values).all()
    y = Fe.y.values.astype(bool)
    T = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type'])
    T['molecule_id'] = T.molecule_id.astype(str)
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'source'])
    M['molecule_id'] = M.molecule_id.astype(str); src = dict(zip(M.molecule_id, M.source))
    Tp = T[T.adduct.isin(G0.PROXY)].assign(ic=lambda x: x.instrument_type.map(inst_class))
    inst = Tp.groupby('molecule_id').ic.agg(lambda a: a.value_counts().index[0])
    n1p_ids = set(PM.molecule_id[n1p]); sim_ids = set(PM.molecule_id[PM.sim.values])
    assert len(n1p_ids) == 176 and len(sim_ids) == 90
    PM['inst'] = PM.molecule_id.map(inst).fillna('-'); PM['source'] = PM.molecule_id.map(src)
    libmax = A.groupby('molecule_id').lib.max()
    PM['libmax'] = PM.molecule_id.map(libmax)
    PM['d_on'] = d_on; PM['d_off'] = d_off
    # ---------------- (3) 装置
    rows_n1p = np.where(A.molecule_id.isin(n1p_ids).values)[0]
    rows_sim = np.where(A.molecule_id.isin(sim_ids).values)[0]
    raw_I = JG.px_raw('ev1', A.molecule_id.values[rows_n1p], Fe.smiles.values[rows_n1p])
    raw_S = JG.px_raw('ev1_sim', A.molecule_id.values[rows_sim], Fe.smiles.values[rows_sim], prefix='sim:')

    def top1(rows, score):
        """分子ごと: 正解と同じ式の群 (有限の点が 2 本以上) で正解が 1 位か (群が無ければ NaN)"""
        D = pd.DataFrame(dict(m=A.molecule_id.values[rows], f=A.formula.values[rows], y=y[rows], s=score)).dropna(subset=['s'])
        out = {}
        for m, g in D.groupby('m'):
            t = g[g.y]
            if not len(t):
                continue
            gg = g[g.f == t.f.iloc[0]]
            if len(gg) < 2:
                continue
            out[m] = float(t.s.max() >= gg.s.max() - 1e-12)
        return pd.Series(out)
    t1_px = top1(rows_n1p, raw_I); t1_spx = top1(rows_sim, raw_S); t1_sreal = top1(rows_sim, A.gl.values[rows_sim])
    rho = {}
    for m, g in pd.DataFrame(dict(m=A.molecule_id.values[rows_sim], p=raw_S, r=A.gl.values[rows_sim])).groupby('m'):
        g = g.dropna()
        if len(g) >= 4 and g.p.std() > 0 and g.r.std() > 0:
            rho[m] = float(g.p.rank().corr(g.r.rank()))
    rho = pd.Series(rho)
    by_inst = {}
    for ic in ('timsTOF', 'QTOF', 'FT', 'other'):
        mN = n1p & (PM.inst.values == ic); mS = PM.sim.values & (PM.inst.values == ic)
        idsN = PM.molecule_id[mN]; idsS = PM.molecule_id[mS]
        by_inst[ic] = dict(
            n1p=dict(n=int(mN.sum()), layers={c: int((mN & (lay == c)).sum()) for c in LAY}, rr_base=round(float(PM.base_on[mN].mean()), 4) if mN.any() else None,
                     dRR_on=round(float(d_on[mN].mean()), 4) if mN.any() else None, ci=bmean(d_on[mN]), up=int((d_on[mN] > 1e-9).sum()), down=int((d_on[mN] < -1e-9).sum()),
                     px_top1=round(float(t1_px.reindex(idsN).mean()), 3) if mN.any() else None, n_top1=int(t1_px.reindex(idsN).notna().sum()),
                     kinds=PM.kind[mN].value_counts().to_dict()),
            sim=dict(n=int(mS.sum()), rho_median=round(float(rho.reindex(idsS).median()), 3) if mS.any() else None, n_rho=int(rho.reindex(idsS).notna().sum()),
                     px_top1=round(float(t1_spx.reindex(idsS).mean()), 3) if mS.any() else None,
                     real_top1=round(float(t1_sreal.reindex(idsS).mean()), 3) if mS.any() else None))
    rep['by_instrument'] = by_inst
    rep['n1p_by_source'] = {k: dict(n=int(len(g)), dRR_on=round(float(g.d_on.mean()), 4), ci=bmean(g.d_on.values), inst=g.inst.value_counts().to_dict(),
                                    kinds=g.kind.value_counts().to_dict()) for k, g in PM[n1p].groupby('source')}
    rep['testtype_composition'] = dict(
        J_np_N1=dict(n=20, nh4=19, wl=1, inst='timsTOF', src='p097-prep (np-examples 250 構造、test に最も近い)'),
        E180_N1=dict(n=1094, nh4=261, wl=834, src='p097-prep'),
        EV1_N1p=dict(n=176, nh4_only=124, wl_only=48, both=4, timsTOF=int((n1p & (PM.inst.values == 'timsTOF')).sum()), src='p139-gate0'),
        note='test は全部 timsTOF。EV1 の N1p の timsTOF は np_examples の C1 だけ')
    # 種類の重み直し: N1p の ΔRR を種類 (NH4 だけ / WL を含む) の J-np の配分 (19/20 NH4) で
    kd = PM.kind.values
    g_nh4 = d_on[n1p & (kd == 'NH4_only')]; g_wl = d_on[n1p & (kd != 'NH4_only')]
    rng = np.random.default_rng(139)
    bs = []
    for _ in range(4000):
        a = g_nh4[rng.integers(0, len(g_nh4), len(g_nh4))].mean(); b = g_wl[rng.integers(0, len(g_wl), len(g_wl))].mean()
        bs.append((19 * a + 1 * b) / 20)
    rep['kind_reweight_jnp'] = dict(g_nh4=round(float(g_nh4.mean()), 4), g_wl=round(float(g_wl.mean()), 4),
                                    g_jnp_mix=round(float((19 * g_nh4.mean() + g_wl.mean()) / 20), 4),
                                    ci=[round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)])
    # ---------------- (4) D(f): 層 × 種類、層の配分の格子
    cell = {}
    for c in LAY:
        for k, mk_ in (('nh4', kd == 'NH4_only'), ('wl', kd != 'NH4_only')):
            m = n1p & (lay == c) & mk_
            cell[f'{c}|{k}'] = dict(n=int(m.sum()), dRR=round(float(d_on[m].mean()), 4) if m.any() else None, ci=bmean(d_on[m]), up=int((d_on[m] > 1e-9).sum()),
                                    down=int((d_on[m] < -1e-9).sum()))
    gl = {c: d_on[n1p & (lay == c)] for c in LAY}
    B = {c: np.array([gl[c][rng.integers(0, len(gl[c]), len(gl[c]))].mean() for _ in range(4000)]) for c in LAY}
    grid = []
    for p1 in np.arange(0, 1.0001, 0.1):
        for p2a in np.arange(0, 1.0001 - p1, 0.1):
            p2b = 1 - p1 - p2a
            g = p1 * gl['C1'].mean() + p2a * gl['C2a'].mean() + p2b * gl['C2b'].mean()
            gb = p1 * B['C1'] + p2a * B['C2a'] + p2b * B['C2b']
            grid.append(dict(pi=[round(p1, 1), round(p2a, 1), round(float(p2b), 1)], g=round(float(g), 4), p_pos=round(float((gb > 0).mean()), 3)))
    ref = {}
    for nm, pi in (('EV1_N1p', (72 / 176, 68 / 176, 36 / 176)), ('weights_0.2_0.3_0.3', (0.25, 0.375, 0.375)), ('equal', (1 / 3, 1 / 3, 1 / 3)),
                   ('C1_heavy_0.6', (0.6, 0.2, 0.2)), ('C2b_heavy_0.6', (0.2, 0.2, 0.6))):
        g = sum(p * gl[c].mean() for p, c in zip(pi, LAY)); gb = sum(p * B[c] for p, c in zip(pi, LAY))
        ref[nm] = dict(pi=[round(x, 3) for x in pi], g=round(float(g), 4), ci=[round(float(np.quantile(gb, .025)), 4), round(float(np.quantile(gb, .975)), 4)],
                       p_pos=round(float((gb > 0).mean()), 3), lb_f076=round(float(0.076 * g), 5), lb_f112=round(float(0.112 * g), 5))
    rep['Df'] = dict(cells=cell, ref=ref, grid=grid,
                     sign_boundary_note='g = Σ π_c × 層の N1p の平均 ΔRR (守りつき)。LB の見込み = f (test の N1p の割合 0.076〜0.112) × g')
    # LB の SE (public 124 分子、N1p の分子の ΔRR の SD から)
    sd = float(d_on[n1p].std(ddof=1))
    rep['lb_scale'] = {f'f{f}': dict(n_n1p=round(124 * f, 1), se_lb=round(sd * np.sqrt(124 * f) / 124, 5)) for f in (0.076, 0.112)}
    rep['lb_scale']['sd_dRR_n1p'] = round(sd, 4); rep['lb_scale']['frac_moved'] = round(float((np.abs(d_on[n1p]) > 1e-9).mean()), 3)
    # ---------------- (5) 照合の帯・絞った腕 (事後選択)
    q = np.quantile(PM.libmax[n1p].dropna(), [1 / 3, 2 / 3])
    band = np.where(PM.libmax.values <= q[0], 'lo', np.where(PM.libmax.values <= q[1], 'mid', 'hi'))
    lib_tab = {}
    for b in ('lo', 'mid', 'hi'):
        for c in LAY + ('all',):
            m = n1p & (band == b) & ((lay == c) if c != 'all' else True)
            if m.any():
                lib_tab[f'{b}|{c}'] = dict(n=int(m.sum()), rr_base=round(float(PM.base_on[m].mean()), 3), dRR_on=round(float(d_on[m].mean()), 4),
                                           dRR_off=round(float(d_off[m].mean()), 4), ci=bmean(d_on[m]), down=int((d_on[m] < -1e-9).sum()), up=int((d_on[m] > 1e-9).sum()))
    def arm(mask):
        dd = np.where(mask, d_on, 0.0)
        ids = np.where(mask)[0]
        b = []
        for _ in range(2000):   # 対象の分子の bootstrap (他の分子は差 0)
            pick = ids[rng.integers(0, len(ids), len(ids))]
            z = np.zeros_like(dd); np.add.at(z, pick, d_on[pick])
            b.append(JG.dev1(z, lay, nl))
        return dict(n=int(mask.sum()), dD_EV1=round(JG.dev1(dd, lay, nl), 5), ci=[round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)])
    arms = dict(all_I=arm(n1p), C2_only=arm(n1p & (lay != 'C1')), C2b_only=arm(n1p & (lay == 'C2b')))
    for thr_nm, thr in (('lib_le_q33', q[0]), ('lib_le_q67', q[1])):
        arms[thr_nm] = arm(n1p & (PM.libmax.values <= thr))
    rep['mech'] = dict(lib_q=[round(float(x), 4) for x in q], lib_band=lib_tab, arms=arms,
                       note='腕は値を見た後に選んだ (事後選択)。C の層は test で分からないので C2_only は実装できない上限。照合の帯は分子の lib の最大')
    log('前段 (1)(3)(4)(5) 済み')
    # ---------------- ⓪ frag を欠けにした腕 (保存の 10 本の C で予測し直す)
    X = pickle.load(open(os.path.join(PR, 'p137/fit/s1/res.pkl'), 'rb')); TH = X['TH']
    fI = GU.fill_gl(A, A.index[rows_n1p], raw_I)
    VAR = dict(I=(fI, False), base_nf=(None, True), I_nf=(fI, True))
    assert A.iloc[rows_n1p][FRAG4].notna().any(axis=1).groupby(A.molecule_id.values[rows_n1p]).any().mean() > 0.85, 'N1p の frag の点が想定より少ない'
    ss = FX.seal_sets()['near']
    keys = ['base'] + list(VAR)
    res = {k: {} for k in keys}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {k: {} for k in keys}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            pr = FX.load_pred(nm); sd_ = pr['seeds'][:8]
            P_ = np.vstack([pr['pred']['ev1'][x][0] for x in sd_]); R_ = np.vstack([pr['pred']['ev1'][x][1] for x in sd_])
            th = TH[nm]['theta_value']
            md = os.path.join(FX.OUT, 'arms', nm, 'models')
            Bs = [lgb.Booster(model_file=os.path.join(md, f'{nm}_crossonly_s{x}.txt')) for x in sd_]
            PK = {'base': (P_, R_)}
            for k, (g4, nf) in VAR.items():
                Xk = A.iloc[rows_n1p][feats].copy()
                if g4 is not None:
                    Xk[GL4] = g4.values
                if nf:
                    Xk[FRAG4] = np.nan
                Pk, Rk = P_.copy(), R_.copy()
                for i, b in enumerate(Bs):
                    Pk[i][rows_n1p] = b.predict(Xk); Rk[i][rows_n1p] = b.predict(Xk, raw_score=True)
                PK[k] = (Pk, Rk)
            for k, (Pk, Rk) in PK.items():
                on, off, _, _ = FX.rr_agg(Pk.mean(0), Rk.mean(0), th, ke)
                rr[k][h] = dict(on=on, off=off)
            log(nm, '済み')
        for k in keys:
            res[k][r] = {v: FX.combine(E, rr[k][0][v], rr[k][1][v], C0, C1_, n0, n1)[0] for v in ('on', 'off')}
    XB = {k: {v: np.mean([res[k][r][v] for r in SPL], 0) for v in ('on', 'off')} for k in keys}
    dchk = float(np.max(np.abs(XB['I']['on'] - XB['base']['on'] - d_on)))
    assert dchk < 1e-9, ('腕 I の作り直しが p139-s2 と違う', dchk)
    nf = {}
    for v in ('on', 'off'):
        pairs = dict(I_minus_base=('I', 'base'), Inf_minus_basenf=('I_nf', 'base_nf'), basenf_minus_base=('base_nf', 'base'), Inf_minus_base=('I_nf', 'base'))
        nf[v] = {}
        for nm_, (ka, kb) in pairs.items():
            dd = XB[ka][v] - XB[kb][v]
            nf[v][nm_] = dict(dD_EV1=round(JG.dev1(dd, lay, nl), 5), dRR_n1p=round(float(dd[n1p].mean()), 4), ci=bmean(dd[n1p]),
                              up=int((dd[n1p] > 1e-9).sum()), down=int((dd[n1p] < -1e-9).sum()),
                              by_layer={c: round(float(dd[n1p & (lay == c)].mean()), 4) for c in LAY},
                              by_split=[round(JG.dev1(res[ka][r][v] - res[kb][r][v], lay, nl), 5) for r in SPL])
    rep['frag_check'] = dict(res=nf, identity_I_vs_s2=dchk,
                             note='base_nf = N1p の frag の 4 列を欠けに (GL も空)、I_nf = GL を proxy で埋め frag を欠けに = 学習に有る組み合わせに近い形'
                                  ' (GL 有り ∧ ICE 欠け ∧ frag 欠け、模擬の形 ② と同じ)。値を見た後の診断で判定は変えない')
    PM.assign(base_nf_on=XB['base_nf']['on'], I_nf_on=XB['I_nf']['on']).to_parquet(os.path.join(OUTP, 'ev1_per_mol_fn.parquet'), index=False)
    rep['secs'] = round(time.time() - T0, 1)
    json.dump(rep, open(os.path.join(EV, 'fn.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('出力', os.path.join(EV, 'fn.json'))


if __name__ == '__main__':
    main()
