"""PROP-139 段 0 の上限の gate (起案の段の見立ての検査、.venv・CPU 数分、学習なし): 設計レビュー B1 / §1.2 (b)・§2 段 0 (b)。

EV1 の N1p の分子 ([M+H]+ が無く [M+NH4]+ か [M-H2O+H]+ を持つ陽イオンの分子) の行の GLACIER の 4 列 (gl_z・gl_rank・gl_mrank・gl_mgap)
を「正解が同じ式の群でも分子の中でも 1 位、他の候補は無作為の順」の点で埋め、PROP-137 の交差の 10 本 (NPX、まとめた C、θ は p137-s1 の規則の値)
で採点し直した ΔD_EV1^x = 上限 U を出す。ICE の点の有り / 無しで分けて読む (値の前の規則は PROP doc §3.1・§3.3)。

点の作り: 他の候補の raw の GL の点は EV1 の MH の分子の raw の GL の点 (61,017 行) から無作為に iid で引き、正解の行は
その分子の他の候補の最大 + MH の分子の 1 位と 2 位の差の中央値 (0.0124)。4 列は c125.feat.grp_z (gl_z・gl_rank) と
p128_table.mol_rank_gap (gl_mrank・gl_mgap) の式をそのまま。無作為の引きは 5 通り (rng 1390..1394)。
併記 (記述): rand = 正解を優遇しない無作為の点だけで埋める (埋めた列の水準そのものの効き) / mh_empty = MH の分子の GL の 4 列を欠けにする
(C の中での GLACIER の値、段 0 (c) の前半)。

identity control: (1) 保存の重みで N1p の行を埋めずに予測し直した点が pred.pkl と一致 (2) pred.pkl から作り直した NPX+守り の分子ごとの RR が
p137-s1 の res.pkl の XB['on'] と全分子一致 (3) 腕 U・rand で N1p 以外の分子の RR が 1 分子も動かない。
出力: experiments/evidence/p139-gate-u/gate_u.json (分子ごとの表は data/processed/p139/gate_u/ に、git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p139/gate_u.py
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137'))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402
import gate0_count as G0  # noqa: E402
import lightgbm as lgb  # noqa: E402

FA, F4 = FX.FA, FX.F4
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
OUT_EV = os.path.join(ROOT, 'experiments/evidence/p139-gate-u')
OUT_PR = os.path.join(PR, 'p139/gate_u')
GL4 = ['gl_z', 'gl_rank', 'gl_mrank', 'gl_mgap']
ICE4 = ['ice_z', 'ice_rank', 'ice_mrank', 'ice_mgap']
SPL = FX.SPL
DRAWS = [1390, 1391, 1392, 1393, 1394]
LAY = ('C1', 'C2a', 'C2b')
T0 = time.time()


def log(*a):
    print(f'[p139 gate_u {time.time() - T0:.0f}s]', *a, flush=True)


def fill_gl(A, rows, raw):
    """A (EV1 の表、feats + molecule_id・formula) の rows の行の raw の GL の点を raw にして 4 列を作り直す (分子の単位で全行)"""
    sub = A.loc[rows, ['molecule_id', 'formula']].copy()
    sub['gl'] = raw
    from c125 import feat as CF   # grp_z
    import p128_table as T8       # mol_rank_gap
    z, rk = CF.grp_z(sub, 'gl')
    mr, mg = T8.mol_rank_gap(sub, 'gl')
    out = A.loc[rows, GL4].copy()
    out['gl_z'] = z; out['gl_rank'] = rk; out['gl_mrank'] = mr.values; out['gl_mgap'] = mg.values
    return out


def main():
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    feats, _ = FA.feats_mono()
    E, ke, mk = FX.frame()
    lay = E.layer.values
    X = pickle.load(open(os.path.join(PR, 'p137/fit/s1/res.pkl'), 'rb'))
    TH = X['TH']
    assert list(X['E'].molecule_id) == ke, 'res.pkl の分子の並びが frame と違う'
    Fe = FX.fe_lane('ev1')
    A = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=sorted(set(feats) | {'molecule_id', 'formula', 'gl'}))
    A['molecule_id'] = A.molecule_id.astype(str)
    assert len(A) == len(Fe) and (A.molecule_id.values == Fe.molecule_id.values).all(), 'feat と fe_lane の行の並びが違う'
    y = Fe.y.values.astype(bool)
    # ---- 分子の型 (gate0 と同じ式)
    T = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    T['molecule_id'] = T.molecule_id.astype(str)
    mt = G0.mol_type(T)
    n1p = set(mt.index[mt == 'N1p']); mh = set(mt.index[mt == 'MH'])
    assert len(n1p) == 176, len(n1p)
    Tp = T[T.molecule_id.isin(n1p) & T.adduct.isin(G0.PROXY)]
    kinds = Tp.groupby('molecule_id').adduct.agg(lambda a: 'NH4_only' if set(a) == {'[M+NH4]+'} else ('WL_only' if set(a) == {'[M-H2O+H]+'} else 'both'))
    ice_mol = A.assign(i=A[ICE4].notna().any(axis=1)).groupby('molecule_id').i.any()
    rows_n1p = np.where(A.molecule_id.isin(n1p).values)[0]
    rows_mh = np.where(A.molecule_id.isin(mh).values)[0]
    assert A.iloc[rows_n1p][GL4].notna().sum().sum() == 0, 'N1p の GL の列が既に埋まっている'
    log('N1p 行', len(rows_n1p), 'MH 行', len(rows_mh))
    # ---- 埋める点 (腕ごと: 行 → 4 列)
    pool = A.gl.values[np.isin(A.molecule_id.values, list(mh)) & np.isfinite(A.gl.values)]
    assert len(pool) > 50000, len(pool)
    GAP = 0.012423
    mids_r = A.molecule_id.values[rows_n1p]
    VAR = {}
    for d in DRAWS:
        rng = np.random.default_rng(d)
        raw = rng.choice(pool, size=len(rows_n1p), replace=True)
        rand = raw.copy()
        s = pd.Series(raw, index=rows_n1p)
        ytr = y[rows_n1p]
        oth_max = s[~ytr].groupby(mids_r[~ytr]).max()
        tmax = pd.Series(mids_r[ytr]).map(oth_max).fillna(float(np.max(pool))).values + GAP
        raw[ytr] = tmax
        VAR[f'U_{d}'] = fill_gl(A, A.index[rows_n1p], raw)
        VAR[f'rand_{d}'] = fill_gl(A, A.index[rows_n1p], rand)
        # 正解の行が分子の 1 位・群の 1 位・mgap 0 であることを確かめる
        v = VAR[f'U_{d}']; tr = v.values[ytr]
        assert (tr[:, 2] == 1).all() and (tr[:, 3] == 0).all(), '正解の行が分子の 1 位になっていない'
        assert ((tr[:, 1] == 1) | np.isnan(tr[:, 1])).all()
    mhe = A.loc[A.index[rows_mh], GL4].copy(); mhe[:] = np.nan
    VAR['mh_empty'] = mhe
    # mh_ideal (記述、11-12 追加): MH の分子に同じ理想の点 (正解が 1 位・他は MH の点から iid) を入れる → 実の GL の値 / 理想の値 の比 (MH の上で)
    rng = np.random.default_rng(DRAWS[0])
    mids_h = A.molecule_id.values[rows_mh]; ytr_h = y[rows_mh]
    raw_h = rng.choice(pool, size=len(rows_mh), replace=True)
    sh = pd.Series(raw_h, index=rows_mh)
    omx = sh[~ytr_h].groupby(mids_h[~ytr_h]).max()
    raw_h[ytr_h] = pd.Series(mids_h[ytr_h]).map(omx).fillna(float(np.max(pool))).values + GAP
    VAR['mh_ideal'] = fill_gl(A, A.index[rows_mh], raw_h)
    ROWS = {k: (rows_mh if k.startswith('mh_') else rows_n1p) for k in VAR}
    # ---- 腕ごと (10 本の C) に予測し直す
    ss = FX.seal_sets()['near']
    res = {k: {v: {} for v in ('on', 'off')} for k in ['base'] + list(VAR)}
    fire = {k: {} for k in ['base'] + list(VAR)}
    p0s = {k: {} for k in ['base'] + list(VAR)}
    ident = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {k: {} for k in res}
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            pr = FX.load_pred(nm)
            sd = pr['seeds'][:8]
            P_ = np.vstack([pr['pred']['ev1'][x][0] for x in sd]); R_ = np.vstack([pr['pred']['ev1'][x][1] for x in sd])
            th = TH[nm]['theta_value']
            md = os.path.join(FX.OUT, 'arms', nm, 'models')
            B = [lgb.Booster(model_file=os.path.join(md, f'{nm}_crossonly_s{x}.txt')) for x in sd]
            # identity (1): N1p の行を埋めずに予測し直して pred.pkl と一致
            Xn = A.iloc[rows_n1p][feats]
            mx = max(float(np.max(np.abs(b.predict(Xn, raw_score=True) - R_[i][rows_n1p]))) for i, b in enumerate(B))
            ident[nm] = mx
            assert mx < 1e-9, (nm, '保存の重みの予測が pred.pkl と違う', mx)
            for k in res:
                if k == 'base':
                    Pk, Rk = P_, R_
                else:
                    rw = ROWS[k]
                    Xk = A.iloc[rw][feats].copy()
                    Xk[GL4] = VAR[k].values
                    Pk, Rk = P_.copy(), R_.copy()
                    for i, b in enumerate(B):
                        Pk[i][rw] = b.predict(Xk); Rk[i][rw] = b.predict(Xk, raw_score=True)
                on, off, fr, p0 = FX.rr_agg(Pk.mean(0), Rk.mean(0), th, ke)
                rr[k][h] = dict(on=on, off=off)
                fire[k][nm] = fr; p0s[k][nm] = p0
            log(nm, '済み')
        for k in res:
            for v in ('on', 'off'):
                res[k][v][r], _, _ = FX.combine(E, rr[k][0][v], rr[k][1][v], C0, C1_, n0, n1)
    XB = {k: {v: np.mean([res[k][v][r] for r in SPL], 0) for v in ('on', 'off')} for k in res}
    # identity (2)
    d2 = float(np.max(np.abs(XB['base']['on'] - X['XB']['on']))); d2o = float(np.max(np.abs(XB['base']['off'] - X['XB']['off'])))
    assert d2 < 1e-12 and d2o < 1e-12, ('NPX+守りの作り直しが p137-s1 と違う', d2, d2o)
    log('identity ok', d2, d2o)
    # ---- 集計
    kearr = np.array(ke)
    is_n1p = np.isin(kearr, list(n1p)); is_mh = np.isin(kearr, list(mh))
    ice = np.array([bool(ice_mol.get(m, False)) for m in ke])
    kd = np.array([kinds.get(m, '') for m in ke])
    nl = {c: int((lay == c).sum()) for c in LAY}
    grp = dict(n1p=is_n1p, n1p_ice=is_n1p & ice, n1p_noice=is_n1p & ~ice, n1p_nh4only=is_n1p & (kd == 'NH4_only'),
               n1p_wl=is_n1p & (kd != 'NH4_only'), n1p_C1=is_n1p & (lay == 'C1'), n1p_C2a=is_n1p & (lay == 'C2a'), n1p_C2b=is_n1p & (lay == 'C2b'),
               mh=is_mh)
    for c in LAY:
        grp[f'n1p_noice_{c}'] = grp['n1p_noice'] & (lay == c)

    def dev1(d, m=None):
        m = np.ones(len(d), bool) if m is None else m
        return float(sum(F4.W[c] * d[(lay == c) & m].sum() / nl[c] for c in LAY))

    def summ(k, v):
        d = XB[k][v] - XB['base'][v]
        o = dict(D_EV1x=round(dev1(d), 5), by_layer={c: round(float(d[lay == c].mean()), 5) for c in LAY})
        o['groups'] = {}
        for g, m in grp.items():
            if not m.any():
                continue
            o['groups'][g] = dict(n=int(m.sum()), dD_EV1=round(dev1(d, m), 5), dRR_mean=round(float(d[m].mean()), 4),
                                  rr_base=round(float(XB['base'][v][m].mean()), 4),
                                  moved=int((np.abs(d[m]) > 1e-9).sum()), up=int((d[m] > 1e-9).sum()), down=int((d[m] < -1e-9).sum()))
        o['by_split'] = {r: round(dev1(res[k][v][r] - res['base'][v][r]), 5) for r in SPL}
        return o, d

    rep = dict(prop='PROP-139', id='p139-gate-u', stage='段 0 の上限の gate (起案の段の見立ての検査、保存物と CPU だけ)',
               base='NPX+守り (p137-s1 の交差の 10 本、まとめた C 8 seed、θ は規則の値、割り 5 通りの分子ごとの平均)',
               fill='他の候補 = EV1 の MH の raw の GL の点から iid、正解 = 他の最大 + 0.0124 (MH の 1 位 − 2 位の中央値)。4 列は grp_z・mol_rank_gap',
               draws=DRAWS, identity=dict(pred_pkl_max_abs_raw=ident, xb_on_max_abs=d2, xb_off_max_abs=d2o),
               counts=dict(n1p=int(is_n1p.sum()), n1p_ice=int(grp['n1p_ice'].sum()), n1p_noice=int(grp['n1p_noice'].sum()),
                           n1p_rows=int(len(rows_n1p)), mh_rows=int(len(rows_mh)), pool=int(len(pool))), arms={})
    D = {}
    for k in VAR:
        for v in ('on', 'off'):
            rep['arms'].setdefault(k, {})[v], D[(k, v)] = summ(k, v)
        if not k.startswith('mh_'):
            dd = D[(k, 'on')]
            assert (np.abs(dd[~is_n1p]) < 1e-12).all(), (k, 'N1p 以外の分子の RR が動いた (配線の誤り)', int((np.abs(dd[~is_n1p]) >= 1e-12).sum()))
    # ---- 守りの発火と上書き (10 本の C ごと・採点した分子だけ、平均)
    US = X['USE']
    def gstat(k):
        o = {}
        for g in ('n1p', 'n1p_ice', 'n1p_noice'):
            m = grp[g]
            fr, ow = [], []
            for r in SPL:
                for h in (0, 1):
                    nm = f'NPX_{r}_h{h}'; u = US[r][h] & m
                    fr.append(float(fire[k][nm][u].mean())); ow.append(int(((p0s[k][nm] == 1) & fire[k][nm] & u).sum()))
            o[g] = dict(fire_rate=round(float(np.mean(fr)), 4), overwrite=round(float(np.mean(ow)), 2))
        return o
    rep['guard'] = {k: gstat(k) for k in ['base', f'U_{DRAWS[0]}', f'rand_{DRAWS[0]}']}
    # ---- 平均 (無作為の引き 5 通り) と規則
    def avg(prefix, v, path):
        xs = []
        for d in DRAWS:
            o = rep['arms'][f'{prefix}_{d}'][v]
            for p in path:
                o = o[p]
            xs.append(o)
        return dict(mean=round(float(np.mean(xs)), 5), min=round(float(np.min(xs)), 5), max=round(float(np.max(xs)), 5))
    U = avg('U', 'on', ['D_EV1x'])
    mv = {g: avg('U', 'on', ['groups', g, 'moved']) for g in ('n1p', 'n1p_ice', 'n1p_noice')}
    nno = int(grp['n1p_noice'].sum())
    # 動いた分子の割合: 5 通りの引きの平均の分子ごとの RR で数える (主) と引きごとの数の平均 (併記)
    dU = np.mean([D[(f'U_{d}', 'on')] for d in DRAWS], 0)
    moved_noice_avg = int((np.abs(dU[grp['n1p_noice']]) > 1e-9).sum())
    summary = dict(U_D_EV1x=U, U_noguard=avg('U', 'off', ['D_EV1x']), rand_D_EV1x=avg('rand', 'on', ['D_EV1x']),
                   mh_empty_D_EV1x=rep['arms']['mh_empty']['on']['D_EV1x'],
                   U_groups={g: dict(dD_EV1=avg('U', 'on', ['groups', g, 'dD_EV1']), dRR=avg('U', 'on', ['groups', g, 'dRR_mean']))
                             for g in grp if g != 'mh'},
                   rand_groups={g: dict(dD_EV1=avg('rand', 'on', ['groups', g, 'dD_EV1']), dRR=avg('rand', 'on', ['groups', g, 'dRR_mean']))
                                for g in ('n1p', 'n1p_ice', 'n1p_noice')},
                   moved=mv, moved_noice_of_draw_mean=moved_noice_avg, n_noice=nno)
    share = moved_noice_avg / nno
    # 実の GL の値 / 理想の値 (MH の上、D_EV1^x の単位)。値の前の規則には入れない (記述)
    real_mh = -rep['arms']['mh_empty']['on']['D_EV1x']
    ideal_mh = rep['arms']['mh_ideal']['on']['D_EV1x'] - rep['arms']['mh_empty']['on']['D_EV1x']
    summary['mh_real_over_ideal'] = dict(real=round(real_mh, 5), ideal=round(ideal_mh, 5), ratio=round(real_mh / ideal_mh, 4) if ideal_mh else None,
                                         g_alt=round(0.54 * U['mean'] * (real_mh / ideal_mh) / 0.086, 4) if ideal_mh else None,
                                         D_EV1_alt=round(0.54 * U['mean'] * (real_mh / ideal_mh), 5) if ideal_mh else None,
                                         note='記述: U × (MH の実 / 理想) × 0.54 = 理想の点を実の GL の強さに縮めた見込み。規則 (U × 0.54) は替えない')
    rule = dict(
        branch_B=dict(rule='U の全体 × 0.54 < 0.0022 なら単独の LB は出さない (§3.4 の分岐 B)', U=U['mean'], U_x054=round(0.54 * U['mean'], 5),
                      fires=bool(0.54 * U['mean'] < 0.0022)),
        main_arm=dict(rule='ICE 無しの N1p で動いた分子 (RR が変わる) が 20% 未満なら主の腕は R-aug、それ以外は I', moved=moved_noice_avg, n=nno,
                      share=round(share, 3), main='R-aug' if share < 0.2 else 'I'),
        g_reregister=dict(rule='g = 0.54 × U / 0.086 (§3.1、p139-rule-fc に登録し直すのは段 0)', g=round(0.54 * U['mean'] / 0.086, 4),
                          LB_f_x_g=[round(0.076 * 0.54 * U['mean'] / 0.086, 5), round(0.112 * 0.54 * U['mean'] / 0.086, 5)],
                          D_EV1=round(0.54 * U['mean'], 5)))
    rep['summary'] = summary; rep['rule'] = rule
    rep['secs'] = round(time.time() - T0, 1)
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PR, exist_ok=True)
    pm = pd.DataFrame(dict(molecule_id=ke, layer=lay, n1p=is_n1p, ice=ice, kind=kd, base_on=XB['base']['on'], U_on=XB['base']['on'] + dU,
                           rand_on=XB['base']['on'] + np.mean([D[(f'rand_{d}', 'on')] for d in DRAWS], 0)))
    pm.to_parquet(os.path.join(OUT_PR, 'per_mol.parquet'), index=False)
    json.dump(rep, open(os.path.join(OUT_EV, 'gate_u.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps(dict(summary=summary, rule=rule), ensure_ascii=False, default=float))


if __name__ == '__main__':
    sys.exit(main())
