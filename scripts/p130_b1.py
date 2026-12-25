"""PROP-130 考察レビュー 1 巡の反映 (p130-b1、記述、.venv・CPU)。読みは b1_rule.json (走らせる前に固定)。
  (1) 重みつきの行の量: 腕 δ・δ_Ja・δ_Jc2・δ_J・δ_Jm の学習の行を 層 (C1/C2) × 正例・負例 × 正解でなく行の e1__lib_nspec の幅で、P.weights の割合
  (2) 介入 (B1): δ と δ_J を 8 seed で学び直す。cap = e1__lib_nspec を log1p(10) に clip (学習・採点とも) / drop = 列を外す
  (3) 手を付けていない mm2a_1・mm2a_2 で幅ごとの δ_J − δ (ranks.pkl、予言は b1_rule.json)、m4 (δ で 1 位の分子に絞る)
  (4) m5: margin の相手を各腕の最上位にした dmargin (seed 7、jnp_c1・J-c1np)
  (5) R_J (論点 16): thin (H) と thin_J (H ∪ J) の e1 の ranker の DB の中の MRR、MM2-A・jnp_c1
  (6) R2: θ の格子ごとの LB の対 (まとめた C) の jnp_c1・MM2-A・C2b、C1 = MM2-A の f*。R5: C2b の has_mh 層を e180_400 / rest で
出力: experiments/evidence/p130-b1/b1.json。分子ごとは data/processed/p130/b1/ (git 外)
usage: (cwd = worktree) CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p130_b1.py
"""
import json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p130_fit as J0  # noqa: E402
import p130_k0 as K0  # noqa: E402
import p119_score as PS  # noqa: E402
import p127_r1 as R1  # noqa: E402

F8 = J0.F8; P = F8.P; FT = F8.FT; PR = P.PR
EV = os.path.join(ROOT, 'experiments/evidence/p130-b1')
OUT = os.path.join(PR, 'p130/b1')
CAP = float(np.log1p(10))
BANDS = [-1, 0.01, 1.5, 2.4 + 1e-9, 3.5, 99]
T0 = time.time()


def log(*a):
    print(f'[p130 b1 {time.time()-T0:.0f}s]', *a, flush=True)


rr = J0.FT_rr


def band3(v):
    v = np.nan_to_num(np.asarray(v, float))
    return np.where(v <= 2.4 + 1e-9, 'le2.4', np.where(v <= 3.5, '2.4-3.5', 'gt3.5'))


def bootci(d, cl, seed=20261106):
    b = R1.Boot(np.asarray(cl).astype(str), seed).mean(np.asarray(d, float))
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    os.makedirs(OUT, exist_ok=True)
    assert os.path.exists(os.path.join(EV, 'b1_rule.json')), '読みの事前の固定が無い'
    assert not os.path.exists(os.path.join(EV, 'b1.json')), 'b1.json は書き済み'
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-rule/rules.json')))
    R8 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-s1/s1.json')))
    K = pickle.load(open(os.path.join(PR, 'p130/pred/ranks.pkl'), 'rb'))
    rk, ENS, seeds = K['rk'], K['ENS'], K['seeds']
    B = J0.build()
    F_D, mv_d, X, Xm, sel, isH = (B[k] for k in ('F_D', 'mv_d', 'X', 'Xm', 'sel', 'isH'))
    assert 'e1__lib_nspec' in F_D
    res = dict(prop='PROP-130', stage='p130-b1', cap=CAP)

    # ---- (1) 重みつきの行の量
    wt = {}
    for a, src, rows in (('delta', X, isH), ('delta_Ja', X, sel['delta_Ja']), ('delta_Jc2', X, sel['delta_Jc2']),
                         ('delta_J', X, sel['delta_J']), ('delta_Jm', Xm, sel['delta_Jm'])):
        T = src[rows].reset_index(drop=True)
        w = P.weights(T); w = w / w.sum()
        g = pd.DataFrame(dict(L=np.where(T.layer == 'C1', 'C1', 'C2'), y=np.where(T.y, 'pos', 'neg'), b=band3(T.e1__lib_nspec), w=w))
        t = g.groupby(['L', 'y', 'b']).w.agg(['size', 'sum'])
        wt[a] = {f'{L}|{y}|{b}': dict(rows=int(r['size']), wshare=float(r['sum'])) for (L, y, b), r in t.iterrows()}
    res['weighted_rows'] = wt
    log('重みつきの行', {a: {k: round(v['wshare'], 5) for k, v in d.items() if 'gt3.5' in k} for a, d in wt.items()})

    # ---- 採点の表
    sets = F8.LANES9 + ['j_c1np']
    FL = {}
    for l in sets:
        F = pd.read_parquet(os.path.join(PR, J0.SET_SRC[l] + '.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), l
        FL[l] = F
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    key9 = list(zip(S1.lane, S1.molecule_id))

    # ---- (2) 介入
    def variant(T, nm):
        T = T.copy()
        if nm == 'cap':
            T['e1__lib_nspec'] = T.e1__lib_nspec.clip(upper=CAP)
        return T
    feats_v = {'base': F_D, 'cap': F_D, 'drop': [c for c in F_D if c != 'e1__lib_nspec']}
    RKV = {}
    raw7 = {}
    for nm in ('base', 'cap', 'drop'):
        feats = feats_v[nm]; mv = F8.mono_vec(feats)
        FLv = {l: variant(F, nm) for l, F in FL.items()}
        sds = [7] if nm == 'base' else seeds
        for a, rows in (('delta', isH), ('delta_J', sel['delta_J'])):
            T = variant(X[rows].reset_index(drop=True), nm)
            n = R['arms'][a]['n_trees']
            for sd in sds:
                bst = F8.train(T, feats, mv, sd, n)
                d = {}
                for l, F in FLv.items():
                    pr = bst.predict(F[feats]); t = FT.ranks(F, pr)
                    d.update({(l, m): int(v) for m, v in t.items()})
                    if nm == 'base' and l in ('jnp_c1', 'j_c1np'):
                        raw7[(a, l)] = bst.predict(F[feats], raw_score=True)
                if nm == 'base':                                   # identity: 学び直しが保存の順位と一致
                    mm = sum(rk[(a, sd)].get(k, 0) != v for k, v in d.items())
                    assert mm == 0, (a, sd, '学び直しが ranks.pkl と違う', mm)
                else:
                    RKV[(nm, a, sd)] = d
            log(nm, a, 'done')
    res['identity'] = dict(base_seed7_equal=True)
    for nm in ('base', 'cap', 'drop'):
        for a in ('delta', 'delta_J'):
            get = (lambda sd, k: rk[(a, sd)].get(k, 0)) if nm == 'base' else (lambda sd, k, nm=nm, a=a: RKV[(nm, a, sd)].get(k, 0))
            per = np.array([rr([get(sd, k) for k in key9]) for sd in seeds])
            S1[f'{nm}_{a}'] = per.mean(0)
            for i, sd in enumerate(seeds):
                S1[f'{nm}_{a}_s{sd}'] = per[i]
    iv = {}
    for nm in ('base', 'cap', 'drop'):
        c = PS.contrast(S1, f'{nm}_delta_J', f'{nm}_delta'); c.pop('grid27', None)
        iv[nm] = {k: c[k] for k in ('D3', 'C1', 'C2a', 'C2b', 'jnp_c1')}
        # J-c1np
        mids = K['mids']['j_c1np']
        if nm == 'base':
            g = lambda a, sd, m: rk[(a, sd)].get(('j_c1np', m), 0)
        else:
            g = lambda a, sd, m, nm=nm: RKV[(nm, a, sd)].get(('j_c1np', m), 0)
        dj = np.mean([rr([g('delta_J', sd, m) for m in mids]) - rr([g('delta', sd, m) for m in mids]) for sd in seeds], 0)
        iv[nm]['j_c1np'] = float(dj.mean())
        # 幅ごと (mm2a_0〜2・jnp_c1)、正解の e1__lib_nspec は base の値
        bt = {}
        for l in ('mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1'):
            F = FL[l]; t = F[F.y].groupby('molecule_id').e1__lib_nspec.max()
            m_ = S1.lane == l
            dd = (S1.loc[m_, f'{nm}_delta_J'] - S1.loc[m_, f'{nm}_delta']).values
            bb = band3(S1.loc[m_, 'molecule_id'].map(t).values)
            inset = S1.loc[m_, 'molecule_id'].isin(t.index).values
            bt[l] = {b: dict(n=int(((bb == b) & inset).sum()), d=float(dd[(bb == b) & inset].mean()) if ((bb == b) & inset).any() else None)
                     for b in ('le2.4', '2.4-3.5', 'gt3.5')}
        iv[nm]['bands'] = bt
    for nm in ('cap', 'drop'):
        iv[nm]['recovery'] = {k: float(1 - iv[nm][k]['d'] / iv['base'][k]['d']) for k in ('C1', 'jnp_c1')}
        iv[nm]['C2b_kept'] = float(iv[nm]['C2b']['d'] / iv['base']['C2b']['d'])
    rec = iv['cap']['recovery']
    pickle.dump(dict(RKV=RKV, iv=iv), open(os.path.join(OUT, 'rkv.pkl'), 'wb'))
    iv['reading'] = 'supported' if (rec['jnp_c1'] >= 2 / 3 and rec['C1'] >= 0.5) else 'rejected' if rec['jnp_c1'] < 1 / 3 else 'partial'
    res['intervention'] = iv
    log('介入', {nm: {k: (iv[nm][k]['d'] if isinstance(iv[nm][k], dict) and 'd' in iv[nm][k] else iv[nm][k]) for k in ('D3', 'C1', 'C2b', 'jnp_c1', 'j_c1np')} for nm in ('base', 'cap', 'drop')}, iv['reading'])

    # ---- (3) mm2a_1・2 の幅 (予言の確かめ) と m4
    def bandtab(lanes, mask_fn=None):
        rows = []
        for l in lanes:
            F = FL[l]; t = F[F.y].groupby('molecule_id').e1__lib_nspec.max()
            m_ = (S1.lane == l).values
            s = S1[m_]
            dd = (s['base_delta_J'] - s['base_delta']).values
            keep = s.molecule_id.isin(t.index).values.copy()
            if mask_fn is not None:
                keep &= mask_fn(l, s)
            rows.append(pd.DataFrame(dict(b=band3(s.molecule_id.map(t).values)[keep], d=dd[keep], cl=s.cl.values[keep])))
        D = pd.concat(rows)
        return {b: dict(n=int((D.b == b).sum()), d=float(D.d[D.b == b].mean()), ci=bootci(D.d[D.b == b].values, D.cl[D.b == b].values))
                for b in ('le2.4', '2.4-3.5', 'gt3.5') if (D.b == b).sum() > 0}
    oos = bandtab(['mm2a_1', 'mm2a_2'])
    res['oos_band'] = dict(tab=oos, pass_=bool(-0.30 <= oos['gt3.5']['d'] <= -0.10 and -0.03 <= oos['le2.4']['d'] <= 0.03),
                           note='予言 gt3.5 −0.20 (−0.30〜−0.10)・le2.4 0 (±0.03)。幅の le2.4 は b1_rule の le2.5 を 2.4 で切ったもの')
    top1 = lambda l, s: np.array([ENS['delta'].get((l, m), 0) == 1 for m in s.molecule_id])
    res['m4_delta_top1'] = {'mm2a': bandtab(['mm2a_0', 'mm2a_1', 'mm2a_2'], top1), 'jnp_c1': bandtab(['jnp_c1'], top1),
                            'mm2a_all': bandtab(['mm2a_0', 'mm2a_1', 'mm2a_2'])}
    log('oos', res['oos_band'], 'm4', res['m4_delta_top1'])

    # ---- (4) m5: 相手 = 各腕の最上位
    m5 = {}
    for l in ('jnp_c1', 'j_c1np'):
        F = FL[l]; out = {}
        for a in ('delta', 'delta_J'):
            D = pd.DataFrame(dict(m=F.molecule_id.values, s=raw7[(a, l)], A=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values, y=F.y.values))
            D = D.sort_values(['m', 's', 'A'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'])
            out[a] = D[D.y].groupby('m').s.first() - D[~D.y].groupby('m').s.first()
        mids = sorted(set(out['delta'].dropna().index) & set(out['delta_J'].dropna().index))
        dm = out['delta_J'].reindex(mids) - out['delta'].reindex(mids)
        P0 = pd.read_parquet(os.path.join(PR, f'p130/s1b/path_{l}.parquet')).set_index('molecule_id')
        both = P0.g4.reindex(mids).eq('both').values
        m5[l] = dict(n=len(mids), dmargin_own_top=float(dm.mean()), both_n=int(both.sum()), both_dmargin_own_top=float(dm.values[both].mean()),
                     both_dmargin_dJ_top_s1b=float(P0.dmargin.reindex(mids).values[both].mean()))
    res['m5'] = m5
    log('m5', m5)

    # ---- (5) R_J
    E1 = R['thin']['feats']; assert E1 == R8['thin']['feats'] and len(E1) == 121
    TH = X[isH].reset_index(drop=True); TJ = X[sel['delta_J']].reset_index(drop=True)
    th = [F8.train(TH, E1, [0] * 121, sd, R8['thin']['n_trees']) for sd in R8['thin']['seeds']]
    tj = [F8.train(TJ, E1, [0] * 121, sd, R['thin']['n_trees']) for sd in R['thin']['seeds']]
    k0 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-k0/k0.json')))['k0b']['panels']
    RJ = {}
    for nm, ls in (('MM2-A (C1)', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('jnp_c1 (C1 np)', ['jnp_c1'])):
        D = pd.concat([FL[l].assign(gm=l + ':' + FL[l].molecule_id) for l in ls], ignore_index=True)
        D = D[D.e1_raw.notna()].reset_index(drop=True)
        D['th'] = np.mean([b.predict(D[E1], raw_score=True) for b in th], 0)
        D['tj'] = np.mean([b.predict(D[E1], raw_score=True) for b in tj], 0)
        re_, _ = K0.mrr_within(D, 'e1_raw', 'gm'); rt, _ = K0.mrr_within(D, 'th', 'gm'); rj, _ = K0.mrr_within(D, 'tj', 'gm')
        assert (re_.index == rt.index).all() and (rj.index == rt.index).all()
        assert abs(rt.mean() - k0[nm]['mrr_thin']) < 1e-9 and abs(re_.mean() - k0[nm]['mrr_e1_raw']) < 1e-9, ('R_J の土台が K0b と違う', nm, rt.mean())
        num, den = (rj - rt).values, (re_ - rt).values
        cl = np.array([g.split(':')[1] for g in rt.index])
        bn = R1.Boot(cl, 20261106).mean(num); bd = R1.Boot(cl, 20261106).mean(den)
        r = dict(n=len(rt), mrr_e1_raw=float(re_.mean()), mrr_thin=float(rt.mean()), mrr_thin_J=float(rj.mean()),
                 num=float(num.mean()), num_ci=R1.ci(bn), den=float(den.mean()), den_ci=R1.ci(bd))
        r['R_J'] = float(num.mean() / den.mean()) if R1.ci(bd)[0] > 0 else None
        r['R_J_ci'] = R1.ci(bn / bd) if r['R_J'] is not None else None
        RJ[nm] = r
    res['R_J'] = RJ
    log('R_J', RJ)

    # ---- (6) R2・R5 (まとめた C、LB の対)
    TL = R['theta']['labels']; isel = TL.index(s1['guard']['theta_sel'])
    PM = pd.read_parquet(os.path.join(PR, 'p130/s1b/per_mol9.parquet')); PM['molecule_id'] = PM.molecule_id.astype(str)
    assert (PM.lane.values == S1.lane.values).all() and (PM.molecule_id.values == S1.molecule_id.values).all()
    for i in range(len(R['theta']['grid'])):
        PM[f'g{i}'] = rr([ENS['delta_J_guard_all'][(i, l, m)] for l, m in zip(PM.lane, PM.molecule_id)])
    assert np.allclose(PM[f'g{isel}'], PM.dJEg)
    r2 = {}
    for i, th_ in enumerate(R['theta']['grid']):
        o = {}
        for c, mk in (('MM2-A_C1', (PM.panel == 'mm2a') & (PM.layer == 'C1')), ('jnp_c1', PM.panel == 'jnp_c1'),
                      ('C2b', PS.cell_mask(PM, 'C2b'))):
            d = (PM.loc[mk, f'g{i}'] - PM.loc[mk, 'dEg']).values
            o[c] = dict(d=float(d.mean()), ci=bootci(d, PM.loc[mk, 'cl'].values))
        r2[f'{TL[i]}={th_}'] = o
    mkC1 = (PM.panel == 'mm2a') & (PM.layer == 'C1'); mkb = PS.cell_mask(PM, 'C2b')
    fs = {}
    for a in ('dEg', 'dJEg', 'd', 'dJ'):
        p1 = (PM.loc[mkC1, a] - PM.loc[mkC1, 'base']).values; p2 = (PM.loc[mkb, a] - PM.loc[mkb, 'base']).values
        b1 = R1.Boot(PM.loc[mkC1, 'cl'].values.astype(str), 20261104).mean(p1); b2 = R1.Boot(PM.loc[mkb, 'cl'].values.astype(str), 20261105).mean(p2)
        fs[a] = dict(pt=float(R1.fstar(p1.mean(), p2.mean())), ci=R1.ci(R1.fstar(b1, b2)))
    res['R2'] = dict(theta_grid=r2, fstar_c1_mm2a=fs, sel=TL[isel])
    r5 = {}
    for ln, lm in (('e180_400', PM.panel == 'e180_400'), ('rest', PM.panel == 'rest1172')):
        for ly, lc in ((0, 'mh'), (1, 'neg'), (2, 'other')):
            mk = mkb & lm & (PM.lay == ly)
            d = (PM.loc[mk, 'dJEg'] - PM.loc[mk, 'dEg']).values
            r5[f'{ln}|{lc}'] = dict(n=int(mk.sum()), d=float(d.mean()) if mk.any() else None, ci=bootci(d, PM.loc[mk, 'cl'].values) if mk.sum() > 5 else None)
    res['R5'] = dict(tab=r5, note='LB の対 (まとめた δ_J+守り − δ+守り)、分子の塊の bootstrap、τ なし')
    log('R2', r2, fs, 'R5', r5)
    json.dump(res, open(os.path.join(EV, 'b1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    S1[[c for c in S1.columns if c.startswith(('base_', 'cap_', 'drop_')) or c in ('lane', 'molecule_id')]].to_parquet(os.path.join(OUT, 'b1_per_mol.parquet'))
    log('b1.json を書いた')


if __name__ == '__main__':
    main()
