"""PROP-125 段 1 (a)(b) (.venv、CPU): C の重みの学び直し (S0) と まとめた C の再生。
  --stage s0  : β′ (p122_fit の bp_allow、195 本) と δ (p123_fit の c_rel、175 本) を 8 seed ずつ同じ関数・同じ問いで学び直し、text で保存。
                text から読み直した重みの seed ごとの順位 = 保存の ranks.pkl (β′: 9 lane a_out + j_c1np、δ: 9 lane A′ + j_c1np + j_c1x) を全分子・全 seed で照合。
                学習の入力の sha・mtime を当時と照合。再生に使う点 (2 腕 × 8 seed × 9 lane A′ / J 2 本) も保存
                → experiments/evidence/p125-c0/s0.json、data/processed/p125/c0/{models/*.txt, preds.pkl}
  --stage agg : まとめた C (8 seed の確率の平均 → p120_fit.ranks) を 9 lane (2 腕とも A′)・J-c1np・J-c1x で再生。腕 − v5 (9 lane)・腕 − v5_J− (J)、
                まとめた C − seed の RR 平均、β′ の J を直接、帯の C1 と SE_pair の登録し直しの材料 → experiments/evidence/p125-c0/agg.json、
                data/processed/p125/c0/per_mol.parquet
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p125_c0.py --stage s0|agg
"""
import argparse, hashlib, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
import p122_fit as B  # noqa: E402
import p123_fit as D  # noqa: E402

PR = FT.PR
OUT = os.path.join(PR, 'p125/c0')
MOD = os.path.join(OUT, 'models')
EV = os.path.join(ROOT, 'experiments/evidence/p125-c0')
SEEDS8 = FT.SEEDS8
NTREES = {'bp_allow': 195, 'c_rel': 175}
J2 = ('j_c1np', 'j_c1x')


def log(*a):
    print('[p125 c0]', *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def feats(arm):
    return B.ARMS['bp_allow']['feats'] if arm == 'bp_allow' else D.F_REL


def lanes():
    """再生の表: {lane: 表}。9 lane は A′ 差し替え (jnp_c1 は元から A′)、9 lane の a_out 版 (β′ の S0 用)、J 2 本 (a_out、p123-s1 と同じ)。
    全部 p123_fit.rel を掛ける (β′ の 28 列は rel で変わらない)"""
    L9 = D.lanes9()
    RAW, AOUT = {}, {}
    for l in L9:
        F = pd.read_parquet(os.path.join(D.FEAT120, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        AOUT[l] = F
        RAW[l] = F if l == 'jnp_c1' else D.aprime_swap(F, l)[0]
    RAW['j_c1np'] = pd.read_parquet(D.JC1NP)
    RAW['j_c1x'] = pd.read_parquet(D.JC1X)
    for F in list(RAW.values()) + list(AOUT.values()):
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any()
    return {l: D.rel(F, 'molecule_id') for l, F in RAW.items()}, {l: D.rel(F, 'molecule_id') for l, F in AOUT.items()}, L9


def inputs_check():
    t122 = os.path.getmtime(os.path.join(PR, 'p122/pred/ranks.pkl'))
    t123 = os.path.getmtime(os.path.join(PR, 'p123/pred/ranks.pkl'))
    files = {'p120/feat/h.parquet': t122, 'p122/featc/h_c1.parquet': t122, 'p122/e1h/e1h.pkl': t122, 'p122/gate0_w.parquet': t122,
             'p123/featc/h_c1.parquet': t123, 'p123/e1h/e1h.pkl': t123, 'p122/featc/j_c1np.parquet': t122, 'p123/featc/j_c1x.parquet': t123}
    out = {}
    for f, t in files.items():
        p = os.path.join(PR, f)
        out[f] = dict(sha256=sha256(p)[:16], mtime_before_run=bool(os.path.getmtime(p) < t))
    s122 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p122-s1/s1.json')))['H9']
    s123 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-s1/s1.json')))['H9']
    tab = {l: B.sha_table(os.path.join(D.FEAT120, f'{l}.parquet')) for l in s122['sha']}
    eq = dict(feat120_vs_p122={l: tab[l] == s122['sha'][l] for l in tab}, feat120_vs_p123={l: tab[l] == s123['sha'].get(l) for l in tab},
              h_c1pp_vs_p123=B.sha_table(os.path.join(PR, 'p123/featc/h_c1.parquet')) == s123['sha_h_c1pp'],
              j_c1np_vs_p123=B.sha_table(D.JC1NP) == s123['sha_j_c1np'], j_c1x_vs_p123=B.sha_table(D.JC1X) == s123['sha_j_c1x'],
              aprime_vs_p123={l: B.sha_table(os.path.join(D.APRIME, f'{l}.parquet')) == h for l, h in s123['sha_aprime'].items()})
    ok = all(v['mtime_before_run'] for v in out.values()) and all(eq['feat120_vs_p122'].values()) and all(eq['feat120_vs_p123'].values()) \
        and eq['h_c1pp_vs_p123'] and eq['j_c1np_vs_p123'] and eq['j_c1x_vs_p123'] and all(eq['aprime_vs_p123'].values())
    return dict(files=out, table_sha_equal=eq, num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '0')), pass_=bool(ok))


def stage_s0():
    import lightgbm as lgb
    os.makedirs(MOD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    IN = inputs_check()
    log('入力', json.dumps(dict(pass_=IN['pass_'], num_threads=IN['num_threads']), ensure_ascii=False))
    assert IN['num_threads'] == 16, ('num_threads が当時 (16) と違う', IN['num_threads'])
    FL, FA, L9 = lanes()
    rk122 = pickle.load(open(os.path.join(PR, 'p122/pred/ranks.pkl'), 'rb'))
    rk123 = pickle.load(open(os.path.join(PR, 'p123/pred/ranks.pkl'), 'rb'))
    Xb, baseb, cntb = B.h_table('h_c1p'); Tb = Xb[baseb].reset_index(drop=True)
    Xd, based, cntd = D.h_table(); Td = Xd[based].reset_index(drop=True)
    res = dict(prop='PROP-125', stage='p125-c0 S0', inputs=IN, queries=dict(bp_allow=cntb, c_rel=cntd), arms={}, models={})
    preds = {}
    for arm in ('bp_allow', 'c_rel'):
        fs = feats(arm); n = NTREES[arm]
        cmp_lanes = ({l: FA[l] for l in L9} | {'j_c1np': FL['j_c1np']}) if arm == 'bp_allow' else {l: FL[l] for l in L9 + list(J2)}
        saved = rk122 if arm == 'bp_allow' else rk123
        per = {}
        for sd in SEEDS8:
            bst = B.train(Tb, B.ARMS['bp_allow'], sd, n) if arm == 'bp_allow' else D.train(Td, fs, sd, n)
            assert bst.current_iteration() == n
            fp = os.path.join(MOD, f'{arm}_s{sd}.txt')
            bst.save_model(fp)
            b2 = lgb.Booster(model_file=fp)
            assert b2.current_iteration() == n
            mism, nk, dmax = 0, 0, 0.0
            for l, F in cmp_lanes.items():
                p1 = bst.predict(F[fs]); p2 = b2.predict(F[fs])
                dmax = max(dmax, float(np.abs(p1 - p2).max()))
                t = FT.ranks(F, p2)
                mids = F.molecule_id.unique()
                for m in mids:
                    nk += 1
                    mism += int(int(t.get(m, 0)) != int(saved[(arm, sd)].get((l, m), 0)))
            # 保存側の key で、こちらに無いもの
            extra = sum(1 for k in saved[(arm, sd)] if k[0] in cmp_lanes and k[1] not in set(cmp_lanes[k[0]].molecule_id))
            per[sd] = dict(n_mol=nk, rank_mismatch=mism, saved_keys_not_in_tables=extra, text_vs_mem_max_abs=dmax, sha256=sha256(fp))
            res['models'][f'{arm}_s{sd}.txt'] = per[sd]['sha256']
            for l in L9 + list(J2):
                preds[(arm, sd, l)] = b2.predict(FL[l][fs])
            log(arm, sd, json.dumps({k: v for k, v in per[sd].items() if k != 'sha256'}))
        res['arms'][arm] = dict(n_trees=n, seeds=per, pass_=bool(all(v['rank_mismatch'] == 0 and v['saved_keys_not_in_tables'] == 0 for v in per.values())))
    pickle.dump(dict(preds=preds, lanes=L9 + list(J2)), open(os.path.join(OUT, 'preds.pkl'), 'wb'))
    import lightgbm
    res['lightgbm'] = lightgbm.__version__
    res['S0_pass'] = bool(res['arms']['bp_allow']['pass_'] and res['arms']['c_rel']['pass_'])
    json.dump(res, open(os.path.join(EV, 's0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('S0', res['S0_pass'], 'inputs', IN['pass_'])


W_TT = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3, 'C3': 0.2}


def stage_agg():
    import p119_score as PS
    FL, _, L9 = lanes()
    P = pickle.load(open(os.path.join(OUT, 'preds.pkl'), 'rb'))['preds']
    rk = {}
    for arm in ('bp_allow', 'c_rel'):
        for l in L9 + list(J2):
            F = FL[l]
            assert all(len(P[(arm, sd, l)]) == len(F) for sd in SEEDS8)
            m = np.mean([P[(arm, sd, l)] for sd in SEEDS8], axis=0)
            rk[(arm + '_agg', l)] = FT.ranks(F, m)
            for sd in SEEDS8:
                rk[(arm, sd, l)] = FT.ranks(F, P[(arm, sd, l)])
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    p122 = pd.read_parquet(os.path.join(PR, 'p122/pred/per_mol.parquet'))[['lane', 'molecule_id', 'alpha_d']]
    p122['molecule_id'] = p122.molecule_id.astype(str)
    S1 = S1.merge(p122, on=['lane', 'molecule_id'], how='left', suffixes=('', '_p122'))
    key = list(zip(S1.lane, S1.molecule_id))
    res = dict(prop='PROP-125', stage='p125-c0 agg', contrasts={}, agg_minus_seedavg={}, layers_vs_alpha_d={}, j={}, moved={})
    for arm in ('bp_allow', 'c_rel'):
        r_agg = np.array([int(rk[(arm + '_agg', l)].get(m, 0)) for l, m in key])
        S1[arm + '_agg'] = FT.rr(r_agg); S1['r_post_' + arm + '_agg'] = r_agg
        per = np.array([FT.rr([int(rk[(arm, sd, l)].get(m, 0)) for l, m in key]) for sd in SEEDS8])
        S1[arm + '_seedavg'] = per.mean(0)
        for col in (arm + '_agg', arm + '_seedavg'):
            c = PS.contrast(S1, col, 'base')
            res['contrasts'][col] = {k: (dict(d=v['d'], **({'s': v['s']} if 's' in v else {'se': v.get('se')})) if isinstance(v, dict) and 'd' in v else None)
                                     for k, v in c.items() if isinstance(v, dict) and 'd' in v}
        c = PS.contrast(S1, arm + '_agg', arm + '_seedavg')
        res['agg_minus_seedavg'][arm] = {k: v['d'] for k, v in c.items() if isinstance(v, dict) and 'd' in v}
        d9 = S1[S1.lane != 'jnp_c1'].assign(dd=lambda x: x[arm + '_agg'] - x['alpha_d'])
        g = d9.groupby('layer').dd.agg(['mean', 'std', 'count'])
        res['layers_vs_alpha_d'][arm] = {ly: dict(mean=float(g.loc[ly, 'mean']), sd=float(g.loc[ly, 'std']), n=int(g.loc[ly, 'count']),
                                                  moved=float((d9[d9.layer == ly].dd.abs() > 1e-9).mean())) for ly in g.index}
    # J (腕 − v5_J−)、まとめた C と seed の RR 平均
    V = D.v5j_load()
    assert V is not None, 'v5_J− が無い'
    Jmol = {}
    for l in J2:
        F = FL[l]; mids = sorted(F.molecule_id.unique())
        ref = V[l].reindex(mids).values
        assert not np.isnan(ref).any(), (l, 'v5_J− に居ない分子')
        rec = dict(n=len(mids), v5j_mrr=float(ref.mean()))
        for arm in ('bp_allow', 'c_rel'):
            ra = FT.rr([int(rk[(arm + '_agg', l)].get(m, 0)) for m in mids])
            per = np.array([FT.rr([int(rk[(arm, sd, l)].get(m, 0)) for m in mids]) for sd in SEEDS8])
            rec[arm + '_agg'] = D.jpair(ra[None, :], ref)
            rec[arm + '_seedavg'] = D.jpair(per, ref)
            rec[arm + '_agg']['sd_mol'] = float(np.std(ra - ref, ddof=1))
            Jmol[(l, arm)] = ra
        dd = Jmol[(l, 'c_rel')] - Jmol[(l, 'bp_allow')]
        rec['c_rel_minus_bp_allow_agg'] = dict(d=float(dd.mean()), sd_mol=float(np.std(dd, ddof=1)), moved=float((np.abs(dd) > 1e-9).mean()))
        res['j'][l] = rec
    # 帯の C1 と SE_pair の登録し直しの材料 (C2 は NB の値で最終化する。ここは まとめた C の再生での暫定)
    rule = json.load(open(os.path.join(ROOT, 'experiments/evidence/p125-rule/rules.json')))
    sig, rho, tau0, n_lb = 0.026, 0.35, 0.010, 124
    band = {}
    for arm in ('bp_allow', 'c_rel'):
        jn, jx = res['j']['j_c1np'][arm + '_agg'], res['j']['j_c1x'][arm + '_agg']
        c1m = (jn['d'] + jx['d']) / 2 - (-0.0015)
        c1s = float(np.sqrt((jn['sd_mol'] ** 2 + jx['sd_mol'] ** 2) / 2))
        Lg = res['layers_vs_alpha_d'][arm]
        ms = {'C1': (c1m, c1s), 'C2a': (Lg['C2a']['mean'], Lg['C2a']['sd']), 'C2b': (Lg['C2b']['mean'], Lg['C2b']['sd']), 'C3': (0.0, 0.0)}
        mu = sum(W_TT[k] * ms[k][0] for k in W_TT)
        v = sum(W_TT[k] * (ms[k][1] ** 2 + ms[k][0] ** 2) for k in W_TT) - mu ** 2
        se = float(np.sqrt(v + sig ** 2) / np.sqrt(n_lb))
        se_ctr = float(np.sqrt(sum((0.3 * Lg[k]['sd'] / np.sqrt(Lg[k]['n'])) ** 2 for k in ('C2a', 'C2b'))))
        tau = float(np.sqrt(tau0 ** 2 + (0.25 * mu) ** 2 + (rho * se_ctr) ** 2))
        hw = float(np.sqrt((1.96 * se) ** 2 + tau ** 2))
        band[arm] = dict(C1_np=c1m, D3_tt=float(mu), center=float(rho * mu), SE=se, tau=tau, halfwidth=hw,
                         draft_center=rule['band_draft']['values'][arm]['center'], draft_halfwidth=rule['band_draft']['values'][arm]['halfwidth'])
    # SE_pair: 9 lane の δ − β′ (まとめた C) の層の分布 + C1 を J の分子ごとの差で
    d9 = S1[S1.lane != 'jnp_c1'].assign(dd=lambda x: x.c_rel_agg - x.bp_allow_agg)
    g = d9.groupby('layer').dd.agg(['mean', 'std'])
    jd = [res['j'][l]['c_rel_minus_bp_allow_agg'] for l in J2]
    ms = {'C1': ((jd[0]['d'] + jd[1]['d']) / 2, float(np.sqrt((jd[0]['sd_mol'] ** 2 + jd[1]['sd_mol'] ** 2) / 2))),
          'C2a': (g.loc['C2a', 'mean'], g.loc['C2a', 'std']), 'C2b': (g.loc['C2b', 'mean'], g.loc['C2b', 'std']), 'C3': (0.0, 0.0)}
    mu = sum(W_TT[k] * ms[k][0] for k in W_TT)
    v = sum(W_TT[k] * (ms[k][1] ** 2 + ms[k][0] ** 2) for k in W_TT) - mu ** 2
    se_p = float(np.sqrt(v + sig ** 2) / np.sqrt(n_lb))
    ctr_p = rho * (band['c_rel']['D3_tt'] - band['bp_allow']['D3_tt'])
    band['pair'] = dict(center=float(ctr_p), SE_pair=se_p, tau_pair=0.005, halfwidth=float(np.sqrt((1.96 * se_p) ** 2 + 0.005 ** 2)),
                        draft_halfwidth=rule['band_draft']['values']['pair_d_minus_bp']['halfwidth'])
    res['band_interim'] = band
    res['band_interim_note'] = 'C2 は 9 lane の まとめた C − p122 の alpha_d 列 (p119 a_out 版) の暫定。確定 (submission-p125-rule) は NB の 6 lane の値で'
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'agg.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'base', 'alpha_d'] + [f'{a}_{s}' for a in ('bp_allow', 'c_rel') for s in ('agg', 'seedavg')]
    S1[keep].to_parquet(os.path.join(OUT, 'per_mol.parquet'), index=False)
    log('agg', json.dumps(dict(D3={k: v['D3']['d'] for k, v in res['contrasts'].items()}, agg_minus_seedavg={a: v['D3'] for a, v in res['agg_minus_seedavg'].items()},
                                J={l: {a: round(res['j'][l][a + '_agg']['d'], 4) for a in ('bp_allow', 'c_rel')} for l in J2},
                                band={k: (round(v['center'], 4), round(v['halfwidth'], 4)) for k, v in band.items()}), ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['s0', 'agg'])
    a = ap.parse_args()
    dict(s0=stage_s0, agg=stage_agg)[a.stage]()
