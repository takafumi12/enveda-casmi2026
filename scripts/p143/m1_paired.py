"""PROP-143 考察レビュー M1 (記述・線なし): MB32 (32 分子、C2a の panel) で、本番の版どうしの C+守りの RR を分子ごとの paired で比べる。
  腕 Rfz = 提出用の C NP_full@R-fz (16 seed、θ 2.1472) を NB の水準の表 s_q (R_s の注入 + 族 22 列は Q の qfull、scripts/p143/skew.py の fz_tables) に当てる
  腕 R   = 前の提出用の C NP_full@R (16 seed、θ = p136-s3/s3_5.json) を NB の水準の表 s (R_s の注入、p136/skew_s/feat) に当てる (scripts/p136/skew_s.py と同じ)
守りの相手は両腕とも R_m の窓 (skew の器と同じ。NB の相手 R_s は両腕に共通なので、差は C と θ と族の列の違いだけ)。
fit_xr は P136XR_VAR で束縛が決まるので、腕ごとに別の process で dump し、combine で突き合わせる。
併記: 学んだ水準どうし (m の表、Rfz は feat_rx/fz、R は feat_r) の paired 差 = 交差の C でない、最終の C どうしの手元の差
usage:
  P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p143/m1_paired.py dump
  P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p143/m1_paired.py dump
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p143/m1_paired.py combine
→ data/processed/p143/m1/<腕>.json (分子ごと) / experiments/evidence/p143-m1/m1.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
OUTP = os.path.join(MAIN, 'processed/p143/m1')
EVP = os.path.join(ROOT, 'experiments/evidence/p143-m1')
LANE = 'mb32'
NB, BSEED = 2000, 20261114


def dump():
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    var = os.environ.get('P136XR_VAR')
    assert var in ('R-fz', 'R'), var
    if var == 'R-fz':
        sys.path.insert(0, HERE)
        import skew as SK
        XR, FX = SK.XR, SK.FX
        ft = json.load(open(os.path.join(ROOT, 'experiments/evidence/p143-s1/final_theta.json')))
        th = float(ft['theta_Rm']['theta_rule_value']); assert abs(th - 2.1472138640841756) < 1e-12, th
        Tm = pd.read_parquet(os.path.join(XR.FEAT_V, f'{LANE}.parquet'))
        Ts0 = pd.read_parquet(os.path.join(SK.SKEW, 'feat', f'{LANE}.parquet'))
        TT, _ = SK.fz_tables(LANE, Ts0)
        Ts = TT['qfull']
        arm = 'Rfz'
    else:
        sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
        import fit_xr as XR
        FX = XR.FX
        s35 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_5.json')))
        th = float(s35['theta_Rm']['theta_value'])
        Tm = pd.read_parquet(os.path.join(XR.FEAT_R, f'{LANE}.parquet'))
        Ts = pd.read_parquet(os.path.join(MAIN, 'processed/p136/skew_s/feat', f'{LANE}.parquet'))
        arm = 'R'
    feats, _ = FX.FA.feats_mono(); assert len(feats) == 155
    assert len(Tm) == len(Ts) and (Tm.molecule_id.astype(str).values == Ts.molecule_id.astype(str).values).all() \
        and (Tm.key.values == Ts.key.values).all(), '行が違う'
    pr_m = FX.load_pred('NP_full'); seeds = pr_m['seeds']; assert len(seeds) == 16
    AD = os.path.join(XR.OUTD, 'arms', 'NP_full')
    XR.S2.set_partner(XR.E1W_R)
    ps = dict(seeds=seeds, n_trees=pr_m['n_trees'], pred={LANE: {}})
    idn = True
    for sd in seeds:
        p_ = os.path.join(AD, 'models', f'NP_full_finaltrain_s{sd}.txt')
        assert FX.R.weight_kind(p_)[0] == 'final_train'
        b = lgb.Booster(model_file=p_)
        idn &= bool(np.array_equal(b.predict(Tm[feats]), pr_m['pred'][LANE][sd][0]))
        ps['pred'][LANE][sd] = (b.predict(Ts[feats]), b.predict(Ts[feats], raw_score=True))
    assert idn, 'identity: m の表に当て直した予測が pred.pkl と違う'
    ke = sorted(set(FX.fe_lane(LANE).molecule_id))
    am = FX.agg_arm('NP_full', th, ke, n=16, lane=LANE, pr=pr_m)
    as_ = FX.agg_arm('NP_full', th, ke, n=16, lane=LANE, pr=ps)
    mid = Tm.molecule_id.astype(str).values
    t1 = pd.DataFrame(dict(m=mid, k=Tm.key.values, s=as_['s_bar'])).sort_values(['m', 's'], ascending=[True, False]).groupby('m').k.first()
    rows = {str(k): dict(s_on=float(as_['on'][i]), s_off=float(as_['off'][i]), s_fire=bool(as_['fire'][i]),
                         m_on=float(am['on'][i]), m_off=float(am['off'][i]), m_fire=bool(am['fire'][i]), s_top1=str(t1[str(k)]))
            for i, k in enumerate(ke)}
    os.makedirs(OUTP, exist_ok=True)
    json.dump(dict(arm=arm, theta=th, n_trees=pr_m['n_trees'], identity_m_pred_eq=idn, n_mol=len(ke), mols=rows),
              open(os.path.join(OUTP, f'{arm}.json'), 'w'), indent=1)
    print('[p143 m1]', arm, 'θ', th, 'n', len(ke), 'G_s on', float(np.mean(as_['on'])), 'G_m on', float(np.mean(am['on'])), flush=True)


def combine():
    import numpy as np
    A = json.load(open(os.path.join(OUTP, 'Rfz.json'))); B = json.load(open(os.path.join(OUTP, 'R.json')))
    ks = sorted(A['mols']); assert ks == sorted(B['mols']) and len(ks) == 32, '分子の集合が違う'
    rng = np.random.default_rng(BSEED)

    def boot(v):
        ix = rng.integers(0, len(v), (NB, len(v)))
        b = v[ix].mean(1)
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    out = dict(prop='PROP-143', id='p143-m1', stage='考察レビュー M1: MB32 の本番の版どうしの paired (記述・線なし)',
               arms=dict(Rfz=dict(C='NP_full@R-fz (16 seed)', table='s_q (R_s の注入 + 族は qfull) = NB の水準', theta=A['theta'], n_trees=A['n_trees']),
                         R=dict(C='NP_full@R (16 seed)', table='s (R_s の注入) = NB の水準', theta=B['theta'], n_trees=B['n_trees'])),
               partner='R_m の窓 (両腕とも、skew の器と同じ)', n_mol=len(ks), read={})
    for lv in ('s', 'm'):
        for g in ('on', 'off'):
            a = np.array([A['mols'][k][f'{lv}_{g}'] for k in ks]); b = np.array([B['mols'][k][f'{lv}_{g}'] for k in ks])
            d = a - b
            r = dict(G_Rfz=float(a.mean()), G_R=float(b.mean()), d=float(d.mean()), ci95=boot(d), n_up=int((d > 0).sum()), n_down=int((d < 0).sum()))
            if lv == 's' and g == 'on':
                o = np.argsort(d)
                r['d_without_worst1'] = float(np.delete(d, o[:1]).sum() / len(d))
                r['d_without_best1'] = float(np.delete(d, o[-1:]).sum() / len(d))
                r['d_without_best2'] = float(np.delete(d, o[-2:]).sum() / len(d))
                r['moved'] = [dict(mol=ks[i], Rfz_on=round(float(a[i]), 4), R_on=round(float(b[i]), 4), d=round(float(d[i]), 4),
                                   fire_Rfz=A['mols'][ks[i]]['s_fire'], fire_R=B['mols'][ks[i]]['s_fire'],
                                   off_Rfz=round(A['mols'][ks[i]]['s_off'], 4), off_R=round(B['mols'][ks[i]]['s_off'], 4)) for i in o if abs(d[i]) > 1e-9]
            out['read'][f'{"nb" if lv == "s" else "learned"}_{g}'] = r
    # 版の移りの差の差 = (Rfz_s − R_s) − (Rfz_m − R_m) = 両腕の skew の差を分子ごとの paired で
    for g in ('on', 'off'):
        dd = np.array([(A['mols'][k][f's_{g}'] - B['mols'][k][f's_{g}']) - (A['mols'][k][f'm_{g}'] - B['mols'][k][f'm_{g}']) for k in ks])
        out['read'][f'nb_minus_learned_{g}'] = dict(d=float(dd.mean()), ci95=boot(dd), n_up=int((dd > 0).sum()), n_down=int((dd < 0).sum()))
    out['fire'] = dict(Rfz=float(np.mean([A['mols'][k]['s_fire'] for k in ks])), R=float(np.mean([B['mols'][k]['s_fire'] for k in ks])))
    out['top1_same_frac'] = float(np.mean([A['mols'][k]['s_top1'] == B['mols'][k]['s_top1'] for k in ks]))
    out['note'] = ('d > 0 = R-fz の C のほうが C+守りの RR が高い。nb_* = NB の水準の表どうし (主の読み)、learned_* = 学んだ水準の表どうし (併記)。'
                   '交差の C の守りの差 +0.0549 (s1_score.py、MB32) は 10 割り × 8 seed の C で、ここは提出用の 16 seed の C (final_train)。bootstrap は分子の単位、記述')
    os.makedirs(EVP, exist_ok=True)
    json.dump(out, open(os.path.join(EVP, 'm1.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'moved'} if k == 'read' else v for k, v in out.items()
                      if k in ('read', 'fire', 'top1_same_frac')}, ensure_ascii=False, default=str), flush=True)
    for x in out['read']['nb_on']['moved']:
        print(x, flush=True)


if __name__ == '__main__':
    {'dump': dump, 'combine': combine}[sys.argv[1]]()
