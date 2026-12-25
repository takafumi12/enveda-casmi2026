"""PROP-136 段 3 S3-5 (24 人目、論点 11): 測る版と提出用の特徴のずれの検査 (137 の kskew.py の型の R 版、.venv、CPU)。
提出用の C NP_full@R (16 seed、final_train) を、同じ候補の 2 つの表に当てる:
  m = C が学んだ水準の表 (data/processed/p136/feat_r/<lane>、e1 = R_m の注入、up1 の隠し)
  s = NB と同じ水準の表 (data/processed/p136/skew_s/feat/<lane>、e1 = 提出用の R_s の注入、隠しなし。scripts/p136/skew_s_chain.sh)
lane は問いの spectrum が train に無い 4 つ (mm2a_0〜2 = MM2-A の C1、mb32 = C2)。e1 以外の 29 列は両方の表で同じ (assert)。
読む量 (記述、線は無い): (1) d = G_s − G_m の分子ごとの差 (G = C+守りの RR、守りの相手は両方とも R_m の窓 = 列のずれだけを切り出す。
守りなしも併記)、分子の bootstrap の 95% (2) C の 1 位 (s̄ の最大) が替わった分子の割合 (正解は見ない) (3) e1 の 126 列の族ごとのずれ
(行の割合 |Δ| > 1e-6・標準化した平均の差の中央値と最大、view 由来の fz・views・fragnet を名指しで)。
identity: m の表に 16 本を当て直した予測が NP_full の pred.pkl と全桁一致。θ は s3_5.json (規則で選んだ値)。
→ experiments/evidence/p136-s3/s3_5_skew.json
usage: P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/skew_s.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
assert os.environ.get('P136XR_VAR', 'R') == 'R'
sys.path.insert(0, HERE)
import fit_xr as XR  # noqa: E402  (FX・S2・列・partner の束縛をそのまま)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FX, S2 = XR.FX, XR.S2
LANES = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32']
SKEW = os.path.join(XR.MAIN, 'processed/p136/skew_s/feat')
EVP = os.path.join(ROOT, 'experiments/evidence/p136-s3')
NB, BSEED = 2000, 20261112


def boot(v, rng):
    v = np.asarray(v, float)
    ix = rng.integers(0, len(v), (NB, len(v)))
    b = v[ix].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    import lightgbm as lgb
    feats, _ = FX.FA.feats_mono()
    assert len(feats) == 155
    AD = os.path.join(XR.OUTD, 'arms', 'NP_full')
    j = json.load(open(os.path.join(XR.EVD, 'arms', 'NP_full.json')))
    s35 = json.load(open(os.path.join(EVP, 's3_5.json')))
    th = float(s35['theta_Rm']['theta_value'])          # NB が使う値 (fallback なら A′ の θ)
    pr_m = FX.load_pred('NP_full')
    seeds = pr_m['seeds']; assert len(seeds) == 16
    B = {sd: lgb.Booster(model_file=os.path.join(AD, 'models', f'NP_full_finaltrain_s{sd}.txt')) for sd in seeds}
    for sd in seeds:
        assert FX.R.weight_kind(os.path.join(AD, 'models', f'NP_full_finaltrain_s{sd}.txt'))[0] == 'final_train'
    S2.set_partner(XR.E1W_R)
    e1c = [c for c in feats if c.startswith('e1__')]
    fam_of = {}
    for f, cs in XR.FAMS.items():
        for c in (cs or XR.EL):
            fam_of['e1__' + c] = f
    rng = np.random.default_rng(BSEED)
    out = dict(prop='PROP-136', id='p136-s3-5-skew', stage='段 3 S3-5 測る版 (R_m) と提出用 (R_s) の特徴のずれ', arm='NP_full@R (16 seed)',
               theta=th, partner='R_m の窓 (両方の表とも、列のずれだけ)', lanes={})
    allv = {'on': [], 'off': []}
    for l in LANES:
        Tm = pd.read_parquet(os.path.join(XR.FEAT_R, f'{l}.parquet'))
        Ts = pd.read_parquet(os.path.join(SKEW, f'{l}.parquet'))
        assert len(Tm) == len(Ts) and (Tm.molecule_id.astype(str).values == Ts.molecule_id.astype(str).values).all() \
            and (Tm.key.values == Ts.key.values).all(), (l, '行が違う')
        oth = [c for c in feats if c not in e1c]
        assert all(XR._eq(Tm[c].values, Ts[c].values) for c in oth), (l, 'e1 以外の列が違う')
        ps = dict(seeds=seeds, n_trees=pr_m['n_trees'], pred={l: {}})
        idn = True
        for sd in seeds:
            pm = B[sd].predict(Tm[feats]); idn &= bool(np.array_equal(pm, pr_m['pred'][l][sd][0]))
            ps['pred'][l][sd] = (B[sd].predict(Ts[feats]), B[sd].predict(Ts[feats], raw_score=True))
        assert idn, (l, 'identity: m の表に当て直した予測が pred.pkl と違う')
        ke = sorted(set(FX.fe_lane(l).molecule_id))
        am = FX.agg_arm('NP_full', th, ke, n=16, lane=l, pr=pr_m)
        as_ = FX.agg_arm('NP_full', th, ke, n=16, lane=l, pr=ps)
        rec = dict(n_mol=len(ke), identity_m_pred_eq=idn)
        for g in ('on', 'off'):
            d = np.asarray(as_[g]) - np.asarray(am[g])
            allv[g].append(d)
            rec[g] = dict(G_m=float(np.mean(am[g])), G_s=float(np.mean(as_[g])), d=float(d.mean()), ci95=boot(d, rng),
                          n_up=int((d > 0).sum()), n_down=int((d < 0).sum()))
        rec['fire_m'] = float(np.mean(am['fire'])); rec['fire_s'] = float(np.mean(as_['fire']))
        mid = Tm.molecule_id.astype(str).values
        t1 = {}
        for nm, a in (('m', am), ('s', as_)):
            t1[nm] = pd.DataFrame(dict(m=mid, k=Tm.key.values, s=a['s_bar'])).sort_values(['m', 's'], ascending=[True, False]).groupby('m').k.first()
        rec['top1_changed_frac'] = float((t1['m'] != t1['s'].reindex(t1['m'].index)).mean())
        ok = Tm.e1_ok.values.astype(bool) & Ts.e1_ok.values.astype(bool)
        assert ok.sum() > 0
        cs = {}
        for c in e1c:
            a_, b_ = Tm.loc[ok, c].values.astype(float), Ts.loc[ok, c].values.astype(float)
            fin = np.isfinite(a_) & np.isfinite(b_)
            dd = b_[fin] - a_[fin]
            sd_ = float(np.nanstd(a_[fin])) if fin.any() else 0.0
            cs[c] = dict(fam=fam_of.get(c, 'other'), frac_changed=float((np.abs(dd) > 1e-6 * np.maximum(1, np.abs(a_[fin]))).mean()) if fin.any() else 0.0,
                         smd=float(dd.mean() / sd_) if sd_ > 0 else 0.0, nan_m=float(np.isnan(a_).mean()), nan_s=float(np.isnan(b_).mean()))
        fam = {}
        for f in sorted(set(v['fam'] for v in cs.values())):
            v = [x for x in cs.values() if x['fam'] == f]
            fam[f] = dict(n_cols=len(v), frac_changed_mean=float(np.mean([x['frac_changed'] for x in v])),
                          abs_smd_median=float(np.median([abs(x['smd']) for x in v])), abs_smd_max=float(max(abs(x['smd']) for x in v)),
                          worst=max(((k, x) for k, x in cs.items() if x['fam'] == f), key=lambda kx: abs(kx[1]['smd']))[0])
        rec['families'] = fam
        rec['cols_top10_abs_smd'] = {k: cs[k] for k in sorted(cs, key=lambda k: -abs(cs[k]['smd']))[:10]}
        out['lanes'][l] = rec
        print('[p136 skew]', l, json.dumps({k: v for k, v in rec.items() if k not in ('families', 'cols_top10_abs_smd')}), flush=True)
    for g in ('on', 'off'):
        d = np.concatenate(allv[g][:3])
        out[f'mm2a_{g}'] = dict(n_mol=int(len(d)), d=float(d.mean()), ci95=boot(d, rng))
    out['note'] = ('d > 0 = 提出用の列のほうが C+守りの RR が高い。守りの相手は両方とも R_m (NB の相手 R_s の発火の差は smoke で別に読む)。'
                   'bootstrap は分子の単位 (137 の kskew の塊の単位ではない、記述)')
    json.dump(out, open(os.path.join(EVP, 's3_5_skew.json'), 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    print('[p136 skew] mm2a', out['mm2a_on'], out['mm2a_off'])


if __name__ == '__main__':
    main()
