"""PROP-147 段 4: G3′ の d を提出の C (final_train の先頭 8 seed、final の θ) で読む (rule.json の addenda p147-rule-g3p の計算、
p147-rule-lb4 の guard_off_issue.nb_condition)。scripts/p147/s2_side.py --stage g3p の主の形 (順位) をそのまま、交差の B2 の 10 本の代わりに
提出の 3 腕 (B2_full・B3mn_full・B3mc_full) の 1 本ずつで。
  d = G_s − G_m: MM2-A (mm2a_0〜2) の窓の行の stk を R_s の点 (data/processed/p145/win/<lane>_rs_w) と R_m の点 (p136/e1_up1_m の窓) で作り、
  同じ C (8 本の平均) に当てた分子ごとの RR の差 (守りの相手は両方 R_m の窓、θ は腕の final の θ)。分子の bootstrap 2000 回 (seed 147)。mb32 は記述
  線 (値の前に固定、p147-rule-g3p・lb4): 守りつき・守りなしとも d の点 ≤ −0.010 → その欄を出さない (配線の止める線)。
  |d| ≥ 0.005 か窓の行の |SMD| ≥ 0.2 → needs_fix → (ii) そのまま出して注記 (11-16 ユーザー決定)
  identity: R_m の窓で当て直した raw が pred.pkl の該当 lane と一致 (< 1e-9)
出力: experiments/evidence/p147-s4/g3p_final.json
usage: PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/s4_g3p.py
"""
import json, os, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_b as FB  # noqa: E402
import s2_side as SS  # noqa: E402

XR, FX, S2, FA = FB.XR, FB.FX, FB.S2, FB.FA
EV = FB.EV4D
LANES = SS.G3L + ['mb32']
T0 = time.time()


def log(*a):
    print(f'[p147 s4_g3p {time.time() - T0:.0f}s]', *a, flush=True)


def main():
    import lightgbm as lgb
    pj = os.path.join(EV, 'g3p_final.json'); assert not os.path.exists(pj), pj
    TJ = json.load(open(os.path.join(EV, 'final_theta.json')))
    S2.set_partner(XR.E1W_R)
    rng = np.random.default_rng(147)
    rep = dict(prop='PROP-147', id='p147-s4-g3p', rule='rule.json の addenda p147-rule-g3p・p147-rule-lb4 (guard_off_issue.nb_condition)',
               c='提出の C (fit_b final の先頭 8 seed)', lines=dict(block='d の点 <= −0.010 → その欄を出さない', needs_fix='|d| >= 0.005 か 窓の行の |SMD| >= 0.2 → (ii) そのまま出して注記'),
               arms={}, lanes={})
    W = None
    for st in FB.FINAL_SETS:
        nm = f'{st}_full'
        FB.bind(st, out=FB.OUTF, ev=FB.EV4D)
        feats, _ = FA.feats_mono(); assert feats[-1] == 'stk' and len(feats) == 156
        if W is None:
            base = FB._lf0(feats[:-1])
            W = {}
            for l in LANES:
                Wm = pd.read_parquet(os.path.join(XR.E1W_R, f'{l}_w.parquet')); Ws = pd.read_parquet(os.path.join(SS.P145W, f'{l}_rs_w.parquet'))
                K = pd.read_parquet(os.path.join(FX.F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key'])
                for Wd in (Wm, Ws):
                    Wd['molecule_id'] = Wd.molecule_id.astype(str)
                    assert len(Wd) == len(K) == len(base[l]) and (Wd.molecule_id.values == K.molecule_id.astype(str).values).all() and (Wd.key.values == K.key.values).all(), (l, '行の順')
                W[l] = dict(m=Wm, s=Ws, stk_m=FB.stk_q(Wm), stk_s=FB.stk_q(Ws))
                both = Wm.e1_raw.notna().values & Ws.e1_raw.notna().values
                a, b = Wm.e1_raw.values[both], Ws.e1_raw.values[both]
                rep['lanes'][l] = dict(present_m=round(float(Wm.e1_raw.notna().mean()), 4), present_s=round(float(Ws.e1_raw.notna().mean()), 4),
                                       smd=round(float((b.mean() - a.mean()) / a.std()), 4))
            pa = np.concatenate([W[l]['m'].e1_raw.values[W[l]['m'].e1_raw.notna().values & W[l]['s'].e1_raw.notna().values] for l in SS.G3L])
            pb = np.concatenate([W[l]['s'].e1_raw.values[W[l]['m'].e1_raw.notna().values & W[l]['s'].e1_raw.notna().values] for l in SS.G3L])
            rep['mm2a_window_smd'] = round(float((pb.mean() - pa.mean()) / pa.std()), 4)
        pr0 = FX.load_pred(nm)
        sds = pr0['seeds'][:8]
        TH = float(TJ['arms'][nm]['theta'])
        BST = {sd: lgb.Booster(model_file=os.path.join(FB.OUTF, 'arms', nm, 'models', f'{nm}_finaltrain_s{sd}.txt')) for sd in sds}
        dd = {l: {} for l in LANES}
        ident = 0.0
        for l in LANES:
            ke = sorted(set(FX.fe_lane(l).molecule_id))
            Fm = base[l].assign(stk=W[l]['stk_m'])[feats]; Fs = base[l].assign(stk=W[l]['stk_s'])[feats]
            pm = {sd: (b_.predict(Fm), b_.predict(Fm, raw_score=True)) for sd, b_ in BST.items()}
            ps = {sd: (b_.predict(Fs), b_.predict(Fs, raw_score=True)) for sd, b_ in BST.items()}
            if l in pr0['pred']:
                ident = max(ident, max(float(np.abs(pm[sd][1] - pr0['pred'][l][sd][1]).max()) for sd in pm))
            am = FX.agg_arm(nm, TH, ke, n=8, lane=l, pr=dict(seeds=sds, n_trees=pr0['n_trees'], pred={l: pm}))
            as_ = FX.agg_arm(nm, TH, ke, n=8, lane=l, pr=dict(seeds=sds, n_trees=pr0['n_trees'], pred={l: ps}))
            for g in ('on', 'off'):
                dd[l][g] = np.asarray(as_[g]) - np.asarray(am[g])
        assert ident < 1e-9, ('保存の pred と当て直しが合わない (窓の列・行の順)', nm, ident)
        a = dict(theta=TH, ident_saved_pred_maxabs=ident, ident_lanes=sorted(set(LANES) & set(pr0['pred'])),
                 lanes={l: {g: SS.boot2(v, rng) for g, v in dd[l].items()} for l in LANES},
                 mm2a_pooled={g: SS.boot2(np.concatenate([dd[l][g] for l in SS.G3L]), rng) for g in ('on', 'off')})
        for g in ('on', 'off'):
            pt = a['mm2a_pooled'][g]['pt']
            a[f'verdict_{g}'] = 'block' if pt <= -0.010 else ('needs_fix' if abs(pt) >= 0.005 or abs(rep['mm2a_window_smd']) >= 0.2 else 'ok')
        rep['arms'][nm] = a
        log('G3′', nm, {g: (a['mm2a_pooled'][g]['pt'], a['mm2a_pooled'][g]['ci95'], a[f'verdict_{g}']) for g in ('on', 'off')}, 'ident', ident)
    # 欄ごとの読み (出す形の守りで): B2+守り = B2_full on、B2 守りなし = B2_full off、B3mn+守り = B3mn_full on、B3mc 守りなし = B3mc_full off
    ent = {'p147b2': ('B2_full', 'on'), 'p147b2o': ('B2_full', 'off'), 'p147b3n': ('B3mn_full', 'on'), 'p147b3c': ('B3mc_full', 'off')}
    rep['entries'] = {k: dict(arm=nm, guard=g, d=rep['arms'][nm]['mm2a_pooled'][g], verdict=rep['arms'][nm][f'verdict_{g}'],
                              ship=rep['arms'][nm][f'verdict_{g}'] != 'block') for k, (nm, g) in ent.items()}
    rep['secs'] = round(time.time() - T0, 1)
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('欄', {k: (v['d']['pt'], v['verdict']) for k, v in rep['entries'].items()}, 'smd', rep['mm2a_window_smd'])


if __name__ == '__main__':
    main()
