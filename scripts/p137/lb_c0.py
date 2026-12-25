"""PROP-137 段 2 の 2-4 の前半 (.venv、CPU): LB の腕 NP_full+守り の重み・θ・特徴の版が手元の判定 (p137-s2) の腕と同じことを EV1 で確かめ、
NB に載せる text の重みと features.json を用意する。133 の lb_c0.main の形を写した自前の物 (exec の置換は使わない)。相手 A′+守り も同じ確かめを並べる。

  (a) 書き出しの入口: 写す前と写した後の重みに 1 本ずつ roles.assert_exportable (NP_full = final_train、A′ = legacy_ok)。
      負の確かめ: 交差の C (NPX_r1_h0_crossonly_s7.txt) を渡して SealedError
  (b) 読み直し: 写した重みを lgb.Booster で読み、7 lane の特徴の表に掛けた確率・raw が pred.pkl (fit_x の stage_arm の学習直後の予測) と全行で差 0。
      木の数 = pred.pkl の n_trees、特徴の名前と順 = casmi26-p130-c の features.json (δ の 150 列)
  (c) まとめた C (NB の作り): 読み直した 8 本の確率の平均 s̄ で並べ raw の平均 r̄ で守り (θ = s2.json の NP_full、A′ は rules.json の θ) → EV1 の分子ごとの RR が
      p137-s2 の ev1_s2.parquet の NP_on (scored の行 1,327)・A_on (全 1,571 行) と 1e-12 で一致
出力: experiments/evidence/p137-smoke/c0.json (集計だけ)、data/processed/p137/lb/c0/{NP_full,A_prime}/{models/<腕>_s<seed>.txt, features.json} (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p137/lb_c0.py
"""
import json, os, shutil, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fit_x as FX  # noqa: E402  (fit_arms・judge_arms・roles を import 済み)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FA, R = FX.FA, FX.R
PR = FX.PR
EV = os.path.join(ROOT, 'experiments/evidence/p137-smoke')
OUT = os.path.join(PR, 'p137/lb/c0')
FJ130 = os.path.join(PR, 'kaggle_assets/casmi26-p130-c/casmi26-p130-c/features.json')
S2J = os.path.join(ROOT, 'experiments/evidence/p137-s2/s2.json')
S2P = os.path.join(PR, 'p137/fit/s2/ev1_s2.parquet')
NEG = os.path.join(FX.OUT, 'arms/NPX_r1_h0/models/NPX_r1_h0_crossonly_s7.txt')
SEEDS = FA.SEEDS8
T0 = time.time()


def log(*a):
    print(f'[p137 lb_c0 {time.time() - T0:.0f}s]', *a, flush=True)


def main():
    import lightgbm as lgb
    assert not FX.TRY, 'P137X_OUT を外して回す (本番の腕を読む)'
    pj = os.path.join(EV, 'c0.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    feats, _mv = FA.feats_mono()
    F130 = json.load(open(FJ130))
    assert list(feats) == list(F130['feats']) and len(feats) == 150, '腕の特徴が δ の NB の 150 列と違う'
    S2 = json.load(open(S2J))
    TN = S2['theta']['NP_full']
    assert TN['theta_sel'] == 'q50' and TN['theta_value'] == TN['theta_rule_value'] and not TN['theta_fallback'], TN
    TH = dict(NP_full=float(TN['theta_value']), A_prime=float(FX.THETA_A))
    assert TH['NP_full'] == 1.9713451307499428 and TH['A_prime'] == float(S2['theta']['A_prime']) == 2.0115132073416913, TH
    # 負の確かめ (交差の C は書き出せない)
    try:
        R.assert_exportable(NEG, 'p137 lb_c0 の負の確かめ')
        neg = 'FAIL (cross_only を書き出せた)'
    except R.SealedError as e:
        neg = f'ok: {e}'
    assert neg.startswith('ok'), neg
    E, ke, mk = FX.frame()
    P2 = pd.read_parquet(S2P)
    assert list(P2.molecule_id) == ke and int(P2.scored.sum()) == 1327, '枠の分子の並びが ev1_s2 と違う'
    sc = P2.scored.values
    FL = FA.lane_frames(feats)
    res = dict(prop='PROP-137', stage='段 2 の 2-4 の前半 (LB の腕 NP_full+守り の重み・θ・特徴の版の確かめ、まとめた C の EV1)', arms={},
               feats_eq_p130=True, n_feats=len(feats), lightgbm=lgb.__version__, negative_cross_only=neg,
               theta_source=dict(NP_full='experiments/evidence/p137-s2/s2.json theta.NP_full (q50)', A_prime='experiments/evidence/p137-rule/rules.json theta_rule'))
    SRC = dict(NP_full=lambda sd: os.path.join(FX.OUT, 'arms/NP_full/models', f'NP_full_finaltrain_s{sd}.txt'),
               A_prime=lambda sd: os.path.join(PR, 'p133/lb/c0/A_prime/models', f'A_prime_s{sd}.txt'))
    KIND = dict(NP_full='final_train', A_prime='legacy_ok')
    PROV = dict(NP_full='data/processed/p137/fit/arms/NP_full/models/NP_full_finaltrain_s<seed>.txt (scripts/p137/fit_x.py --stage arm --arm NP_full)',
                A_prime='data/processed/p133/lb/c0/A_prime/models (PROP-133 scripts/p133/lb_c0.py, = casmi26-p133a-c)')
    REF = dict(NP_full='NP_on', A_prime='A_on')
    for a in ('NP_full', 'A_prime'):
        pr = FX.load_pred(a)
        assert pr['seeds'][:8] == SEEDS, pr['seeds']
        NT = int(pr['n_trees'])
        MD = os.path.join(OUT, a, 'models'); os.makedirs(MD, exist_ok=True)
        reload, msha, kinds, P8 = {}, {}, {}, dict(prob=[], raw=[])
        for sd in SEEDS:
            src = SRC[a](sd)
            k0 = R.assert_exportable(src, f'p137 lb_c0 {a} s{sd} (写す前)')
            dst = os.path.join(MD, f'{a}_s{sd}.txt')
            shutil.copyfile(src, dst)
            assert FX.file_sha(src) == FX.file_sha(dst)
            k1 = R.assert_exportable(dst, f'p137 lb_c0 {a} s{sd} (写した後)')
            assert k0 == k1 == KIND[a], (a, sd, k0, k1)
            kinds[sd] = k1
            msha[sd] = FX.file_sha(dst)
            b = lgb.Booster(model_file=dst)
            assert b.current_iteration() == NT and b.feature_name() == list(feats), (a, sd, b.current_iteration())
            for l, F in FL.items():
                p2, r2 = b.predict(F[feats]), b.predict(F[feats], raw_score=True)
                p1, r1 = pr['pred'][l][sd]
                reload[f'{l}|{sd}'] = float(max(np.abs(p1 - p2).max(), np.abs(r1 - r2).max()))
                if l == 'ev1':
                    P8['prob'].append(p2); P8['raw'].append(r2)
            log(a, 'seed', sd, kinds[sd], 'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
        s_bar, r_bar = np.vstack(P8['prob']).mean(0), np.vstack(P8['raw']).mean(0)
        on, off, fire, _p0 = FX.rr_agg(s_bar, r_bar, TH[a], ke)
        ref = P2[REF[a]].values
        m = sc if a == 'NP_full' else np.ones(len(ke), bool)
        agg_diff = float(np.abs(on[m] - ref[m]).max())
        assert np.isnan(ref[~m]).all() if a == 'NP_full' else True
        lay = E.layer.values
        fj = dict(F130, prop='PROP-137', arm=a, n_trees=NT, theta=TH[a], theta_label='q50',
                  models={f'{a}_s{sd}.txt': msha[sd] for sd in SEEDS}, weight_kind=KIND[a], source=PROV[a])
        json.dump(fj, open(os.path.join(OUT, a, 'features.json'), 'w'), indent=1)
        res['arms'][a] = dict(theta=TH[a], n_trees=NT, weight_kind=KIND[a], exportable_before_after=True,
                              reload=dict(max_abs=float(max(reload.values())), pass_=bool(max(reload.values()) == 0.0)),
                              agg=dict(ref=f'ev1_s2.parquet {REF[a]}', n_rows=int(m.sum()), max_abs_diff=agg_diff, pass_=bool(agg_diff < 1e-12),
                                       layer_on_scored={c: float(on[m & (lay == c)].mean()) for c in FX.LAY},
                                       fire_rate_scored=float(fire[m].mean())),
                              models={f'{a}_s{sd}.txt': msha[sd] for sd in SEEDS},
                              features_json_sha256=FX.file_sha(os.path.join(OUT, a, 'features.json')))
        log(a, 'NT', NT, 'θ', TH[a], 'reload', res['arms'][a]['reload'], 'agg', res['arms'][a]['agg'])
    # A′ の写しの元 (133 の c0) と 137 の腕 A_prime の txt が同じ物か (記述)
    res['A_prime_same_as_p137_fit'] = {sd: FX.file_sha(SRC['A_prime'](sd)) == FX.file_sha(os.path.join(FX.OUT, 'arms/A_prime/models', f's{sd}.txt'))
                                       for sd in SEEDS}
    res['pass_'] = dict(reload=all(v['reload']['pass_'] for v in res['arms'].values()),
                        agg_eq_s2=all(v['agg']['pass_'] for v in res['arms'].values()),
                        exportable=True, negative=neg.startswith('ok'), A_prime_same=all(res['A_prime_same_as_p137_fit'].values()))
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('c0.json', res['pass_'])
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
