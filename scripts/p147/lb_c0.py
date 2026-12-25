"""PROP-147 段 4 の後半 (.venv、CPU): 提出の NB に載せる C (B2_full・B3mn_full・B3mc_full、fit_b.py --stage final) の重み・θ・特徴の版を確かめ、
text の重みと features.json を腕ごとに用意する。scripts/p136/lb_c0.py の型 (16 seed で学んだうち先頭 8 本を NB に、θ = final_theta.json の腕の値)。

  (a) 書き出しの入口: 写す前と写した後の重みに 1 本ずつ roles.assert_exportable (= final_train、fit_b の final で台帳に足した物)。
      負の確かめ: 交差の C (fit_b/arms/B2_r1_h0 の crossonly、台帳で cross_only) を渡して SealedError
  (b) 読み直し: 写した重みを lgb.Booster で読み、bind(<腕>) の後の FA.lane_frames (= fit_b.lane_frames_b、stk つき) の 7 lane に掛けた確率・raw が
      pred.pkl (stage_arm の学習直後の予測) と全行で差 0。木の数 = pred.pkl の n_trees、特徴 = δ_R の 155 列 (columns.json) + 末尾の stk
  (c) features.json: casmi26-p136d-c の features.json (m6・seeds・e1_names) に腕・156 列・木の数・θ・重みの sha・stk の定義を上書き
出力: experiments/evidence/p147-s4/c0.json、data/processed/p147/lb/c0/<腕>/{models/<腕>_s<seed>.txt, features.json} (git 外)
usage: PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/lb_c0.py
"""
import json, os, shutil, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fit_b as FB  # noqa: E402
import numpy as np  # noqa: E402

XR, FX, FA, R = FB.XR, FB.FX, FB.FA, FB.R
PR = FX.PR
EV = FB.EV4D
OUT0 = os.path.join(PR, 'p147/lb/c0')
FJ136 = os.path.join(PR, 'kaggle_assets/casmi26-p136d-c/casmi26-p136d-c/features.json')
NEG = os.path.join(FB.OUTB, 'arms/B2_r1_h0/models/B2_r1_h0_crossonly_s7.txt')
SEEDS = FA.SEEDS8
STK_DEF = ('stk = 分子の中の窓の行 (e1_raw の在る行) の e1_raw (pop の並べ替えの前の engine 1 の ranker の生の点) の順位 (降順・method min) / 窓の行の数、'
           '窓の外は欠け (scripts/p147/fit_b.py の stk_q)。学習は R_m の点 (H・hx・rm は B の割りの OOF の ranker_m_b、np は全部の ranker_m)、NB は R_s の点 (cell 17 の E1RAW125)')
T0 = time.time()


def log(*a):
    print(f'[p147 lb_c0 {time.time() - T0:.0f}s]', *a, flush=True)


def one(st, TJ, F136, lgb):
    nm = f'{st}_full'
    FB.bind(st, out=FB.OUTF, ev=FB.EV4D)
    feats, _mv = FA.feats_mono()
    assert len(feats) == 156 and feats[-1] == 'stk' and list(feats[:155]) == list(XR.COLS['features']) == list(F136['feats']), ('腕の特徴', nm, feats[-3:])
    e1n = [c[len('e1__'):] for c in feats if c.startswith('e1__')]
    assert e1n == list(F136['e1_names']) and len(e1n) == 126
    tj = TJ['arms'][nm]
    assert not tj['fallback'] and tj['theta'] == tj['theta_rule_value'], (nm, tj)
    TH = float(tj['theta'])
    js = json.load(open(os.path.join(EV, 'arms', f'{nm}.json')))
    pr = FX.load_pred(nm)
    assert pr['seeds'][:8] == SEEDS and len(pr['seeds']) == 16, pr['seeds']
    NT = int(pr['n_trees'])
    assert NT == int(js['n_trees']) == int(tj['n_trees']), (NT, js['n_trees'], tj['n_trees'])
    FL = FA.lane_frames(feats)
    assert set(FL) == set(pr['pred']), (sorted(FL), sorted(pr['pred']))
    out = os.path.join(OUT0, nm); os.makedirs(os.path.join(out, 'models'), exist_ok=True)
    reload, msha, kinds, stk_present = {}, {}, {}, {}
    for l, F in FL.items():
        stk_present[l] = round(float(np.isfinite(F['stk'].values).mean()), 4)
    for sd in SEEDS:
        fn = f'{nm}_finaltrain_s{sd}.txt'
        assert fn in js['models'], (fn, js['models'])
        src = os.path.join(FB.OUTF, 'arms', nm, 'models', fn)
        k0 = R.assert_exportable(src, f'p147 lb_c0 {nm} s{sd} (写す前)')
        dst = os.path.join(out, 'models', f'{nm}_s{sd}.txt')
        shutil.copyfile(src, dst)
        assert FX.file_sha(src) == FX.file_sha(dst)
        k1 = R.assert_exportable(dst, f'p147 lb_c0 {nm} s{sd} (写した後)')
        assert k0 == k1 == 'final_train', (sd, k0, k1)
        kinds[sd] = k1; msha[sd] = FX.file_sha(dst)
        b = lgb.Booster(model_file=dst)
        assert b.current_iteration() == NT and b.feature_name() == list(feats), (sd, b.current_iteration(), b.feature_name()[-3:])
        for l, F in FL.items():
            p2, r2 = b.predict(F[feats]), b.predict(F[feats], raw_score=True)
            p1, r1 = pr['pred'][l][sd]
            reload[f'{l}|{sd}'] = float(max(np.abs(p1 - p2).max(), np.abs(r1 - r2).max()))
        log(nm, 'seed', sd, k1, 'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
    fj = dict(F136, prop='PROP-147', arm=nm, feats=list(feats), e1_names=e1n, n_trees=NT, theta=TH, theta_label=tj['theta_sel'],
              models={f'{nm}_s{sd}.txt': msha[sd] for sd in SEEDS}, weight_kind='final_train', stk=STK_DEF,
              source=f'data/processed/p147/fit_b/final/arms/{nm}/models/{nm}_finaltrain_s<seed>.txt (scripts/p147/fit_b.py --stage final --arm {nm})')
    json.dump(fj, open(os.path.join(out, 'features.json'), 'w'), indent=1, ensure_ascii=False)
    mx = float(max(reload.values()))
    return dict(arm=nm, n_feats=len(feats), theta=TH, theta_sel=tj['theta_sel'], theta_cross_median=tj['cross_theta']['median'], n_trees=NT,
                weight_kind=kinds, reload=dict(max_abs=mx, pass_=bool(mx == 0.0), n=len(reload)), stk_present=stk_present,
                models={f'{nm}_s{sd}.txt': msha[sd] for sd in SEEDS}, features_json_sha256=FX.file_sha(os.path.join(out, 'features.json')))


def main():
    import lightgbm as lgb
    pj = os.path.join(EV, 'c0.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    TJ = json.load(open(os.path.join(EV, 'final_theta.json')))
    F136 = json.load(open(FJ136))
    assert F136['arm'] == 'NP_full_R' and len(F136['feats']) == 155
    try:
        R.assert_exportable(NEG, 'p147 lb_c0 の負の確かめ')
        neg = 'FAIL (交差の C を書き出せた)'
    except R.SealedError as e:
        neg = f'ok: {e}'
    assert neg.startswith('ok'), neg
    res = dict(prop='PROP-147', id='p147-s4-final', stage='段 4 の後半 (提出の C の重み・θ・特徴の版の確かめ)', lightgbm=lgb.__version__,
               negative_cross_only=neg, arms={})
    for st in FB.FINAL_SETS:
        res['arms'][f'{st}_full'] = one(st, TJ, F136, lgb)
    res['pass_'] = dict(reload=all(a['reload']['pass_'] for a in res['arms'].values()), exportable=True, negative=neg.startswith('ok'))
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('c0.json', res['pass_'], {k: (v['theta'], v['n_trees'], v['reload']['max_abs']) for k, v in res['arms'].items()})
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
