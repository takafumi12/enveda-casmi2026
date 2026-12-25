"""PROP-143 段 2 (.venv、CPU): δ の NB に載せる C (NP_full@R-fz、段 1 の final) の重み・θ・特徴の版を確かめ、text の重みと features.json を用意する。
scripts/p136/lb_c0.py を写した物 (違いは腕・θ・木の数・置き場だけ)。以下は 136 の説明のまま: scripts/p137/lb_c0.py の型 (137 の NP_full と同じ: 16 seed で学んだうち最初の 8 本を NB に、θ は 16 seed の H の OOF で規則どおり選んだ値 = s3_5.json)。

  (a) 書き出しの入口: 写す前と写した後の重みに 1 本ずつ roles.assert_exportable (= final_train、P136XR_REG=1 で台帳に足した物)。
      負の確かめ: 交差の C (fit_xr/R の NPX_r1_h0 の重み、TRY の印で台帳に無い) を渡して SealedError
  (b) 読み直し: 写した重みを lgb.Booster で読み、7 lane の特徴の表 (feat_r) に掛けた確率・raw が pred.pkl (stage_arm の学習直後の予測) と全行で差 0。
      木の数 = pred.pkl の n_trees (236)、特徴の名前と順 = experiments/evidence/p136-rule-s3/columns.json の 155 列 (先頭 150 = casmi26-p130-c の features.json)
  (c) まとめた C (NB の作り): 8 本の確率の平均 s̄ で並べ raw の平均 r̄ で守り (θ = s3_5.json の q50、相手 R_m の窓) → EV1 の層ごとの RR と発火の割合を
      記述で残す (NP_full は np-examples の 241 構造を学ぶので、層の値は scored の行だけ。手元の判定には使わない)
出力: experiments/evidence/p136-smoke-d/c0.json、data/processed/p136/lb/c0/NP_full_R/{models/NP_full_R_s<seed>.txt, features.json} (git 外)
usage (PROP-143): P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/lb_c0.py
"""
import json, os, shutil, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
assert os.environ.get('P136XR_VAR') == 'R-fz' and os.environ.get('P136XR_REG') == '1' and os.environ.get('P143_TAG') == 'final'   # 重みは読むだけ (学ばない)
import fit_xr as XR  # noqa: E402  (P137X_OUT を fit_xr/R に向け、列を 155 に、lane の表を feat_r にする)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FX, FA, R, S2 = XR.FX, XR.FX.FA, XR.FX.R, XR.S2
PR = FX.PR
EV = os.path.join(ROOT, 'experiments/evidence/p143-smoke')
ARM, SRCARM = 'NP_full_Rfz', 'NP_full'
OUT = os.path.join(PR, 'p143/lb/c0', ARM)
FJ130 = os.path.join(PR, 'kaggle_assets/casmi26-p130-c/casmi26-p130-c/features.json')
S35 = os.path.join(ROOT, 'experiments/evidence/p143-s1/final_theta.json')
NEG = os.path.join(PR, 'p136/fit_xr/R-fz/arms/NPX_r1_h0/models/NPX_r1_h0_crossonly_s7.txt')   # 交差の C (TRY、台帳に無い)
SEEDS = FA.SEEDS8
T0 = time.time()


def log(*a):
    print(f'[p143 lb_c0 {time.time() - T0:.0f}s]', *a, flush=True)


def main():
    import lightgbm as lgb
    pj = os.path.join(EV, 'c0.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    os.makedirs(EV, exist_ok=True); os.makedirs(os.path.join(OUT, 'models'), exist_ok=True)
    feats, _mv = FA.feats_mono()
    F130 = json.load(open(FJ130))
    assert list(feats) == list(XR.COLS['features']) and len(feats) == 155 and list(feats[:150]) == list(F130['feats']), '腕の特徴が columns.json の 155 列と違う'
    e1n = [c[len('e1__'):] for c in feats if c.startswith('e1__')]
    assert len(e1n) == 126 and e1n[:121] == list(F130['e1_names']) and e1n[121:] == [c[len('e1__'):] for c in XR.EL], e1n[115:]
    S = json.load(open(S35))
    TN = S['theta_Rm']
    assert TN['theta_sel'] == 'q50' and TN['theta_value'] == TN['theta_rule_value'] and not TN['theta_fallback'], TN
    TH = float(TN['theta_value'])
    assert TH == 2.1472138640841756, TH
    try:
        R.assert_exportable(NEG, 'p143 lb_c0 の負の確かめ')
        neg = 'FAIL (交差の C を書き出せた)'
    except R.SealedError as e:
        neg = f'ok: {e}'
    assert neg.startswith('ok'), neg
    pr = FX.load_pred(SRCARM)
    assert pr['seeds'][:8] == SEEDS and len(pr['seeds']) == 16, pr['seeds']
    NT = int(pr['n_trees'])
    assert NT == S['n_trees'] == 178, NT
    FL = FA.lane_frames(feats)
    assert set(FL) == set(pr['pred']), (sorted(FL), sorted(pr['pred']))
    reload, msha, kinds, P8 = {}, {}, {}, dict(prob=[], raw=[])
    for sd in SEEDS:
        src = os.path.join(XR.OUTD, 'arms', SRCARM, 'models', f'NP_full_finaltrain_s{sd}.txt')
        assert FX.file_sha(src) == S['models'][f'NP_full_finaltrain_s{sd}.txt'], (sd, 'final_theta.json の sha と違う')
        k0 = R.assert_exportable(src, f'p143 lb_c0 s{sd} (写す前)')
        dst = os.path.join(OUT, 'models', f'{ARM}_s{sd}.txt')
        shutil.copyfile(src, dst)
        assert FX.file_sha(src) == FX.file_sha(dst)
        k1 = R.assert_exportable(dst, f'p143 lb_c0 s{sd} (写した後)')
        assert k0 == k1 == 'final_train', (sd, k0, k1)
        kinds[sd] = k1; msha[sd] = FX.file_sha(dst)
        b = lgb.Booster(model_file=dst)
        assert b.current_iteration() == NT and b.feature_name() == list(feats), (sd, b.current_iteration(), b.feature_name()[:3])
        for l, F in FL.items():
            p2, r2 = b.predict(F[feats]), b.predict(F[feats], raw_score=True)
            p1, r1 = pr['pred'][l][sd]
            reload[f'{l}|{sd}'] = float(max(np.abs(p1 - p2).max(), np.abs(r1 - r2).max()))
            if l == 'ev1':
                P8['prob'].append(p2); P8['raw'].append(r2)
        log('seed', sd, k1, 'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
    s_bar, r_bar = np.vstack(P8['prob']).mean(0), np.vstack(P8['raw']).mean(0)
    E, ke, _mk = FX.frame()
    S2.set_partner(XR.E1W_R)
    on, off, fire, _p0 = FX.rr_agg(s_bar, r_bar, TH, ke)
    S2.set_partner(XR.E1W_O)
    lay = E.layer.values
    # NP_full は np-examples (C1 の 241) を学ぶ → その分子を外した scored で記述 (137 の ev1_s2 の scored と同じ定義を借りる)
    P2 = pd.read_parquet(os.path.join(PR, 'p137/fit/s2/ev1_s2.parquet'))
    assert list(P2.molecule_id) == ke
    sc = P2.scored.values
    fj = dict(F130, prop='PROP-143', arm=ARM, feats=list(feats), e1_names=e1n, n_trees=NT, theta=TH, theta_label='q50',
              models={f'{ARM}_s{sd}.txt': msha[sd] for sd in SEEDS}, weight_kind='final_train',
              source='data/processed/p143/fit_xr/R-fz_final/arms/NP_full/models/NP_full_finaltrain_s<seed>.txt (scripts/p136/fit_xr.py --stage arm --arm NP_full, P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final)')
    json.dump(fj, open(os.path.join(OUT, 'features.json'), 'w'), indent=1)
    res = dict(prop='PROP-143', stage='段 2 (δ の NB の C = NP_full@R-fz の重み・θ・特徴の版の確かめ)', arm=ARM, n_feats=len(feats),
               lightgbm=lgb.__version__, negative_cross_only=neg, theta=TH, theta_source='experiments/evidence/p143-s1/final_theta.json theta_Rm (q50、相手 R_m)',
               n_trees=NT, weight_kind=kinds, reload=dict(max_abs=float(max(reload.values())), pass_=bool(max(reload.values()) == 0.0), n=len(reload)),
               agg_ev1_desc=dict(partner='R_m (data/processed/p136/e1_up1_m)', n_scored=int(sc.sum()),
                                 layer_on_scored={c: float(on[sc & (lay == c)].mean()) for c in FX.LAY},
                                 layer_off_scored={c: float(off[sc & (lay == c)].mean()) for c in FX.LAY},
                                 fire_rate_scored=float(fire[sc].mean())),
               models={f'{ARM}_s{sd}.txt': msha[sd] for sd in SEEDS},
               features_json_sha256=FX.file_sha(os.path.join(OUT, 'features.json')))
    res['pass_'] = dict(reload=res['reload']['pass_'], exportable=True, negative=neg.startswith('ok'))
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('c0.json', res['pass_'], res['agg_ev1_desc'])
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
