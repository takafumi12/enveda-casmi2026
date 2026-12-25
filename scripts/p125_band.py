"""PROP-125 帯の確定 (submission-p125-rule、smoke の後・push の前、.venv、CPU 数秒、rules.json band_reregister)。
  C2  : まとめた C の NB の値 = 6 lane の NB の両腕 − 同じ nbrun の α_d の list (per_mol_<lane>.parquet の nb_<腕> − nb_alpha_d、GL の揺れを含まない差)。
        C2a = mb32 (32 分子)、C2b = e180_400・rest_0〜2 の C2b の分子。MM2-A は NB が無いので記述しない。jnp_c1 の NB の C1 は記述だけ (e1 の学習内の panel)
  C1  : まとめた C の J の再生 (p125-c0 agg.json の j、β′ も直接) − v5_J− から α_d′ の −0.0015 を引く
  SE  : 同じ分子ごとの差を test 型の層の重みで混ぜた SD と σ_T4 0.026 [仮] の二乗和 ÷ √124 (σ_GL は NB の差に含まれるので足さない)
  τ   : √(0.010² + (0.25·D3_tt)² + (ρ·SE_ctr)²)、SE_ctr = √((0.3·SE_C2a)² + (0.3·SE_C2b)²) (式は rules.json のまま)
  pair: SE_pair = 6 lane の NB の δ − β′ (C2) と J の分子ごとの δ − β′ (C1) を混ぜた SD と σ_T4、τ_pair 0.005 (R4 の 2 kernel の照合で足すことがある)
  前提: S0 (p125-c0)・S1/S2 (identity.json)・S2′ (s2prime.json)・S4/S5 (agg.json) が通っていること (通らなければ帯を作らない)
  PROP-124 §7.4 の 1 行 (v5_J−′ を基準にすると中心が両腕とも +0.0004、2 本の差は 0 → 登録し直し不要) を記録だけ
出力: experiments/evidence/p125-smoke/band.json (上書きしない、--force で)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_band.py [--force]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from p125_rule import W_TT, RHO, RHO_LO, RHO_HI, N_LB, SIG_GL, TAU0, TAU_PAIR, ALPHA_D_PRIME_C1, mix  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SM = os.path.join(PR, 'p125/smoke')
EVS = os.path.join(ROOT, 'experiments/evidence/p125-smoke')
EVC = os.path.join(ROOT, 'experiments/evidence/p125-c0')
LB_ALPHA_D = 0.393
C2B_LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2']
ARMS = ('bp_allow', 'c_rel')


def prereq():
    s0 = json.load(open(os.path.join(EVC, 's0.json')))
    idt = json.load(open(os.path.join(EVS, 'identity.json')))
    s2p = json.load(open(os.path.join(EVS, 's2prime.json')))
    agg = json.load(open(os.path.join(EVS, 'agg.json')))
    s0_ok = bool(s0['S0_pass'])
    lanes = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
    s12 = {l: bool(idt[l]['S1_gate'] and idt[l]['S2_pass']) for l in lanes}
    s3 = {l: {ly: {a: idt[l]['S3'][ly][f'{a}_nb_minus_replay'] for a in ARMS} for ly in idt[l]['S3']} for l in lanes}
    s3max = max(abs(v) for l in s3.values() for ly in l.values() for v in ly.values())
    r = dict(S0=s0_ok, S1_S2=s12, S2prime=bool(s2p['S2prime_pass']), S3_max_abs_layer_diff=s3max, S3_line=0.003,
             S4=agg['S4']['pass_'], S5=agg['S5']['pass_'])
    r['ok'] = bool(r['S0'] and all(s12.values()) and r['S2prime'] and r['S4'] and r['S5'])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    out_f = os.path.join(EVS, 'band.json')
    assert a.force or not os.path.exists(out_f), f'{out_f} は既にある (上書きしない)'
    pre = prereq()
    assert pre['ok'], ('[p125 band] S0〜S5 が通っていない → 帯を作らず push しない', pre)
    pm = {l: pd.read_parquet(os.path.join(SM, f'per_mol_{l}.parquet')) for l in ['mb32', 'jnp_c1'] + C2B_LANES}
    for l, d in pm.items():
        assert len(d) > 0 and d[['nb_bp_allow', 'nb_c_rel', 'nb_alpha_d']].notna().all().all(), l
    c2a = pm['mb32']; assert (c2a.layer == 'C2a').all() and len(c2a) == 32
    c2b = pd.concat([pm[l] for l in C2B_LANES]); c2b = c2b[c2b.layer == 'C2b']
    assert not c2b.duplicated(['molecule_id']).any(), 'C2b の分子が lane をまたいで重複'
    ag = json.load(open(os.path.join(EVC, 'agg.json')))
    J = ag['j']
    interim = ag['band_interim']
    rule = json.load(open(os.path.join(ROOT, 'experiments/evidence/p125-rule/rules.json')))
    res = dict(prop='PROP-125', id='submission-p125-rule', stage='帯の確定 (smoke の後・push の前、rules.json band_reregister)', prereq=pre,
               pair_def='Δ1 = LB(C の NB の腕) − LB(α_d NB 0.393)、同じ public 124 分子・同じ Web の T4・同じ上流', arms={})
    for arm in ARMS:
        jn, jx = J['j_c1np'][arm + '_agg'], J['j_c1x'][arm + '_agg']
        c1m = (jn['d'] + jx['d']) / 2 - ALPHA_D_PRIME_C1
        c1s = float(np.sqrt((jn['sd_mol'] ** 2 + jx['sd_mol'] ** 2) / 2))
        da = c2a['nb_' + arm] - c2a['nb_alpha_d']; db = c2b['nb_' + arm] - c2b['nb_alpha_d']
        ms = {'C1': (c1m, c1s), 'C2a': (float(da.mean()), float(da.std(ddof=1))), 'C2b': (float(db.mean()), float(db.std(ddof=1))), 'C3': (0.0, 0.0)}
        d3, sd = mix(ms)
        se = float(np.sqrt(sd ** 2 + SIG_GL ** 2) / np.sqrt(N_LB))
        se_l = dict(C2a=float(da.std(ddof=1) / np.sqrt(len(da))), C2b=float(db.std(ddof=1) / np.sqrt(len(db))))
        se_ctr = float(np.sqrt((0.3 * se_l['C2a']) ** 2 + (0.3 * se_l['C2b']) ** 2))
        tau = float(np.sqrt(TAU0 ** 2 + ((RHO_HI - RHO_LO) / 2 * d3) ** 2 + (RHO * se_ctr) ** 2))
        hw = float(np.sqrt((1.96 * se) ** 2 + tau ** 2))
        ctr = RHO * d3
        jd = pm['jnp_c1']['nb_' + arm] - pm['jnp_c1']['nb_alpha_d']
        res['arms'][arm] = dict(
            C1_np=c1m, C1_np_sd=c1s, G_C2a=ms['C2a'][0], G_C2a_sd=ms['C2a'][1], n_C2a=len(da), G_C2b=ms['C2b'][0], G_C2b_sd=ms['C2b'][1], n_C2b=len(db),
            moved=dict(C2a=float((da.abs() > 1e-9).mean()), C2b=float((db.abs() > 1e-9).mean())),
            D3_tt=float(d3), mix_sd=sd, SE=se, SE_C2=se_l, SE_ctr=se_ctr, tau=tau, center=float(ctr), halfwidth=hw,
            band_delta=[float(ctr - hw), float(ctr + hw)], band_lb=[float(LB_ALPHA_D + ctr - hw), float(LB_ALPHA_D + ctr + hw)],
            sens={f'C1w={w:.1f}': {f'rho={r:.2f}': round(r * (w * c1m + (0.8 - w) / 2 * (ms['C2a'][0] + ms['C2b'][0])), 4)
                                     for r in (0.1, 0.2, 0.35, 0.5, 0.6, 0.8, 1.0)} for w in (0.1, 0.2, 0.3, 0.4, 0.5)},
            draft=dict(center=rule['band_draft']['values'][arm]['center'], halfwidth=rule['band_draft']['values'][arm]['halfwidth']),
            interim_c0=dict(center=interim[arm]['center'], halfwidth=interim[arm]['halfwidth']),
            desc_jnp_c1_nb_minus_alpha_d=dict(d=float(jd.mean()), sd=float(jd.std(ddof=1)), n=len(jd), note='記述だけ (e1 が学習内の panel、C1 は J で読む)'),
            p121_reference_C2b_9lane=interim[arm].get('D3_tt'))
    # 2 本の差 (δ − β′)
    ea = c2a['nb_c_rel'] - c2a['nb_bp_allow']; eb = c2b['nb_c_rel'] - c2b['nb_bp_allow']
    jd = [J[l]['c_rel_minus_bp_allow_agg'] for l in ('j_c1np', 'j_c1x')]
    ms = {'C1': ((jd[0]['d'] + jd[1]['d']) / 2, float(np.sqrt((jd[0]['sd_mol'] ** 2 + jd[1]['sd_mol'] ** 2) / 2))),
          'C2a': (float(ea.mean()), float(ea.std(ddof=1))), 'C2b': (float(eb.mean()), float(eb.std(ddof=1))), 'C3': (0.0, 0.0)}
    mu, sdp = mix(ms)
    se_p = float(np.sqrt(sdp ** 2 + SIG_GL ** 2) / np.sqrt(N_LB))
    ctr_p = RHO * (res['arms']['c_rel']['D3_tt'] - res['arms']['bp_allow']['D3_tt'])
    hw_p = float(np.sqrt((1.96 * se_p) ** 2 + TAU_PAIR ** 2))
    res['pair_d_minus_bp'] = dict(center=float(ctr_p), D3_pair_direct=float(mu), mix_sd=sdp, SE_pair=se_p, tau_pair=TAU_PAIR, halfwidth=hw_p,
                                  band=[float(ctr_p - hw_p), float(ctr_p + hw_p)],
                                  moved=dict(C2a=float((ea.abs() > 1e-9).mean()), C2b=float((eb.abs() > 1e-9).mean())),
                                  draft=dict(center=rule['band_draft']['values']['pair_d_minus_bp']['center'], halfwidth=rule['band_draft']['values']['pair_d_minus_bp']['halfwidth']),
                                  interim_c0=dict(center=interim['pair']['center'], halfwidth=interim['pair']['halfwidth']),
                                  pending='R4 の 2 kernel の照合で上流が一致しなければ、その差 (visible の分子ごとの差を n 124 に換算) を τ_pair に足して LB の前に登録し直す (B1)')
    res['sigma'] = dict(sigma_T4=SIG_GL, sigma_T4_note='Web の T4 の z の違い (手元に無い) の分子ごとの SD 0.026 [仮、PROP-121 の σ_GL の値を上側の代理]',
                        sigma_GL='手元の GPU の GLACIER の batch の揺れ = NB の分子ごとの差に含まれる → 足さない')
    res['fixed'] = dict(rho=RHO, rho_range=[RHO_LO, RHO_HI], tau0=TAU0, w_tt=W_TT, n_lb=N_LB, alpha_d_prime_c1=ALPHA_D_PRIME_C1)
    res['prop124_line'] = dict(text='PROP-124 §7.4 (p124-c): J-c1np の基準を v5_J−′ にすると C1_np +0.0060 → D3_tt +0.0012 → 中心 +0.0004 (ρ 0.35、β′・δ とも)。'
                                    '帯 ±0.037〜0.041 の 1%、2 本の差の帯は両腕で同じだけ動くので 0 → 登録し直し不要 (帯はこの json の値のまま)',
                               center_shift_both_arms=0.0004, pair_shift=0.0, reregister=False)
    res['policy'] = dict(final_candidate=False, final_selection_k='数えない (final-selection-policy の k に入れない)',
                         lb_positive_only_exception='11-03 ユーザー決定 (PROP-121 論点 10 と同じ扱い): info の LB',
                         resubmit='配線の誤りと採点エラーのときだけ (PROP-121 論点 7)', verdict_vocab='info の 2 軸 (配線 → adopted-info / info、LB の値は U3・U4 の有無の記録)',
                         unexpected='§3.4 の U1〜U4 と調べる順は rules.json unexpected のまま')
    json.dump(res, open(out_f, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(prereq=pre['ok'], S3max=pre['S3_max_abs_layer_diff'],
                          **{a: dict(center=round(v['center'], 4), hw=round(v['halfwidth'], 4), lb=[round(x, 3) for x in v['band_lb']], D3=round(v['D3_tt'], 4),
                                     C2a=round(v['G_C2a'], 4), C2b=round(v['G_C2b'], 4), C1=round(v['C1_np'], 4)) for a, v in res['arms'].items()},
                          pair=dict(center=round(res['pair_d_minus_bp']['center'], 4), hw=round(res['pair_d_minus_bp']['halfwidth'], 4))), ensure_ascii=False))


if __name__ == '__main__':
    main()
