"""PROP-135 の LB の帯 (.venv・CPU 1 コア)。scripts/p133/lb_band.py の式 (p128_band.band の 'main') を腕の名前だけ替えて使う。
  対 ① = LB(C_a+守り、casmi26-p135-src) − LB(A′+守り、casmi26-p133a-src)   (相手の順は p135-rule の opponent_order)
  対 ② = LB(C_a+守り) − LB(D_r3+守り、casmi26-p133d-src)                  (① が出ないときの代わり)
  材料 = まとめた C (NB の作り) の EV1 の分子ごとの RR の差 (scripts/p135/lb_c0.py の data/processed/p135/lb/c0/ev1_agg.parquet)
  seed の τ = guard.json (p135-s1) の腕ごとの D_EV1 の τ を二乗和で
--stage fc    → experiments/evidence/p135-s1/band_fc.json (p135-rule-fc の材料。まとめた C の対の塊の bootstrap も記録)
--stage final → experiments/evidence/submission-p135-rule/band.json (LB の前に固定、上書きしない)
usage: P133F_OUT=<abs>/data/processed/p135/fit P133F_EV=<abs>/experiments/evidence/p135-s1 scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p135/lb_band.py --stage fc|final
"""
import argparse, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_band as B  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EV = os.path.join(ROOT, 'experiments/evidence/p135-s1')
C0 = os.path.join(EV, 'c0/c0.json')
OPP = {'A_prime': 'casmi26-p133a-src', 'D_r3': 'casmi26-p133d-src'}


def band_of(S, opp, G):
    d = S['C_a+g'] - S[f'{opp}+g']
    lay = {c: d[S.layer == c].values for c in ('C1', 'C2a', 'C2b')}
    parts = {c: float(v.mean()) for c, v in lay.items()}
    d3 = 0.2 * parts['C1'] + 0.3 * parts['C2a'] + 0.3 * parts['C2b']
    b = B.band(lay, parts, d3, 2 * B.SIG ** 2, 'main')
    ta = G['pairs']['C_a+g-A_prime+g']['D_EV1']['tau_a']
    tb = G['pairs']['C_a+g-A_prime+g']['D_EV1']['tau_b'] if opp == 'A_prime' else G['pairs']['D_r3+g-A_prime+g']['D_EV1']['tau_a']
    tau_seed = float(np.hypot(ta, tb))
    hw_i = float(np.sqrt((1.96 * b['se']) ** 2 + b['tau'] ** 2 + tau_seed ** 2))
    se_ctr_rho = float((B.RHO_HI - B.RHO_LO) / 2 * abs(d3))
    hw_ii = float(1.96 * np.sqrt(b['se'] ** 2 + tau_seed ** 2 + se_ctr_rho ** 2))
    npx = d[(S.layer == 'C1') & (S.source == 'np_examples')].values
    d3_np = 0.2 * float(npx.mean()) + 0.3 * parts['C2a'] + 0.3 * parts['C2b']
    return dict(pair=f'LB(C_a+守り、casmi26-p135-src) − LB({opp}+守り、{OPP[opp]})', parts=parts, D3_tt=d3, main=b,
                desc=dict(i_with_seed_tau=dict(tau_seed=tau_seed, half_width=hw_i, delta=[b['center'] - hw_i, b['center'] + hw_i]),
                          ii_sec34_literal=dict(se_center_rho=se_ctr_rho, half_width=hw_ii, delta=[b['center'] - hw_ii, b['center'] + hw_ii]),
                          iii_np_examples_C1=dict(C1_np=float(npx.mean()), D3_tt_raw=d3_np, center=B.RHO * d3_np)))


def main(stage):
    c0 = json.load(open(C0))
    assert all(c0['pass_'].values()), c0['pass_']
    G = json.load(open(os.path.join(EV, 'guard.json')))
    S = pd.read_parquet(os.path.join(PR, 'p135/lb/c0/ev1_agg.parquet'))
    # まとめた C の D_r3+g − A′+g は c0.json と 1e-12 (133 の p133-c0 とも)
    dd = S['D_r3+g'] - S['A_prime+g']
    for c in ('C1', 'C2a', 'C2b'):
        assert abs(dd[S.layer == c].mean() - c0['pair_agg'][c]['pt']) < 1e-12, c
    res = dict(prop='PROP-135', stage=stage, material='まとめた C (NB の作り) の EV1 の分子ごとの RR の差 (scripts/p135/lb_c0.py)',
               fixed=dict(w=B.W, rho=B.RHO, rho_range=[B.RHO_LO, B.RHO_HI], sigma_T4=B.SIG, sigma_T4_times=2, tau0=B.TAU0, n_lb=B.N),
               theta={a: c0['arms'][a]['theta'] for a in c0['arms']}, n_trees={a: c0['arms'][a]['n_trees'] for a in c0['arms']},
               bands={opp: band_of(S, opp, G) for opp in ('A_prime', 'D_r3')},
               reading='LB は帯の内かの確認だけ (採否を決めない)。帯の外なら smoke と NB の identity を先に疑い司令へ。相手は p135-rule の順 (① A′+守り ② D_r3+守り)')
    if stage == 'fc':
        sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
        import judge_arms as JA
        E = JA.ev1_frame_ext()
        assert list(E.molecule_id) == list(S.molecule_id)
        A2 = {k: np.vstack([S[k].values, S[k].values]) for k in ('C_a+g', 'A_prime+g', 'D_r3+g')}
        res['pair_agg'] = {f'C_a+g-{o}+g': {c: {k: v[k] for k in ('pt', 'lo_s', 'hi_s')} for c, v in JA.pair(E, A2, 'C_a+g', f'{o}+g').items()}
                           for o in ('A_prime', 'D_r3')}
        out = os.path.join(EV, 'band_fc.json')
    else:
        out = os.path.join(ROOT, 'experiments/evidence/submission-p135-rule/band.json')
        assert not os.path.exists(out), f'{out} は書き済み (上書きしない)'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({o: dict(center=v['main']['center'], rho=v['main']['center_rho_range'], se=v['main']['se'], tau=v['main']['tau'],
                              delta=v['main']['delta'], desc_i=v['desc']['i_with_seed_tau']['delta']) for o, v in res['bands'].items()},
                     ensure_ascii=False, default=float))
    if 'pair_agg' in res:
        print(json.dumps({k: {c: round(x['pt'], 4) for c, x in v.items()} for k, v in res['pair_agg'].items()}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['fc', 'final'])
    main(ap.parse_args().stage)
