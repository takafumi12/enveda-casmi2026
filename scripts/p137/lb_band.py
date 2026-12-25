"""PROP-137 段 2 の LB の帯 (.venv・CPU 1 コア)。式は scripts/p128_band.py の band(..., 'main') をそのまま使う (133・135 の lb_band.py と同じ)。
  対 = LB(NP_full+守り) − LB(A′+守り、casmi26-p133a-src v2、LB 0.370)
  S1 を判定する変種 = bands.A_prime.main.delta[0] (p137-rule stage2.lb_band.S1_variant)。併記の変種は記録だけ

--stage fc1   → experiments/evidence/p137-rule-fc/fc_stage1.json (段 1 の後の見込みの登録し直し)。材料 = 段 1 の交差の表だけ
                (data/processed/p137/fit/s1/ev1_s1.parquet、全分子で NPX+守り − A′+守り、割り 5 通りの平均)。NP_full は未学習なので
                lb_mix の表はまだ無い。中心・SE・τ・帯、LB が見つけられる損の表 (script の SE で Φ((下端 − 真の差) / SE)、τ は別に積分した版を併記)、
                切り替えの規則が通る確率の表 (S2 = p137-rule-s の帯の確率、S1 = この帯) を作り直す
--stage fc2   → experiments/evidence/p137-rule-fc/fc_stage2.json (2-3 の後。材料 = lb_mix.py の 1 枚の表 data/processed/p137/lb/ev1_mix.parquet)
--stage final → experiments/evidence/submission-p137-rule/band.json (smoke の後・LB の前に固定、上書きしない。材料は fc2 と同じ)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p137/lb_band.py --stage fc1|fc2|final
"""
import argparse, hashlib, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
import p128_band as B  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EVR = os.path.join(ROOT, 'experiments/evidence')
RULE = json.load(open(os.path.join(EVR, 'p137-rule/rules.json')))
RS = json.load(open(os.path.join(EVR, 'p137-rule-s/rule_s.json')))
KAGG = json.load(open(os.path.join(EVR, 'p137-s0/kagg.json')))
LB_A = 0.370
F_D = 0.10
SCEN = {  # rule.py の SCEN と同じ (S2 は p137-rule-s の band_prob から)
    'np +0.010、ほか 0 (期待)': dict(np=0.010), '全部 0': dict(), 'np +0.010・C2b −0.010': dict(np=0.010, c2b=-0.010),
    'np +0.010・C2a と C2b −0.010': dict(np=0.010, c2a=-0.010, c2b=-0.010), 'np −0.020、ほか 0': dict(np=-0.020),
    'np −0.050、ほか 0': dict(np=-0.050)}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def material(stage):
    if stage == 'fc1':
        p = os.path.join(PR, 'p137/fit/s1/ev1_s1.parquet')
        S = pd.read_parquet(p)
        d = (S['X_on'] - S['A_on']).values
        name = '段 1 の交差の表 (全分子で NPX+守り − A′+守り、割り 5 通りの平均、規則の θ)'
    else:
        p = os.path.join(PR, 'p137/lb/ev1_mix.parquet')
        S = pd.read_parquet(p)
        assert {'from_cross', 'NP+g', 'A_prime+g'} <= set(S.columns), S.columns
        d = (S['NP+g'] - S['A_prime+g']).values
        name = 'lb_mix の 1 枚の表 (np と near_full の分子は交差の割り 5 通りの平均、ほかは NP_full+守り − A′+守り)'
    assert len(S) == 1571 and set(S.layer) == {'C1', 'C2a', 'C2b'}, (len(S), set(S.layer))
    assert np.isfinite(d).all() and (np.abs(d) > 1e-12).any(), '差が全部 0 か NaN (配線を疑う)'
    return S, d, p, name


def band_of(S, d):
    lay = {c: d[(S.layer == c).values] for c in ('C1', 'C2a', 'C2b')}
    parts = {c: float(v.mean()) for c, v in lay.items()}
    d3 = 0.2 * parts['C1'] + 0.3 * parts['C2a'] + 0.3 * parts['C2b']
    b = B.band(lay, parts, d3, 2 * B.SIG ** 2, 'main')
    # 併記 (i): seed の τ (K-agg の NPX r1 − A′ の D_EV1^x の τ、両側) を足した版。判定に使わない
    tau_seed = float(KAGG['tau']['on']['D_EV1'])
    hw_i = float(np.sqrt((1.96 * b['se']) ** 2 + b['tau'] ** 2 + tau_seed ** 2))
    npm = ((S.layer == 'C1') & (S.source == 'np_examples')).values
    d3_np = 0.2 * float(d[npm].mean()) + 0.3 * parts['C2a'] + 0.3 * parts['C2b']
    return dict(pair='LB(NP_full+守り) − LB(A′+守り、casmi26-p133a-src v2)', parts=parts, D3_tt=d3, main=b,
                desc=dict(i_with_seed_tau=dict(tau_seed=tau_seed, half_width=hw_i, delta=[b['center'] - hw_i, b['center'] + hw_i]),
                          iii_np_examples_C1=dict(C1_np=float(d[npm].mean()), D3_tt_raw=d3_np, center=B.RHO * d3_np)))


def detect_table(b):
    lo, se, tau, ctr = b['delta'][0], b['se'], b['tau'], b['center']
    ds = (0.0, -0.010, -0.020, -0.030, -0.040, -0.050)
    return dict(lower=lo, se=se, tau=tau,
                noise_only={f'{x:+.3f}': round(float(norm.cdf((lo - x) / se)), 3) for x in ds},
                rel_center_tau_integrated={f'{x:+.3f}': round(float(norm.cdf((lo - (ctr + x)) / np.hypot(se, tau))), 3) for x in ds},
                reading='noise_only = LB の真の差が x のとき LB の観測 (sd = SE) が帯の下端を下回る確率 (表 §3.6 の形)。'
                        'rel_center_tau_integrated = 真の差が「中心 + x + N(0, τ)」のとき (中心の不確かさを積分した版、併記)')


def switch_table(b):
    lo, se = b['delta'][0], b['se']
    bp = RS['band_prob']
    rows = {}
    for nm, t in SCEN.items():
        d_lb = F_D * t.get('np', 0) + (1 - F_D) * (t.get('c2a', 0) + t.get('c2b', 0)) / 2
        s2 = bp[nm]['入れる向き'] + bp[nm]['区別できない']
        s1 = 1 - norm.cdf((lo - d_lb) / se)
        rows[nm] = dict(S2=round(s2, 3), S1=round(float(s1), 3), switch_upper=round(float(s1 * s2), 3))
    s2 = bp['全部 0']['入れる向き'] + bp['全部 0']['区別できない']
    for x in (-0.020, -0.030, -0.050):
        s1 = 1 - norm.cdf((lo - x) / se)
        rows[f'手元は全部 0・LB にだけ {x:+.3f}'] = dict(S2=round(s2, 3), S1=round(float(s1), 3), switch_upper=round(float(s1 * s2), 3))
    return rows


def main(stage):
    S, d, p, name = material(stage)
    bands = dict(A_prime=band_of(S, d))
    b = bands['A_prime']['main']
    res = dict(prop='PROP-137', stage=stage, material=name, material_path=os.path.relpath(p, ROOT), material_sha=sha(p),
               fixed=dict(w=B.W, rho=B.RHO, rho_range=[B.RHO_LO, B.RHO_HI], sigma_T4=B.SIG, sigma_T4_times=2, tau0=B.TAU0, n_lb=B.N),
               S1_variant=RULE['stage2']['lb_band']['S1_variant'], partner=dict(kernel='casmi26-p133a-src v2', ref='58180873', lb=LB_A),
               bands=bands, lb_abs=[LB_A + b['delta'][0], LB_A + b['delta'][1]], detect=detect_table(b), switch_prob=switch_table(b),
               reading=RULE['stage2']['lb_band']['reading'])
    if stage == 'fc1':
        out = os.path.join(EVR, 'p137-rule-fc/fc_stage1.json')
    elif stage == 'fc2':
        out = os.path.join(EVR, 'p137-rule-fc/fc_stage2.json')
    else:
        out = os.path.join(EVR, 'submission-p137-rule/band.json')
        assert not os.path.exists(out), f'{out} は書き済み (上書きしない)'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(center=b['center'], rho=b['center_rho_range'], se=b['se'], tau=b['tau'], delta=b['delta'], lb_abs=res['lb_abs'],
                          parts=bands['A_prime']['parts'], desc_i=bands['A_prime']['desc']['i_with_seed_tau']['delta'],
                          desc_iii=bands['A_prime']['desc']['iii_np_examples_C1']['center'], detect=res['detect']['noise_only'],
                          switch={k: v['switch_upper'] for k, v in res['switch_prob'].items()}), ensure_ascii=False, default=float, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['fc1', 'fc2', 'final'])
    main(ap.parse_args().stage)
