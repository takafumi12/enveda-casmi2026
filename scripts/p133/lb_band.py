"""PROP-133 の LB の帯 (submission-p133-rule、LB の値の前に固定、.venv・CPU 1 コア・数秒)。§3.4 の式を p128_band.band (p127_band0 の定数) のまま数にする
(新しく選ばない、[[lb-band-center-must-match-lb-pair]])。
  対   = LB(D_r3+守り、casmi26-p133d-src) − LB(A′+守り、casmi26-p133a-src)。2 本とも LB は未 (同じ Web GPU の回で出す、論点 12 (β))
  材料 = まとめた C (NB の作り: 8 本の確率の平均で並べ raw の平均で守り、θ は腕ごとの q50) の EV1 の分子ごとの RR の差
         (scripts/p133/lb_c0.py の data/processed/p133/lb/c0/ev1_agg.parquet、c0.json の pair_agg と一致を assert)
  中心 = ρ 0.35 × D3_tt (0.2·C1 + 0.3·C2a + 0.3·C2b、C3 0.2 は差 0)、ρ 0.1〜0.6 も併記
  SE   = 層の重みで混ぜた分子ごとの差の SD と σ_T4 の二乗和 ÷ √124 (σ_T4 は 2 本の別の Web の run なので 2 回、p130_band と同じ)
  τ    = 'main' の式 (τ0 0.01・ρ の幅・C2 の SE)。帯 = 中心 ± √((1.96·SE)² + τ²)
  記述: (i) seed の τ (8 本の seed の D_EV1 の対の τ、c0.json の pair_seed_judge) を τ に足した幅 (ii) §3.4 の字面の √(SE² + τ² + 中心の推定の SE²)
        (iii) np-examples の C1 だけを C1 に使った中心 (test に最も近い C1 の型で読む感度)
出力: experiments/evidence/submission-p133-rule/band.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p133/lb_band.py
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_band as B  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
OUT = os.path.join(ROOT, 'experiments/evidence/submission-p133-rule/band.json')
C0 = os.path.join(ROOT, 'experiments/evidence/p133-c0/c0.json')


def main():
    assert not os.path.exists(OUT), f'{OUT} は書き済み (上書きしない)'
    c0 = json.load(open(C0))
    assert all(c0['pass_'].values())
    S = pd.read_parquet(os.path.join(PR, 'p133/lb/c0/ev1_agg.parquet'))
    S['d'] = S['D_r3+g'] - S['A_prime+g']
    lay = {c: S.d[S.layer == c].values for c in ('C1', 'C2a', 'C2b')}
    for c in lay:
        assert abs(lay[c].mean() - c0['pair_agg'][c]['pt']) < 1e-12, (c, 'ev1_agg が c0.json と違う')
    parts = {c: float(v.mean()) for c, v in lay.items()}
    d3 = 0.2 * parts['C1'] + 0.3 * parts['C2a'] + 0.3 * parts['C2b']
    b = B.band(lay, parts, d3, 2 * B.SIG ** 2, 'main')
    tau_seed = float(c0['pair_seed_judge']['D_EV1']['tau'])
    hw_i = float(np.sqrt((1.96 * b['se']) ** 2 + b['tau'] ** 2 + tau_seed ** 2))
    se_ctr_rho = float((B.RHO_HI - B.RHO_LO) / 2 * abs(d3))
    hw_ii = float(1.96 * np.sqrt(b['se'] ** 2 + tau_seed ** 2 + se_ctr_rho ** 2))
    npx = S[(S.layer == 'C1') & (S.source == 'np_examples')].d.values
    d3_np = 0.2 * float(npx.mean()) + 0.3 * parts['C2a'] + 0.3 * parts['C2b']
    res = dict(prop='PROP-133', stage='submission-p133-rule', pair='LB(D_r3+守り θ 1.9388、casmi26-p133d-src) − LB(A′+守り θ 2.0115、casmi26-p133a-src)',
               material='まとめた C (NB の作り) の EV1 の分子ごとの RR の差 (scripts/p133/lb_c0.py、ev1_agg.parquet)',
               fixed=dict(w=B.W, rho=B.RHO, rho_range=[B.RHO_LO, B.RHO_HI], sigma_T4=B.SIG, sigma_T4_times=2, tau0=B.TAU0, n_lb=B.N),
               n=dict(C1=len(lay['C1']), C2a=len(lay['C2a']), C2b=len(lay['C2b']), np_examples_C1=len(npx)),
               main=b,
               desc=dict(i_with_seed_tau=dict(tau_seed=tau_seed, half_width=hw_i, delta=[b['center'] - hw_i, b['center'] + hw_i]),
                         ii_sec34_literal=dict(se_center_rho=se_ctr_rho, half_width=hw_ii, delta=[b['center'] - hw_ii, b['center'] + hw_ii]),
                         iii_np_examples_C1=dict(C1_np=float(npx.mean()), D3_tt_raw=d3_np, center=B.RHO * d3_np)),
               reading=('2 本の LB の差が帯の内なら「予期せぬ無し」。帯の外は予期せぬとして記録し原因を調べる (腕・判定は変えない)。'
                        'LB の差は 1 分子 ≈ 0.008 で、帯の半幅 ~0.03 より小さい差は読めない (正典 §4.2)。A′+守り の LB は v3 の較正点 (正典 §6)'))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(center=b['center'], rho_range=b['center_rho_range'], se=b['se'], tau=b['tau'], half_width=b['half_width'], delta=b['delta'],
                          desc_i=res['desc']['i_with_seed_tau']['delta'], desc_ii=res['desc']['ii_sec34_literal']['delta'],
                          np_center=res['desc']['iii_np_examples_C1']['center']), ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
