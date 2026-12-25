"""PROP-130 の LB の帯 (submission-p130-rule、LB の値の前に固定、.venv・CPU 1 コア・数秒)。考察レビュー B2 の反映。
対 = LB(δ_J+守り θ q50 1.890) − LB(δ+守り θ 1.954、submission-p128g-lb 0.372 の実物)。分子ごとの差は p130-s1b の per_mol9 の dJEg − dEg
(まとめた C どうし、守りあり、δ+守りは p128-s1b の dAg と全分子一致)。式は p128_band.band (p127_band0 の定数) のまま新しく選ばない:
  D3_tt = 0.2·C1 + 0.3·C2a (mb32) + 0.3·C2b (e180_400・rest_0〜2)、C3 0.2 は差 0、中心 = ρ 0.35 × D3_tt (ρ 0.1〜0.6 も併記)
  SE = 層の重みで混ぜた分子ごとの差の SD と σ_T4 の二乗和 ÷ √124。σ_T4 は 2 回 (別の Web の run どうし、手元の差には GPU の揺れが無い)
  τ = 'main' の式 (τ0 0.01・ρ の幅・C2 の SE) を主に、τ_pair 0.005 を記述に。帯 = 中心 ± √((1.96·SE)² + τ²)
C1 は §7.3 の 2 通り: (A) MM2-A 型 (mm2a_0〜2) / (B) jnp_c1 型 (参照の数が多い np 型)。主の帯は 2 つの帯の和 (下は B、上は A の端)
出力: experiments/evidence/p130-rule/band.json"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_band as B  # noqa: E402

PR = '/path/to/enveda/data/processed'
OUT = os.path.join(ROOT, 'experiments/evidence/p130-rule/band.json')
LB_OPP = 0.372
C2B = ['e180_400', 'rest_0', 'rest_1', 'rest_2']


def main():
    assert not os.path.exists(OUT), f'{OUT} は書き済み (上書きしない)'
    S = pd.read_parquet(os.path.join(PR, 'p130/s1b/per_mol9.parquet'))
    S['d'] = S.dJEg - S.dEg
    c2a, c2b = S.d[S.lane == 'mb32'].values, S.d[S.lane.isin(C2B)].values
    assert len(c2a) == 32 and len(c2b) == 1572
    C1 = dict(A_mm2a=S.d[S.lane.str.startswith('mm2a')].values, B_jnp_c1=S.d[S.lane == 'jnp_c1'].values)
    res = dict(prop='PROP-130', stage='submission-p130-rule', pair='LB(δ_J+守り θ 1.890) − LB(δ+守り θ 1.954 = submission-p128g-lb 0.372)',
               lb_opp=LB_OPP, fixed=dict(w=B.W, rho=B.RHO, rho_range=[B.RHO_LO, B.RHO_HI], sigma_T4=B.SIG, sigma_T4_times=2,
                                         tau0=B.TAU0, tau_pair=B.TAU_PAIR, n_lb=B.N), by={})
    for k, c1 in C1.items():
        lay = dict(C1=c1, C2a=c2a, C2b=c2b)
        d3 = 0.2 * c1.mean() + 0.3 * c2a.mean() + 0.3 * c2b.mean()
        b = B.band(lay, dict(C1=float(c1.mean()), C2a=float(c2a.mean()), C2b=float(c2b.mean())), d3, 2 * B.SIG ** 2, 'main')
        b['lb'] = [LB_OPP + b['delta'][0], LB_OPP + b['delta'][1]]
        b['delta_tau_pair'] = [b['center'] - np.sqrt((1.96 * b['se']) ** 2 + B.TAU_PAIR ** 2), b['center'] + np.sqrt((1.96 * b['se']) ** 2 + B.TAU_PAIR ** 2)]
        b['n'] = dict(C1=len(c1), C2a=len(c2a), C2b=len(c2b))
        res['by'][k] = b
    a, bb = res['by']['A_mm2a'], res['by']['B_jnp_c1']
    lo, hi = min(a['delta'][0], bb['delta'][0]), max(a['delta'][1], bb['delta'][1])
    res['main'] = dict(center_range=[bb['center'], a['center']], center_rho_range=[min(bb['center_rho_range']), max(a['center_rho_range'])],
                       band_delta=[lo, hi], band_lb=[LB_OPP + lo, LB_OPP + hi],
                       reading='LB の差が帯の内なら「予期せぬ無し」(2 通りの C1 は見分けられない)。帯の外は予期せぬとして記録し原因を調べる (腕・判定は変えない)')
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(main=res['main'], A=dict((k, a[k]) for k in ('center', 'se', 'tau', 'half_width', 'delta', 'lb')),
                          B=dict((k, bb[k]) for k in ('center', 'se', 'tau', 'half_width', 'delta', 'lb'))), ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
