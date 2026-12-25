"""PROP-143 起案の段 (設計レビュー B1): LB の対 δ_R(族 O)+守り − δ_R+守り の帯と検出確率を今出す (段 2 の前でなく)。
式は scripts/p137/lb_band.py の band_of・detect_table (= p128_band の band(..., 'main')) をそのまま使う。
  材料 = 交差の表 (全分子で R-fz+守り − NPX@R+守り、相手 R_m、割り 5 通りの平均、規則の θ) を fit_xr の run_arms で作り直す
  2 つの仮説: H_loc (手元が移る、中心 = ρ × D3_tt) / H_fam (δ_R の LB の残差 +0.0265 のうち割合 f が族から来る、真の差 = −0.0265·f)
  検出確率 = 真の差が x のとき LB の観測 (sd = SE) が帯の下端を下回る確率
出力: experiments/evidence/p143-s0a/lb_band.json (見込みの下書き。LB の前の固定は段 2 で submission-p143-rule に別に)。分子ごとの表は書かない
usage: P136XR_VAR=R-fz PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p143/s0a_band.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
assert os.environ.get('P136XR_VAR') == 'R-fz' and os.environ.get('PYTHONHASHSEED') == '0'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402
import fit_xr as XR  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137')); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import lb_band as LB7  # noqa: E402
FX, S2 = XR.FX, XR.S2
OUT = os.path.join(ROOT, 'experiments/evidence/p143-s0a/lb_band.json')
LB_R = 0.401
RESID = 0.0265   # δ_R の LB の残差 (LB +0.024 − 帯の中心 −0.0025、submission-p136d-lb)


def main():
    E, ke, mk = FX.frame()
    S2.set_partner(XR.E1W_R)
    _, _, XB_f, _ = XR.run_arms(E, ke, os.path.join(XR.MAIN, 'processed/p136/fit_xr/R-fz/arms'))
    _, _, XB_r, _ = XR.run_arms(E, ke, os.path.join(XR.MAIN, 'processed/p136/fit_xr/R/arms'))
    S = E[['molecule_id', 'layer', 'source']].reset_index(drop=True)
    assert len(S) == 1571
    FZ = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4_fam/fz.json')))
    res = dict(prop='PROP-143', id='p143-s0a', stage='起案の段 LB の帯の下書き (B1)', partner=dict(arm='δ_R+守り (casmi26-p136d-src 版 2)', lb=LB_R),
               fixed=dict(w=LB7.B.W, rho=LB7.B.RHO, rho_range=[LB7.B.RHO_LO, LB7.B.RHO_HI], sigma_T4=LB7.B.SIG, tau0=LB7.B.TAU0, n_lb=LB7.B.N), bands={})
    for nm, v in dict(main='on', off='off').items():
        d = (XB_f[v] - XB_r[v])
        assert np.isfinite(d).all() and (np.abs(d) > 1e-12).any(), (nm, '差が全部 0 か NaN')
        bo = LB7.band_of(S, d)
        bm = bo['main']
        bo['moved_frac'] = float((np.abs(d) > 1e-9).mean())
        bo['lb_abs'] = [LB_R + bm['delta'][0], LB_R + bm['delta'][1]]
        bo['detect'] = LB7.detect_table(bm)
        lo, se = bm['delta'][0], bm['se']
        bo['H_fam'] = {f'f={f}': dict(true=round(-RESID * f, 4), p_below_lower=round(float(norm.cdf((lo + RESID * f) / se)), 3))
                       for f in (0.3, 0.5, 1.0)}
        bo['p_below_lower_true_-0.024'] = round(float(norm.cdf((lo + 0.024) / se)), 3)
        res['bands'][nm] = bo
    # identity: 主の D_EV1^x 相当 (層の重み 0.2/0.3/0.3 の D3_tt でなく正典の D_EV1^x は fz.json)
    res['local_main_D_EV1x'] = -FZ['R_minus_v_on']['D_EV1x']['pt']
    res['reading'] = ('H_loc: 中心 = ρ × D3_tt、帯 = 中心 ± √((1.96 SE)² + τ²)。H_fam: 真の差 = −0.0265·f。'
                      'p_below_lower = その真の差で LB の観測が H_loc の帯の下端を下回る確率 (= LB で H_fam を見分けられる確率)')
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    b = res['bands']['main']
    print(json.dumps(dict(parts=b['parts'], D3=b['D3_tt'], center=b['main']['center'], se=b['main']['se'], tau=b['main']['tau'],
                          delta=b['main']['delta'], moved=b['moved_frac'], H_fam=b['H_fam'], p24=b['p_below_lower_true_-0.024']),
                     ensure_ascii=False, default=float, indent=1))


if __name__ == '__main__':
    main()
