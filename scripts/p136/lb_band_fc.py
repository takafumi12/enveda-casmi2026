"""PROP-136 段 3 の LB の見込みの登録し直し (23 人目、S3-4 の外れを受けて。[[reregister-forecast-between-stages]]・[[smoke-mismatch-must-update-forecast]])。
式は scripts/p137/lb_band.py の band_of (= scripts/p128_band.py の band(..., 'main')) をそのまま使う。
  対 = LB(δ_R(NPf)+守り、casmi26-p136d-src) − LB(NP_full+守り、casmi26-p137-src v2、LB 0.377)
  材料 = S3-4 の交差の表 (全分子で NPX@R+守り − 137 の NPX+守り、割り 5 通りの平均、規則の θ、data/processed/p136/s3_4/ev1_s3_4.parquet)
  併記 = 守りなし (R_off − base_off)・θ をそろえた変種 (R_aligned − base)
--stage fc → experiments/evidence/p136-s3/fc_s3_4.json (上書きしてよい見込み。LB の前の固定は smoke の後に submission-p136d-rule で別に)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p136/lb_band_fc.py --stage fc
"""
import argparse, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, 'scripts/p137'), os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lb_band as LB7  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EVR = os.path.join(ROOT, 'experiments/evidence')
LB_NPF = 0.377
OUT = os.path.join(EVR, 'p136-s3/fc_s3_4.json')


def main():
    p = os.path.join(PR, 'p136/s3_4/ev1_s3_4.parquet')
    S = pd.read_parquet(p)
    assert len(S) == 1571 and set(S.layer) == {'C1', 'C2a', 'C2b'}, (len(S), set(S.layer))
    S34 = json.load(open(os.path.join(EVR, 'p136-s3/s3_4.json')))
    res = dict(prop='PROP-136', id='p136-rule-fc-s34', stage='S3-4 の後の LB の見込み (fc)', material_path=os.path.relpath(p, ROOT),
               material_sha=LB7.sha(p), partner=dict(kernel='casmi26-p137-src v2', arm='NP_full+守り', lb=LB_NPF),
               fixed=dict(w=LB7.B.W, rho=LB7.B.RHO, rho_range=[LB7.B.RHO_LO, LB7.B.RHO_HI], sigma_T4=LB7.B.SIG, tau0=LB7.B.TAU0, n_lb=LB7.B.N),
               local_main_D_EV1x=S34['main']['D_EV1x'], bands={})
    for nm, (a, b) in dict(main=('R', 'base'), off=('R_off', 'base_off'), aligned=('R_aligned', 'base')).items():
        d = (S[a] - S[b]).values
        assert np.isfinite(d).all() and (np.abs(d) > 1e-12).any(), (nm, '差が全部 0 か NaN')
        bo = LB7.band_of(S, d)
        bo['pair'] = 'LB(δ_R(NPf)+守り) − LB(NP_full+守り、casmi26-p137-src v2)'
        bm = bo['main']
        bo['lb_abs'] = [LB_NPF + bm['delta'][0], LB_NPF + bm['delta'][1]]
        bo['detect'] = LB7.detect_table(bm)
        res['bands'][nm] = bo
    b = res['bands']['main']['main']
    res['reading'] = ('主 = bands.main.main (規則の θ)。中心 = ρ × D3_tt (層の重み C1 0.2・C2a 0.3・C2b 0.3)。帯 = 中心 ± √((1.96 SE)² + τ²)。'
                      '正典 §4.2 の LB へ進める門には使わない (見込みの登録、LB の読みは帯の内か外か)')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: dict(center=v['main']['center'], rho=v['main']['center_rho_range'], se=v['main']['se'], tau=v['main']['tau'],
                              delta=v['main']['delta'], lb_abs=v['lb_abs'], parts=v['parts'], detect=v['detect']['noise_only'])
                      for k, v in res['bands'].items()}, ensure_ascii=False, default=float, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['fc'])
    ap.parse_args(); main()
