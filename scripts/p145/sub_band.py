"""PROP-145 の LB の帯の材料 (submission-p145-rule に LB の前に登録する値)。対 = LB(off+守り、casmi26-p145-src) − LB(PROP-143 の版 A、casmi26-p143-src)。
式は scripts/p137/lb_band.py の band_of・detect_table (PROP-143 の s0a_band.py と同じ) を、EV1 の分子ごとの差
d = off+守り − R-fz+守り (交差 10 本の平均、θ は腕ごとに 8 seed の OOF で選び直し = p145-s1 の主と同じ、scripts/p145/s1.py の ev1_arr) に掛ける。
SE は動く分子 (|d| > 1e-9) の差から band_of が作る。H1 (手元が移る) の中心 = ρ × D3_tt。H2 の値は p145-s1 の s1.json から写して並べる (再計算しない)。
出力: experiments/evidence/p145-smoke/lb_band.json (分子ごとの表は書かない)
usage: PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p145/sub_band.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s1  # noqa: E402  (P136XR_VAR=R-fz で fit_xr を先に読む)
import numpy as np  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137'))
import lb_band as LB7  # noqa: E402

FX, S2, G0 = s1.FX, s1.S2, s1.G0
OUT = os.path.join(ROOT, 'experiments/evidence/p145-smoke/lb_band.json')
OFF = os.path.join(s1.OUT, 'off')


def main():
    S2.set_partner(s1.G.E1W_R)
    thb, tho = s1.thetas(s1.ARMS['fz']), s1.thetas(OFF)
    S2.set_partner(s1.G.E1W_R)
    b, _, _ = s1.ev1_arr(s1.ARMS['fz'], {k: v['theta_value'] for k, v in thb.items()})
    o, _, _ = s1.ev1_arr(OFF, {k: v['theta_value'] for k, v in tho.items()})
    E, ke, mk = FX.frame()
    S = E[['molecule_id', 'layer', 'source']].reset_index(drop=True)
    assert len(S) == 1571
    res = dict(prop='PROP-145', id='p145-smoke', stage='LB の帯の材料 (submission-p145-rule の前)', pair='LB(casmi26-p145-src) − LB(casmi26-p143-src 版 A)',
               fixed=dict(w=LB7.B.W, rho=LB7.B.RHO, rho_range=[LB7.B.RHO_LO, LB7.B.RHO_HI], sigma_T4=LB7.B.SIG, tau0=LB7.B.TAU0, n_lb=LB7.B.N),
               theta_sel=dict(base={k: v['theta_sel'] for k, v in thb.items()}, off={k: v['theta_sel'] for k, v in tho.items()}), bands={})
    for nm in ('on', 'off'):
        d = o[nm] - b[nm]
        assert np.isfinite(d).all() and (np.abs(d) > 1e-12).any(), (nm, '差が全部 0 か NaN')
        bo = LB7.band_of(S, d)
        bo['moved_frac'] = float((np.abs(d) > 1e-9).mean())
        bo['moved_frac_by_layer'] = {c: float((np.abs(d[S.layer.values == c]) > 1e-9).mean()) for c in ('C1', 'C2a', 'C2b')}
        bo['detect'] = LB7.detect_table(bo['main'])
        res['bands'][nm] = bo
    sj = json.load(open(os.path.join(ROOT, 'experiments/evidence/p145-s1/s1.json')))
    res['s1_ref'] = dict(note='p145-s1 の主・H2 の値 (s1.json、§6.2)。H2 の定義 (rule.homework.h2_relative) は e180 で上振れ (§6.2)', keys=sorted(sj)[:40])
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    m = res['bands']['on']['main']
    print(json.dumps(dict(parts=res['bands']['on']['parts'], D3=res['bands']['on']['D3_tt'], center=m['center'], se=m['se'], tau=m['tau'],
                          delta=m['delta'], moved=res['bands']['on']['moved_frac'], theta=res['theta_sel']), ensure_ascii=False, default=float, indent=1))


if __name__ == '__main__':
    main()
