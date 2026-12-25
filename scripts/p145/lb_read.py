"""PROP-145 の LB の読み (submission-p145-lb、記述)。値の前の帯 (submission-p145-rule・lb_band.json) で観測の差を照らし、
H1・旧 H2・H2'・知名度の重み直し (ZPOPW) の中心との距離と尤度の比 (sd = √(SE² + τ²) をそろえる) を並べる。
材料: experiments/evidence/p145-smoke/lb_band.json・p145-lb/zpopw_*.json (main の scripts/zpopw.py の出力)・p145-lb/mm2a_nb_pair.json
出力: experiments/evidence/p145-lb/lb.json
起動: scripts/run_limited.sh --cores 1 (venv の python) scripts/p145/lb_read.py
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
EVI = os.path.join(ROOT, 'experiments/evidence')
OUT = os.path.join(EVI, 'p145-lb/lb.json')
LB = dict(p145=0.393, p143=0.384, d136=0.401)
N_PUB = 124


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def main():
    B = json.load(open(os.path.join(EVI, 'p145-smoke/lb_band.json')))['bands']['on']['main']
    Z = {k: json.load(open(os.path.join(EVI, f'p145-lb/zpopw_{k}.json'))) for k in ('rfz_g', 'rfz_n', 'r_g', 'r_n')}
    M = json.load(open(os.path.join(EVI, 'p145-lb/mm2a_nb_pair.json')))
    rho, se, tau = B['rho'], B['se'], B['tau']
    sd = math.sqrt(se ** 2 + tau ** 2)
    d = round(LB['p145'] - LB['p143'], 3)
    rng = [round(d - 0.001, 3), round(d + 0.001, 3)]                    # 2 つの LB の表示の丸め (各 ±0.0005)
    centers = dict(H1=B['center'], H2_old=-0.0026, H2_prime=0.0026, ZPOPW=rho * Z['rfz_g']['D_EV1w']['pt'])
    z1 = (d - centers['H1']) / sd
    rd = {}
    for k, c in centers.items():
        z = (d - c) / sd
        rd[k] = dict(center=round(c, 5), z=round(z, 3), p_ge_obs=round(1 - phi(z), 3),
                     lik_rel_H1=round(math.exp(-(z ** 2 - z1 ** 2) / 2), 3))
    lo, hi = B['delta']
    res = dict(prop='PROP-145', id='submission-p145-lb', pair='LB(casmi26-p145-src) − LB(casmi26-p143-src 版 A)', lb=LB,
               delta=d, delta_rounding_range=rng, molecule_equiv_public=round(d * N_PUB, 2),
               band=dict(delta=[round(lo, 4), round(hi, 4)], center=round(B['center'], 5), se=round(se, 5), tau=round(tau, 5), sd=round(sd, 5)),
               in_band=bool(lo <= d <= hi), in_band_all_rounding=bool(lo <= rng[0] and rng[1] <= hi),
               pos_in_band=round((d - lo) / (hi - lo), 3), dist_to_upper=round(hi - d, 4), dist_to_center=round(d - B['center'], 4),
               reading='inside (中心より上)', centers=rd,
               zpopw={k: dict(D_EV1=round(v['D_EV1']['pt'], 5), D_EV1w=round(v['D_EV1w']['pt'], 5),
                              D_EV1w_ci_s=[round(v['D_EV1w']['lo_s'], 5), round(v['D_EV1w']['hi_s'], 5)],
                              cells={c: [round(v['cells'][c]['raw']['pt'], 5), round(v['cells'][c]['w']['pt'], 5)] for c in ('C1', 'C2a', 'C2b')},
                              ratio_Dw_D=None if v['ratio_Dw_D'] is None else round(v['ratio_Dw_D'], 3), tau=v['tau'])
                     for k, v in Z.items()},
               zpopw_note='rfz = LB の対の手元 (off+守り − R-fz+守り、10 本・8 seed)、r = 今の本番の土台 δ_R の上の off (p145-pop-arms、4 seed)。'
                          '_g = 守りつき、_n = 守りなし。τ は器の既定 0.0011 (s1.json・arms.json の読みに se・s が無い)',
               vs_delta_R=dict(lb_delta=round(LB['p145'] - LB['d136'], 3), additive_from_pairs=round((LB['p143'] - LB['d136']) + d, 3),
                               note='p145 は 143 の土台 (R-fz) の上。δ_R (0.401) の上には載っていない'),
               mm2a_smoke={k: {x: v[x] for x in ('d', 'ci95', 'moved', 'up', 'down', 'lb')} | dict(jitter_sum_rr=v['upstream_jitter_mols']['sum_rr'], clean_d=v['clean_mols']['d'])
                           for k, v in M['pairs'].items()},
               mm2a_mrr=M['mrr'], mm2a_n=M['n_mol'])
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
