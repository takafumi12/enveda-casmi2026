"""ZPOPW の併記を既存の LB の対に当てる (評価プロトコル §4.0.4、zpopw-weights)。重みは固定の表 (casmi.zpopw.SHA_W) のまま、値を見て選び直さない。

  1. 試作の数え直し: zero-base-2026-11-13 §2.3 の C2a・C2b の水準 (正解の pop が有る分子の中、δ+守り・C だけ) を固定の表で再現 (assert)
  2. LB の対 5 つ (分子ごとの RR が残っている物): 重みなしの点が登録の手元の値 (band の D3_tt_raw / 判定の evidence) と一致することを assert し、
     D_EV1^w・層・LB の帯の中心の換算 (登録と同じ ρ × D) を並べる
出力: experiments/evidence/zpopw/lb_pairs.json (集計だけ、分子 id を含めない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/zpopw/lb_pairs.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import zpopw as ZP  # noqa: E402

PR = os.path.join(ZP.DATA, 'processed')
EVI = os.path.join(ROOT, 'experiments/evidence')
OUT = os.path.join(EVI, 'zpopw/lb_pairs.json')


def ev(p):
    return json.load(open(os.path.join(EVI, p)))


def band_main(p, key=None):
    b = ev(p)
    m = b['bands'][key]['main'] if key else b['main']
    return dict(D=m['D3_tt_raw'], parts=m['parts'], rho=m['rho'], center=m['center'], band=m['delta'])


# (名前, 分子ごとの表, 腕, 相手, LB の Δ (観測), 登録の帯, 重みなしの読み (s の借り先))
PAIRS = [
    ('PROP-133 D_r3+守り − A′+守り', 'p135/lb/c0/ev1_agg.parquet', 'D_r3+g', 'A_prime+g', 0.362 - 0.370,
     'submission-p133-lb', band_main('submission-p133-rule/band.json'), None),
    ('PROP-135 C_a+守り − A′+守り', 'p135/lb/c0/ev1_agg.parquet', 'C_a+g', 'A_prime+g', 0.361 - 0.370,
     'submission-p135-lb', band_main('submission-p135-rule/band.json', 'A_prime'), None),
    ('PROP-137 NP_full+守り − A′+守り', 'p137/lb/ev1_mix.parquet', 'NP+g', 'A_prime+g', 0.377 - 0.370,
     'submission-p137-lb', band_main('submission-p137-rule/band.json', 'A_prime'), None),
    ('PROP-136 δ_R(NPf)+守り − NP_full+守り (手元は S3-4 の NPX@R+守り − NPX+守り)', 'p136/s3_4/ev1_s3_4.parquet', 'R', 'base', 0.401 - 0.377,
     'submission-p136d-lb', band_main('p136-s3/fc_s3_4.json', 'main'), ('p136-s3/s3_4.json', 'main')),
    ('PROP-143 δ_R(族 Q)+守り − δ_R+守り (帯の材料 old8 = Rfz8 − R8)', 'p143/s1/ev1_s1.parquet', 'Rfz8', 'R8', 0.384 - 0.401,
     'submission-p143-lb', None, ('p143-s1/s1.json', 'old8')),
]


def zero_base_check(T):
    """§2.3 の表 (正解の pop が有る分子の中の重みつきの平均) を固定の表で再現"""
    L = pd.read_parquet(os.path.join(PR, 'p136/s3_e1alone/ev1_e1alone.parquet')).set_index('molecule_id')
    L = L.join(T[['w', 'kind']])
    want = {('C2a', 'R'): (0.612, 0.669), ('C2a', 'R_off'): (0.521, 0.620), ('C2a', 'e1rr_R'): (0.705, 0.699),
            ('C2b', 'R'): (0.580, 0.602), ('C2b', 'R_off'): (0.611, 0.630)}
    got = {}
    for (c, col), (r0, r1) in want.items():
        d = L[(L.layer == c) & (L.kind == 'reweighted')]
        g0, g1 = float(d[col].mean()), float(np.average(d[col], weights=d.w))
        assert round(g0, 3) == r0 and round(g1, 3) == r1, (c, col, g0, g1, r0, r1)
        got[f'{c}|{col}'] = dict(ev1=round(g0, 4), reweighted=round(g1, 4))
    return got


def main():
    T = ZP.load_w()
    rep = dict(id='zpopw-weights', sha_w=ZP.SHA_W, note='併記 (§4.0.4)。判定・tie の線・LB へ進める門は D_EV1 のまま。重みは固定の表 (値を見て選び直していない)',
               zero_base_check=zero_base_check(T), pairs=[])
    for name, path, a, b, lb_d, lb_id, band, src in PAIRS:
        X = pd.read_parquet(os.path.join(PR, path))
        assert len(X) == ZP.N_EV1 and X.molecule_id.is_unique
        ex = None
        if src:
            ex = ev(src[0])[src[1]]
        R = ZP.contrast(X, a, b, extra_from=ex)
        D, Dw = R['D_EV1'], R['D_EV1w']
        reg = dict(D=ex['D_EV1x']['pt'], parts={c: ex[c]['pt'] for c in ZP.LAY}) if band is None else band
        if band:
            rho, center = band['rho'], band['center']
        else:                                                                   # PROP-143: 帯は ledger submission-p143-rule の H_loc (ρ 0.35・中心 0.0031)
            H = next(json.loads(l) for l in open(os.path.join(ROOT, 'experiments/ledger.jsonl')) if '"submission-p143-rule"' in l)['metric']['H_loc']
            rho, center = H['rho'], H['center']
            assert abs(rho * D['pt'] - center) < 1e-4, (rho * D['pt'], center)
        tol = 6e-6 if band is None else 1e-9                                    # evidence の丸め 5 桁 / band は全桁
        assert abs(D['pt'] - reg['D']) < tol, (name, D['pt'], reg['D'])
        for c in ZP.LAY:
            assert abs(R['cells'][c]['raw']['pt'] - reg['parts'][c]) < tol, (name, c, R['cells'][c]['raw']['pt'], reg['parts'][c])
        if ex is not None:
            dk = 'D_EV1x'
            assert abs(D['se'] - ex[dk]['se']) < 2e-6 and abs(D['s'] - ex[dk]['s']) < 2e-6, (name, D['se'], ex[dk]['se'], D['s'], ex[dk]['s'])
        row = dict(pair=name, table=path, arm=a, opp=b, lb_ledger=lb_id, lb_delta=round(lb_d, 4), rho=rho,
                   center_registered=round(center, 5), center_w=round(rho * Dw['pt'], 5),
                   D_EV1=dict(pt=round(D['pt'], 5), lo_s=round(D['lo_s'], 5), hi_s=round(D['hi_s'], 5), se=round(D['se'], 6)),
                   D_EV1w=dict(pt=round(Dw['pt'], 5), lo_s=round(Dw['lo_s'], 5), hi_s=round(Dw['hi_s'], 5), se=round(Dw['se'], 6)),
                   Dw_minus_D={k: round(v, 5) for k, v in R['Dw_minus_D'].items()},
                   ratio_Dw_D=None if R['ratio_Dw_D'] is None else round(R['ratio_Dw_D'], 3),
                   cells={c: dict(raw=round(R['cells'][c]['raw']['pt'], 5), w=round(R['cells'][c]['w']['pt'], 5),
                                  se_raw=round(R['cells'][c]['raw']['se'], 5), se_w=round(R['cells'][c]['w']['se'], 5),
                                  ess=round(R['cells'][c]['ess'], 1), n=R['cells'][c]['n']) for c in ZP.LAY},
                   tau=R['tau'], identity=dict(D_matches_registered=True, se_matches=ex is not None))
        rep['pairs'].append(row)
        print(f"{name}\n   LB Δ {lb_d:+.3f} / 中心 {center:+.4f} → 重み直し {rho * Dw['pt']:+.4f} / {ZP.summary_line(R)}")
    # 並べ: LB − 中心 と LB − 中心^w
    for r in rep['pairs']:
        r['lb_minus_center'] = round(r['lb_delta'] - r['center_registered'], 4)
        r['lb_minus_center_w'] = round(r['lb_delta'] - r['center_w'], 4)
    rep['summary'] = dict(mean_lb_minus_center=round(float(np.mean([r['lb_minus_center'] for r in rep['pairs']])), 4),
                          mean_lb_minus_center_w=round(float(np.mean([r['lb_minus_center_w'] for r in rep['pairs']])), 4),
                          note='記述。LB は実効 1 回ずつ (n 124、SE ≈ 0.01〜0.015) で、5 対は相手を共有する (A′+守り 3 本) ので独立でない')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(rep['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
