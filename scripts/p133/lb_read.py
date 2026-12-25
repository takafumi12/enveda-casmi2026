"""PROP-133 submission-p133-lb: LB 2 本 (D_r3+守り・A′+守り) を LB の前に固定した帯 (submission-p133-rule) で読む。
入力: experiments/evidence/submission-p133-rule/band.json、LB の値 (Kaggle の提出一覧の 3 桁、data/processed/p133/logs/lb_{d,a}.log の終端の行)
出力: experiments/evidence/submission-p133-lb/lb.json (数だけ)
usage: .venv/bin/python scripts/p133/lb_read.py
"""
import json, math, re
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
P = (WT / 'data').resolve() / 'processed/p133'
EV = WT / 'experiments/evidence/submission-p133-lb'


def lb_from_log(p, ref):
    last = [l for l in open(p) if ref in l and 'COMPLETE' in l]
    assert last, (p, 'COMPLETE の行が無い')
    m = re.search(r'COMPLETE\s+([0-9.]+)', last[-1])
    assert m, last[-1]
    return float(m.group(1))


def main():
    band = json.load(open(WT / 'experiments/evidence/submission-p133-rule/band.json'))['main']
    d = lb_from_log(P / 'logs/lb_d.log', '58178081')
    a = lb_from_log(P / 'logs/lb_a.log', '58180873')
    delta = round(d - a, 6)
    rng = [round(d - a - 0.001, 6), round(d - a + 0.001, 6)]   # 3 桁の丸め (各 ±0.0005)
    lo, hi = band['delta']
    s = math.hypot(band['se'], band['tau'])
    out = {
        'prop': 'PROP-133', 'stage': 'submission-p133-lb',
        'arms': {'d': {'arm': 'D_r3+guard', 'kernel': 'casmi26-p133d-src', 'version': 3, 'ref': 58178081, 'lb': d, 'theta': 1.9388000071367213},
                 'a': {'arm': 'A_prime+guard', 'kernel': 'casmi26-p133a-src', 'version': 2, 'ref': 58180873, 'lb': a, 'theta': 2.0115132073416913}},
        'delta': delta, 'delta_rounding_range': rng,
        'band_delta': [lo, hi], 'center': band['center'], 'center_rho_range': band['center_rho_range'],
        'in_band': lo <= delta <= hi, 'in_band_all_rounding': lo <= rng[0] and rng[1] <= hi,
        'miss_vs_center': round(delta - band['center'], 6), 'z_se_tau': round((delta - band['center']) / s, 3),
        'molecule_equiv': round(delta * 124, 2),
        'p137_issue8': {'rule': '133 の LB の腕が較正用の腕より 0.02 以上低ければ p137 の期待の中心を上げる', 'lower_by_ge_0p02': delta <= -0.02},
        'desc_other_lb': {'delta_guard_p128g': 0.372, 'deltaJ_guard_p130g': 0.369, 'v5': 0.399,
                          'A_prime_guard_minus_delta_guard': round(a - 0.372, 6)},
    }
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / 'lb.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
