"""PROP-129 submission-p129d-lb: 段 4 の D+守り の LB を submission-p129d-rule の帯 (band.json、LB の前に固定) に照らす (.venv、数秒)。
主の帯 = vs_Cg (相手 δ_J+守り 0.369、submission-p130-lb)、副 = vs_Ag (相手 δ+守り 0.372)。p129_lb.py の型。
入力: data/processed/p129/lb_d/lb_58072005.csv・logs_d/lb_wait.log (git 外)、experiments/evidence/submission-p129d-rule/band.json
出力: experiments/evidence/submission-p129d-lb/lb.json
usage: .venv/bin/python scripts/p129d_lb.py
"""
import csv, json, os, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
REF = '58072005'
LB_DESC = dict(lrg_p129=0.363, delta=0.361, v5=0.399, alpha_d=0.393)   # 束+守り (129 版 2)・δ・v5・α_d (ledger の LB、記述)
N_PUB = 124
EV = os.path.join(ROOT, 'experiments/evidence/submission-p129d-lb')


def read_band(b, lb):
    p = b['lb_partner']
    d = round(lb - p, 4)
    rng = [round(lb - 0.0005 - (p + 0.0005), 4), round(lb + 0.0005 - (p - 0.0005), 4)]
    c, hw = b['center'], b['half_width']
    sd = hw / 1.96
    cd = round(b['rho'] * b['desc_nb_full_D3_tt_prime'], 4)
    return dict(partner_lb=p, delta=d, range_rounding=rng, band_lb=b['lb'], band_delta=b['delta'], center=c, lb_center=round(b['lb_center'], 4),
                in_band=bool(b['lb'][0] <= lb <= b['lb'][1]), in_band_all_rounding=bool(b['delta'][0] <= rng[0] and rng[1] <= b['delta'][1]),
                miss_vs_center=round(d - c, 4), miss_mol=round((d - c) * N_PUB, 2), z_band_style=round((d - c) / sd, 2),
                dist_to_band_low_mol=round((lb - b['lb'][0]) * N_PUB, 2),
                direct=dict(nb_full_D3_tt_prime=b['desc_nb_full_D3_tt_prime'], center_if_direct=cd, miss_vs_direct_center=round(d - cd, 4),
                            z_vs_direct=round((d - cd) / sd, 2), note='帯の中心は守りの効きの差を読む半分で取る (rule.json band の式)。全分子の直の差 (NB の list) で置いた中心は記述'))


def main():
    row = list(csv.reader(open(os.path.join(PR, f'p129/lb_d/lb_{REF}.csv'))))[0]
    assert row[0] == REF and 'COMPLETE' in row[4], row
    lb = float(row[5])
    bands = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p129d-rule/band.json')))['bands']
    sub_jst = datetime.strptime(row[2][:19], '%Y-%m-%d %H:%M:%S') + timedelta(hours=9)
    ts = [(l[:8], 'COMPLETE' in l) for l in open(os.path.join(PR, 'p129/logs_d/lb_wait.log')) if REF in l and re.match(r'\d\d:\d\d:\d\d ', l)]
    day = sub_jst.date()
    tt = [(datetime.combine(day, datetime.strptime(t, '%H:%M:%S').time()), ok) for t, ok in ts]
    tt = [(t + timedelta(days=1) if t < sub_jst else t, ok) for t, ok in tt]
    last_p = max(t for t, ok in tt if not ok); done = min(t for t, ok in tt if ok)
    el = [round((last_p - sub_jst).total_seconds() / 3600, 2), round((done - sub_jst).total_seconds() / 3600, 2)]
    main_b, sub_b = read_band(bands['vs_Cg'], lb), read_band(bands['vs_Ag'], lb)
    res = dict(ref=REF, date_utc=row[2], description=row[3], status=row[4], lb=lb,
               arm='D+守り (deltaLR_J、160 列・lambdarank・木 201・8 seed、J の問い 3,035、θ 0.8507)', kernel='kanekotakafumi/casmi26-p129d-src', version=2,
               ledger_id='submission-p129d-lb', main=dict(name='vs δ_J+守り (p130g)', **main_b), sub=dict(name='vs δ+守り (p128g)', **sub_b),
               desc={k: dict(lb_ref=v, delta=round(lb - v, 4)) for k, v in LB_DESC.items()},
               hidden_complete=True, hidden_elapsed=dict(submitted_jst=sub_jst.isoformat(), last_pending_jst=last_p.isoformat(), complete_seen_jst=done.isoformat(),
                                                         elapsed_h=el, note='提出から COMPLETE までの窓 (poll 15 分)。待ち行列と採点を含むので hidden の実行時間の上界'),
               U1=False, U2=False, U3=not main_b['in_band'], U5='判定できない (hidden の出力は外から見えない)')
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'lb.json'), 'w'), indent=1, ensure_ascii=False)
    for k in ('main', 'sub'):
        print('[p129d lb]', k, json.dumps({kk: res[k][kk] for kk in ('partner_lb', 'delta', 'range_rounding', 'band_lb', 'in_band', 'in_band_all_rounding',
                                                                     'miss_vs_center', 'miss_mol', 'z_band_style', 'dist_to_band_low_mol')}),
              json.dumps(res[k]['direct']), flush=True)
    print('[p129d lb] desc', json.dumps(res['desc']), 'hidden', el, flush=True)


if __name__ == '__main__':
    main()
