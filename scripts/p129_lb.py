"""PROP-129 submission-p129-lb: LB を submission-p129-rule の帯 (band.json、LB の前に固定) に照らす (.venv、数秒)。
入力: data/processed/p129/lb/lb_58045904.csv・logs/lb_wait.log (git 外)、experiments/evidence/submission-p129-rule/band.json、p129-s1b/s1b.json (記述)
出力: experiments/evidence/submission-p129-lb/lb.json
usage: .venv/bin/python scripts/p129_lb.py
"""
import csv, json, os, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
REF = '58045904'
LB_PARTNER, LB_D, LB_V5, LB_AD = 0.372, 0.361, 0.399, 0.393   # δ+守り p128g・δ p128d・v5・α_d (ledger の LB)
N_PUB = 124
EV = os.path.join(ROOT, 'experiments/evidence/submission-p129-lb')


def main():
    row = list(csv.reader(open(os.path.join(PR, f'p129/lb/lb_{REF}.csv'))))[0]
    assert row[0] == REF and 'COMPLETE' in row[4], row
    lb = float(row[5])
    band = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p129-rule/band.json')))['band']
    s1b = json.load(open(os.path.join(ROOT, 'experiments/evidence/p129-s1b/s1b.json')))
    d = round(lb - LB_PARTNER, 4)
    rng = [round(lb - 0.0005 - (LB_PARTNER + 0.0005), 4), round(lb + 0.0005 - (LB_PARTNER - 0.0005), 4)]
    c, hw, rho = band['center'], band['half_width'], 0.35
    sd = hw / 1.96
    # hidden の経過 (提出 UTC → JST、最後の PENDING・COMPLETE を見た時刻)
    sub_jst = datetime.strptime(row[2][:19], '%Y-%m-%d %H:%M:%S') + timedelta(hours=9)
    ts = [(l[:8], 'COMPLETE' in l) for l in open(os.path.join(PR, 'p129/logs/lb_wait.log')) if REF in l and re.match(r'\d\d:\d\d:\d\d ', l)]
    day = sub_jst.date()
    tt = [(datetime.combine(day, datetime.strptime(t, '%H:%M:%S').time()), ok) for t, ok in ts]
    last_p = max(t for t, ok in tt if not ok); done = min(t for t, ok in tt if ok)
    el = [round((last_p - sub_jst).total_seconds() / 3600, 2), round((done - sub_jst).total_seconds() / 3600, 2)]
    dd = s1b['d3tt']
    res = dict(ref=REF, date_utc=row[2], description=row[3], status=row[4], lb=lb, arm='束+守り (deltaLR、160 列・lambdarank・木 175・8 seed、θ 1.8128)',
               kernel='kanekotakafumi/casmi26-p129-src', version=2, ledger_id='submission-p129-lb', partner=dict(name='δ+守り p128g', lb=LB_PARTNER),
               delta=d, range_rounding=rng, band_lb=band['lb'], band_delta=band['delta'], center=c, lb_center=round(LB_PARTNER + c, 4),
               in_band=bool(band['lb'][0] <= lb <= band['lb'][1]), in_band_all_rounding=bool(band['delta'][0] <= rng[0] and rng[1] <= band['delta'][1]),
               miss_vs_center=round(d - c, 4), miss_mol=round((d - c) * N_PUB, 2), z_band_style=round((d - c) / sd, 2),
               dist_to_band_low_mol=round((lb - band['lb'][0]) * N_PUB, 2),
               direct=dict(D3_tt_LRg_minus_Dg=dd['LRg-Dg']['D3_tt'], center_if_direct=round(rho * dd['LRg-Dg']['D3_tt'], 4),
                           miss_vs_direct_center=round(d - rho * dd['LRg-Dg']['D3_tt'], 4), z_vs_direct=round((d - rho * dd['LRg-Dg']['D3_tt']) / sd, 2),
                           note='帯の中心は守りの効きの差を読む半分で取る (rule.json band の式)。全分子の直の差 (同じ list) は D3_tt −0.0044 で符号が逆。記述'),
               desc_vs_delta=dict(lb_ref=LB_D, delta=round(lb - LB_D, 4)), desc_vs_alpha_d=dict(lb_ref=LB_AD, delta=round(lb - LB_AD, 4)),
               desc_vs_v5=dict(lb_ref=LB_V5, delta=round(lb - LB_V5, 4), local_D3_tt=dd['LRg-v5']['D3_tt'], center_rho=round(rho * dd['LRg-v5']['D3_tt'], 4),
                               miss_vs_center=round(lb - LB_V5 - rho * dd['LRg-v5']['D3_tt'], 4)),
               hidden_complete=True, hidden_elapsed=dict(submitted_jst=sub_jst.isoformat(), last_pending_jst=last_p.isoformat(), complete_seen_jst=done.isoformat(),
                                                         elapsed_h=el, note='提出から COMPLETE までの窓 (poll 15 分)。待ち行列と採点を含むので hidden の実行時間の上界'),
               U1=False, U2=False, U3=not bool(band['lb'][0] <= lb <= band['lb'][1]), U5='判定できない (hidden の出力は外から見えない)')
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'lb.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p129 lb]', json.dumps({k: res[k] for k in ('lb', 'delta', 'range_rounding', 'band_lb', 'in_band', 'in_band_all_rounding', 'miss_vs_center', 'miss_mol', 'z_band_style')}),
          json.dumps(res['direct']['z_vs_direct']), json.dumps(res['desc_vs_v5']), json.dumps(res['hidden_elapsed']['elapsed_h']), flush=True)


if __name__ == '__main__':
    main()
