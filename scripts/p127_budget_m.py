"""PROP-127 smoke の予算・M・上限で止まった分子 (PROP-125 の線、p125_agg.py と同じ式・同じ t4 比、.venv、CPU 数秒、読むだけ)。
p127 の NB は PROP-125 の C の cell をそのまま含むので、各 lane の p125_health.json (同じ run) を読む。C127 の cell の秒は p127_health.json。
  予算: e180_400 の (本体 + 足し) の経過比 × T4 比 ≤ 0.5 (PROP-125 rules.json smoke.budget)。本体の比・jnp_c1 (400 分子換算) は記述
  M   : PROP-125 の新しい cell の増え (mem_gb.peak − before) ≤ 6 GB かつ peak ≤ 24 GB
出力: experiments/evidence/p127-smoke/budget_m.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p127_budget_m.py
"""
import json, os
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
SM = PR / 'p127/smoke'
EV = WT / 'experiments/evidence'
LANES6 = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
N_HID = 400


def main():
    te = json.load(open(EV / 'p125-c0/time/t_est.json'))
    t4 = te['t4_ratio']
    lanes = {}
    for L in LANES6:
        W = SM / L / 'kroot/kaggle/working'
        h = json.load(open(W / 'p125_health.json'))
        h7 = json.load(open(W / 'p127_health.json'))
        n = int(h['n_te']); sc = N_HID / n
        a = h['add']
        lanes[L] = dict(n_mol=n, budget_body=h['sim_ratio'],
                        budget_with_add_t4={k: v * t4[k] for k, v in h['sim_ratio_with_add'].items()},
                        budget_with_add_t4_400={k: v * t4[k] * sc for k, v in h['sim_ratio_with_add'].items()},
                        mem_gb=h['mem_gb'], mem_inc_gb=round(h['mem_gb']['peak'] - h['mem_gb']['before'], 2),
                        capped_n=a['capped_n'], fallback=h['fallback'], secs_c125=h['secs_c'], secs_c127=h7['secs_c127'])
    e = lanes['e180_400']
    out = dict(prop='PROP-127', stage='p127-smoke 予算・M (PROP-125 の線)', t4_ratio=t4, lanes=lanes)
    out['budget'] = dict(e180_400_with_add_t4=e['budget_with_add_t4'], line=0.5, pass_=all(v <= 0.5 for v in e['budget_with_add_t4'].values()),
                         body_ratio_max={L: max(v['budget_body'].values()) for L, v in lanes.items()},
                         jnp_c1_with_add_t4_400=lanes['jnp_c1']['budget_with_add_t4_400'])
    out['M'] = dict(per_lane={L: dict(inc=v['mem_inc_gb'], peak=v['mem_gb']['peak']) for L, v in lanes.items()}, line_inc=6, line_peak=24,
                    pass_=all(v['mem_inc_gb'] <= 6 and v['mem_gb']['peak'] <= 24 for v in lanes.values()))
    out['capped'] = dict(n={L: v['capped_n'] for L, v in lanes.items()}, pass_=all(v['capped_n'] == 0 for v in lanes.values()))
    os.makedirs(EV / 'p127-smoke', exist_ok=True)
    json.dump(out, open(EV / 'p127-smoke/budget_m.json', 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p127 budget_m]', json.dumps(dict(budget=out['budget'], M=out['M'], capped=out['capped']), ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
