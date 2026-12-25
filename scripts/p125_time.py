"""PROP-125 段 1 の残り (司令 11-03 時間): smoke の前に T と GL/ICE の予算を jnp_c1 型 (np が多い) を上側に置いて見積もり直す (読むだけ、CPU 数秒)。
材料: α_d NB の nbrun (data/processed/p121/smoke/<lane>: run.json の秒・p121 の health の sim 秒・gl_out/ice_out の点の数)、
      v5 の nbrun (p112/smoke/<lane>/run.json の秒)、Web の比 (p121-web-check: k_cpu・T4 比)、足す行 (p125-c0/k/k125_check.json の setA_nb)。
式: α_d 部 = 4.5 h × (T_nb − T_A) / T_v5 (同じ lane) + T_A × (400 / n_mol) × k_cpu (PROP-121 の式を lane ごとに)
    足し (GPU) = 足す行 (400 分子に換算) ÷ その lane の α_d NB の 1 秒あたりの点 (平均、固定費込み = 上側) × T4 比
    frag の足し (CPU) = 足す行 (400 分子) ÷ e180_400 の c19 の秒で frag を全部とみた速さ (上側) × k_cpu
    C の特徴と推論 = 300 s × k_cpu (仮、smoke で実測に置き換える)
上側 (upper) = jnp_c1 型の α_d 部と GL/ICE の足し + 全 lane の最大の frag の足し (物理的には同時に起きない組、保守側)
出力: experiments/evidence/p125-c0/time/t_est.json
rest_* は v5 の nbrun が無いので比は e180_400 のものを借りる。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_time.py
"""
import json, math, os
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
EV = WT / 'experiments/evidence'
LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
HID_V5_H, N_HID, C_SECS = 4.5, 400, 300.0
BUDGET = dict(GL=4000.0, ICE=5400.0, GL2=1200.0)


def fin(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def main():
    wc = json.load(open(EV / 'p121-web-check/webcheck.json'))
    k_cpu = wc['W4']['k_cpu']; t4 = {k: wc['W5'][k]['t4_ratio'] for k in BUDGET}
    idt = json.load(open(EV / 'p121-smoke/identity.json'))
    kc = json.load(open(EV / 'p125-c0/k/k125_check.json'))
    e = json.load(open(PR / 'p121/smoke/e180_400/run.json'))
    c19 = [c['secs'] for c in e['cells'] if c['head'].startswith('# [PROP-042 置換')][0]
    # e180_400 の c19 の frag の行 = fraggap の分子 × 候補 (p060 の health の n_frag_gap × smoke の n_cand は 1 分子の例なので、FUSE の 40 本で上側)
    h60 = json.load(open(PR / 'p121/smoke/e180_400/kroot/kaggle/working/p060_health.json'))
    frag_rate = h60['n_frag_gap'] * 40 / c19
    out = dict(prop='PROP-125', stage='p125-c0 time (司令 11-03 時間)', k_cpu=k_cpu, t4_ratio=t4, frag_rate_local_rows_per_s=frag_rate,
               c_secs_local_assumed=C_SECS, lanes={})
    for L in LANES:
        h = idt['health'][L]; n = kc[L]['n_mol']; sc = N_HID / n
        T_nb, T_A = float(h['secs']), float(h['secs_A'])
        fv = PR / f'p112/smoke/{L}/run.json'
        T_v5 = float(json.load(open(fv))['secs']) if fv.is_file() else None   # rest_* は v5 の nbrun が無い → e180_400 の比を借りる
        W = PR / f'p121/smoke/{L}/kroot/kaggle/working'
        pts = {}
        for nm, f in (('GL', 'gl_work/gl_out.json'), ('ICE', 'ice_work/ice_out.json')):
            g = json.load(open(W / f)); pts[nm] = sum(1 for v in g.values() for x in (v or {}).values() if fin(x))
        rate = {k: pts[k] / h['sim_secs'][k] for k in pts}
        add = dict(GL=kc[L]['setA_nb']['gl_add_rows'] * sc, ICE=kc[L]['setA_nb']['ice_add_rows'] * sc, frag=kc[L]['setA_nb']['frag_target_rows'] * sc)
        ratio = (T_nb - T_A) / T_v5 if T_v5 else out['lanes']['e180_400']['ratio']
        alpha_h = HID_V5_H * ratio + T_A * sc * k_cpu / 3600
        add_s = dict(GL=add['GL'] / rate['GL'] * t4['GL'], ICE=add['ICE'] / rate['ICE'] * t4['ICE'], frag=add['frag'] / frag_rate * k_cpu, C=C_SECS * k_cpu)
        bud = {k: (h['sim_secs'][k] * sc + (add[k] / rate[k] if k in add else 0.0)) * t4[k] / BUDGET[k] for k in BUDGET}
        bud_add_only = {k: add[k] / rate[k] * t4[k] / BUDGET[k] for k in ('GL', 'ICE')}
        out['lanes'][L] = dict(n_mol=n, T_nb=T_nb, T_A=T_A, T_v5=T_v5, ratio=ratio, ratio_borrowed=T_v5 is None, alpha_h=round(alpha_h, 3),
                               pts=pts, rate_local=rate, add_rows_400=add, add_secs_t4=add_s, add_h=round(sum(add_s.values()) / 3600, 3),
                               T_h=round(alpha_h + sum(add_s.values()) / 3600, 3), budget_frac=bud, budget_frac_add_only=bud_add_only)
    J = out['lanes']['jnp_c1']
    fmax = max(v['add_secs_t4']['frag'] for v in out['lanes'].values())
    up = J['alpha_h'] + (J['add_secs_t4']['GL'] + J['add_secs_t4']['ICE'] + fmax + J['add_secs_t4']['C']) / 3600
    out['upper'] = dict(T_h=round(up, 3), note='jnp_c1 型の α_d 部 + GL/ICE の足し + 全 lane で最大の frag の足し + C', budget_frac=J['budget_frac'],
                        line_T_h=7.5, line_budget_cmdr=0.8, line_budget_rule=0.5,
                        escalate=bool(up > 7.5 or max(J['budget_frac'].values()) > 0.8))
    json.dump(out, open(EV / 'p125-c0/time/t_est.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({L: dict(T_h=v['T_h'], alpha_h=v['alpha_h'], add_h=v['add_h'], bud={k: round(x, 3) for k, x in v['budget_frac'].items()})
                      for L, v in out['lanes'].items()} | {'upper': out['upper']}, ensure_ascii=False, indent=0))


if __name__ == '__main__':
    main()
