"""PROP-125 段 3 の集計 (smoke 3 巡目の後・lines の前、.venv、CPU 数秒、読むだけ)。
  S4  : P125_ARM=off の submission = α_d NB の submission (p125 visible_off ↔ p121 visible、p125 mb32_off ↔ p121 mb32。全分子で文字列一致)。
        対照として p125 の同じ run の C の前の α_d の list (p125/submission_alpha_d.csv) とも比べる (記述)
  S5  : fault の run が MANIFEST の assert で落ちる (smoke は旧 NB 9b0485d5 の run.json を流用、load のセルは不変。P1 の final で回し直す)
  visible_cap : 上限 1 s で全分子が α_d に戻り HEALTH_OK (P3、記録だけ)
  T   : lane ごとに 400 分子へ換算 = α_d の本体 (p125-c0 t_est の alpha_h、PROP-121 の式) + 新しいセルの実測
        (GL_add × T4 GL・ICE_add × T4 ICE・足しのセルの残り・frag・C・dup・health × k_cpu) ≤ 7.5 h
        足しのセルの残り (secs_add − secs.ice − secs.gl − secs.frag) = load_set (集合の全候補の _mk125 = cell 32 の tautomer canonical、rdkit) と
        need_adds・frag_tasks で CPU の経路 (GPU の経過は build_ice_input から runner までを secs.ice・secs.gl が含む、make_nb CELL_ADD の _t0)。
        感度として残りを T4 の最大で読んだ値も記録 (T_h_rest_t4)
        rules_add4 worst_T.recheck (+ rules_add5 R8): 本体の上側 + GL 2,000 + ICE 2,700 + frag (lane で最大の実測) + C (同) + dup・health (同) + 足しの残り (同、上側) + 300 ≤ 8.5 h
  予算: e180_400 の (本体 + 足し) の経過 × T4 ≤ 各予算の 0.5 (rules.json smoke.budget)。本体だけの比 (NB の健全性 ≥ 0.8) と jnp_c1 は記述
  M   : 新しいセルの増え (mem_gb.peak − before) ≤ 6 GB かつ peak ≤ 24 GB
  上限で止まった分子 0 (rules_add2 smoke_condition) と 6 lane の fallback.frac (0.2 と並べて)
出力: experiments/evidence/p125-smoke/agg.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_agg.py
"""
import json, os, sys
from pathlib import Path

import pandas as pd

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
SM = PR / 'p125/smoke'
EV = WT / 'experiments/evidence'
LANES6 = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
T_LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']   # t_est に α_d の本体がある lane (mb32 は 32 分子で換算しない)
N_HID = 400
SMOKE_NB = '2a1f44868435e61f773f127d43c55ef5f682d7e4b44f2d29e73e3817e2c37160'


def wk(run):
    return SM / run / 'kroot/kaggle/working'


def health(run):
    f = wk(run) / 'p125_health.json'
    assert f.is_file(), f'{run}: p125_health.json が無い'
    return json.load(open(f))


def sub(p):
    d = pd.read_csv(p)
    assert len(d) > 0 and list(d.columns[:2]) == ['molecule_id', 'smiles'], p
    return d


def same_sub(a, b):
    A, B = sub(a), sub(b)
    if len(A) != len(B) or set(A.molecule_id) != set(B.molecule_id):
        return dict(n_a=len(A), n_b=len(B), same_mols=False, mismatch=None, pass_=False)
    m = A.merge(B, on='molecule_id', suffixes=('_a', '_b'))
    mis = int((m.smiles_a.astype(str) != m.smiles_b.astype(str)).sum())
    return dict(n_a=len(A), n_b=len(B), same_mols=True, mismatch=mis, pass_=mis == 0)


def main():
    out = dict(prop='PROP-125', stage='p125-smoke agg (smoke 3 巡目の後・lines の前)', smoke_nb_sha=SMOKE_NB[:8])
    # ---- run の sha (smoke の NB) ----
    shas = {}
    for r in LANES6 + ['visible', 'visible_off', 'visible_cap', 'mb32_off', 'fault']:
        shas[r] = json.load(open(SM / r / 'run.json'))['nb_sha256'][:8]
    out['run_nb_sha'] = shas
    assert all(v == SMOKE_NB[:8] for k, v in shas.items() if k != 'fault'), shas
    # ---- S4 ----
    s4 = {}
    for mine, ref in (('visible_off', 'visible'), ('mb32_off', 'mb32')):
        r = same_sub(wk(mine) / 'submission.csv', PR / f'p121/smoke/{ref}/kroot/kaggle/working/submission.csv')
        r['ref'] = f'p121/smoke/{ref} (α_d NB {json.load(open(PR / f"p121/smoke/{ref}/run.json"))["nb_sha256"][:8]})'
        r['vs_same_nb_alpha_d_list'] = same_sub(wk(mine) / 'submission.csv', wk(ref) / 'p125/submission_alpha_d.csv')
        s4[mine] = r
    out['S4'] = dict(runs=s4, pass_=all(v['pass_'] for v in s4.values()))
    # ---- S5 ----
    f = json.load(open(SM / 'fault/run.json'))
    err = f.get('error') or ''
    out['S5'] = dict(nb_sha=f['nb_sha256'][:8], ok=f['ok'], error=err[:300], fired='casmi26-p125-c のファイルが MANIFEST と違う' in err,
                     note='smoke は旧 NB 9b0485d5 の fault を流用 (load のセルは不変)。P1 の final_chain で焼いた NB で回し直す')
    out['S5']['pass_'] = bool(out['S5']['fired'] and f['ok'] is False)
    # ---- visible_cap (P3) ----
    hc = health('visible_cap')
    log = open(PR / 'p125/logs/smoke_visible_cap.log', errors='replace').read()
    out['visible_cap'] = dict(health_ok='[p125] HEALTH_OK' in log, fallback=hc['fallback'], capped=hc['add']['capped'], capped_n=hc['add']['capped_n'],
                              why=hc['why'], cap=hc['cap'], cap_test=hc['cap_test'])
    out['visible_cap']['pass_'] = bool(out['visible_cap']['health_ok'] and hc['cap_test'] is True)
    # ---- T・予算・M・止まった分子・fallback ----
    te = json.load(open(EV / 'p125-c0/time/t_est.json'))
    k_cpu, t4 = te['k_cpu'], te['t4_ratio']
    t4max = max(t4.values())
    lanes = {}
    for L in LANES6:
        h = health(L)
        n = int(h['n_te']); sc = N_HID / n
        a = h['add']; ss = h['sim_secs']
        rest_add = max(0.0, float(h['secs_add']) - sum(float(a['secs'][k]) for k in ('ice', 'gl', 'frag')))
        new = dict(GL_add=ss['GL_add'] * sc * t4['GL'], ICE_add=ss['ICE_add'] * sc * t4['ICE'], add_rest=rest_add * sc * k_cpu,
                   frag=a['secs']['frag'] * sc * k_cpu, C=h['secs_c'] * sc * k_cpu, dup=h['secs_dup'] * sc * k_cpu, health=h['secs_health'] * sc * k_cpu)
        rec = dict(n_mol=n, scale=sc, new_secs_hidden=new, new_h=round(sum(new.values()) / 3600, 3),
                   budget_body=h['sim_ratio'], budget_with_add_t4={k: v * t4[k] for k, v in h['sim_ratio_with_add'].items()},
                   budget_with_add_t4_400={k: v * t4[k] * sc for k, v in h['sim_ratio_with_add'].items()},
                   mem_gb=h['mem_gb'], mem_inc_gb=round(h['mem_gb']['peak'] - h['mem_gb']['before'], 2),
                   capped_n=a['capped_n'], capped=a['capped'], status=a['status'], fallback=h['fallback'],
                   cov_miss_frac=h['cov_miss_frac'], pc_window_miss_frac=h['pc_window_miss_frac'], flat_frac=h['flat_frac'],
                   wiring=h['wiring'], empty_lists=h['empty_lists'], arms_differ_mols=h['arms_differ_mols'], secs_add_local=h['secs_add'], secs_c_local=h['secs_c'])
        if L in T_LANES:
            rec['alpha_h'] = te['lanes'][L]['alpha_h']
            rec['T_h'] = round(rec['alpha_h'] + rec['new_h'], 3)
            rec['T_h_rest_t4'] = round(rec['T_h'] + rest_add * sc * (t4max - k_cpu) / 3600, 3)   # 感度 (残りを GPU とみた上側)
        lanes[L] = rec
    out['lanes'] = lanes
    T_max = max(v['T_h'] for v in lanes.values() if 'T_h' in v)
    out['T'] = dict(per_lane={L: lanes[L]['T_h'] for L in T_LANES}, max_h=T_max, line_h=7.5, pass_=T_max <= 7.5,
                    sens_rest_t4={L: lanes[L]['T_h_rest_t4'] for L in T_LANES}, est_c0={L: te['lanes'][L]['T_h'] for L in T_LANES}, est_c0_upper=te['upper']['T_h'],
                    note='α_d の本体 = p125-c0 t_est の alpha_h (PROP-121 の式、p121 smoke の同じ lane)。新しいセルは p125 smoke の実測を 400 分子に換算 (GPU = secs.ice・secs.gl は T4 比、足しのセルの残り・frag・C・dup・health は k_cpu)。jnp_c1 の換算は hidden が全部 jnp_c1 型とみた上側')
    wt = json.load(open(EV / 'p125-rule/rules_add4.json'))['B1_budget']['worst_T']['terms_s']
    mx = lambda k: max(lanes[L]['new_secs_hidden'][k] for L in T_LANES)   # noqa: E731
    terms = dict(body_h_max=wt['body_h_max'], GL_cap=wt['GL_cap'], ICE_cap=wt['ICE_cap'], frag_max=mx('frag'), C_max=mx('C'),
                 dup_max=mx('dup'), health_max=mx('health'), add_rest_max=mx('add_rest'), margin=wt['margin'])
    worst = terms['body_h_max'] + sum(v for k, v in terms.items() if k != 'body_h_max') / 3600
    out['worst_T'] = dict(terms_s=terms, value_h=round(worst, 3), line_h=8.5, pass_=worst <= 8.5, prev_h=7.58,
                          note='rules_add4 worst_T.recheck + rules_add5 R8 (dup・health)。足しのセルの残り (load_set の key・need_adds、CPU) も lane で最大を足した (rules_add4 の項に無い、上側)')
    e = lanes['e180_400']
    out['budget'] = dict(e180_400_with_add_t4=e['budget_with_add_t4'], line=0.5, pass_=all(v <= 0.5 for v in e['budget_with_add_t4'].values()),
                         body_ratio_max={L: max(v['budget_body'].values()) for L, v in lanes.items()}, body_line_nb=0.8,
                         jnp_c1_with_add_t4_400=lanes['jnp_c1']['budget_with_add_t4_400'],
                         note='線は e180_400 で読む (rules.json smoke.budget)。jnp_c1 (400 分子換算) と本体の比は記述')
    out['M'] = dict(per_lane={L: dict(inc=v['mem_inc_gb'], peak=v['mem_gb']['peak']) for L, v in lanes.items()}, line_inc=6, line_peak=24,
                    pass_=all(v['mem_inc_gb'] <= 6 and v['mem_gb']['peak'] <= 24 for v in lanes.values()))
    out['capped'] = dict(per_lane={L: v['capped_n'] for L, v in lanes.items()}, pass_=all(v['capped_n'] == 0 for v in lanes.values()))
    out['fallback'] = dict(per_lane={L: dict(n=v['fallback']['n'], frac=v['fallback']['frac'], eligible=v['fallback']['eligible']) for L, v in lanes.items()},
                           line=0.2, max_frac=max(v['fallback']['frac'] for v in lanes.values()))
    out['wiring_zero'] = all(not v['wiring'] and v['empty_lists'] == 0 for v in lanes.values())
    out['pass_all'] = bool(out['S4']['pass_'] and out['S5']['pass_'] and out['visible_cap']['pass_'] and out['T']['pass_'] and out['worst_T']['pass_']
                           and out['budget']['pass_'] and out['M']['pass_'] and out['capped']['pass_'] and out['wiring_zero'])
    os.makedirs(EV / 'p125-smoke', exist_ok=True)
    json.dump(out, open(EV / 'p125-smoke/agg.json', 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(S4=out['S4']['pass_'], S5=out['S5']['pass_'], visible_cap=out['visible_cap']['pass_'], T=out['T'], worst_T=out['worst_T']['value_h'],
                          budget=out['budget']['e180_400_with_add_t4'], body_max=out['budget']['body_ratio_max'], M=out['M']['per_lane'],
                          capped=out['capped']['per_lane'], fallback=out['fallback']['per_lane'], wiring_zero=out['wiring_zero'], pass_all=out['pass_all']),
                     ensure_ascii=False, default=float))
    sys.exit(0 if out['pass_all'] else 1)


if __name__ == '__main__':
    main()
