"""PROP-104 段 0 T1 (p104-rule の tau_pp_rule): 枠の閾値 τ″ を p095-prereg と同じ式で δ′4 の枠の出力 (pool_v1) に当て直す。正解は見ない。

rel = (fz_top か pc_fz[0]) − best_pool_fz (best_pool_fz が有限でなければ 1e9) = 提出 NB の cell 15 と同じ式。
門の外 = lib_max < LIB_TAU 0.9 (δ′4 の engine 1 の list の lib_max、提出物の門) かつ枠あり。
τ″_t = rel_δ′4 の降順で n_k_AB(t) 番目と次の中点 (n_k_AB = p096-r0 の rel_AB > t の数、門は p086-u7 の gate ≠ untouched)。
段 0 は e180_400 + mb116 (n_k_AB も同じ 2 panel で数える、暫定)。記述: 同じ 2 panel の規則を v2-pool の Q (p096-r0 の rel_Q) に当てた値と
3 panel の τ′_Q (143.1243・653.0493) の差 = 2 panel に絞った偏りの目安。
入力: 枠 = data/processed/p104/t0/<panel>/kroot/kaggle/working/pc_lists.json (env P104_PC_ROOT で差し替え、例 PROP-103 smoke の kroot)
出力: experiments/evidence/p104-s0/t1_tau.json (env P104_TAU_OUT)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p104_t1_tau.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PC_ROOT = os.environ.get('P104_PC_ROOT', os.path.join(MAIN, 'processed/p104/t0'))
OUT = os.environ.get('P104_TAU_OUT', os.path.join(ROOT, 'experiments/evidence/p104-s0/t1_tau.json'))
PANELS = ('e180_400', 'mb116')
TAUS = (150.0, 600.0)
TAU_Q = {150.0: 143.1243, 600.0: 653.0493}
LIB_TAU = 0.9


def mid_tau(rv, n):
    rv = np.sort(np.asarray(rv, np.float64))[::-1]
    return float('inf') if n == 0 else (float('-inf') if n >= len(rv) else float(0.5 * (rv[n - 1] + rv[n])))


def main():
    R0 = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    sub = R0.panel.isin(PANELS)
    e = sub & (R0.gate != 'untouched') & R0.haspc_AB
    relAB = R0.loc[e, 'rel_AB'].fillna(-np.inf).values
    n_k = {t: int((relAB > t).sum()) for t in TAUS}
    eq = sub & (R0.gate != 'untouched') & R0.haspc_Q
    tauQ2 = {t: mid_tau(R0.loc[eq, 'rel_Q'].fillna(-np.inf).values, n_k[t]) for t in TAUS}
    rel, nmeta = [], {}
    for p in PANELS:
        PC = json.load(open(os.path.join(PC_ROOT, p, 'kroot/kaggle/working/pc_lists.json')))
        L = json.load(open(os.path.join(MAIN, 'processed/p103/s3/lists_sub103', f'{p}.json')))
        assert set(PC) <= set(L), (p, '枠の分子が list に無い')
        k = dict(n_pc=0, n_gate_out=0, n_untouched=0)
        for m, v in L.items():
            q = PC.get(m)
            if not q or not q.get('pc'):
                continue
            k['n_pc'] += 1
            if float(v.get('lib_max', 0.0)) >= LIB_TAU:
                k['n_untouched'] += 1; continue
            k['n_gate_out'] += 1
            bp = q.get('best_pool_fz')
            bp = float('nan') if bp is None else float(bp)
            top = q['fz_top'] if q.get('fz_top') is not None else q['pc_fz'][0]
            rel.append(float(top) - bp if np.isfinite(bp) else 1e9)
        assert k['n_gate_out'] > 0, (p, '門の外の分子が 0 (配線)')
        nmeta[p] = k
    tau2 = {t: mid_tau(rel, n_k[t]) for t in TAUS}
    res = dict(rule='p104-rule tau_pp_rule (段 0 の暫定 = e180_400 + mb116)', pc_root=PC_ROOT, n_k_AB_2panel={str(t): n_k[t] for t in TAUS},
               n_rel_dprime4=len(rel), per_panel=nmeta, tau_pp={str(t): round(tau2[t], 4) for t in TAUS},
               tau_prime_Q_3panel={str(t): TAU_Q[t] for t in TAUS},
               tau_pp_vs_tau_prime_rel={str(t): round(tau2[t] / TAU_Q[t] - 1, 4) for t in TAUS},
               gate0_tau_same=all(abs(tau2[t] / TAU_Q[t] - 1) < 0.01 for t in TAUS),
               desc_tauQ_v2pool_2panel={str(t): round(tauQ2[t], 4) for t in TAUS},
               desc_note='desc_tauQ_v2pool_2panel = 同じ 2 panel の規則を v2-pool の Q に当てた値 (3 panel の τ′_Q との差は 2 panel に絞った偏りの目安)。'
                         'τ″ の pool_v1 と v2-pool の差は、同じ 2 panel の値どうしで比べる')
    res['tau_pp_vs_tauQ_2panel_rel'] = {str(t): round(tau2[t] / tauQ2[t] - 1, 4) for t in TAUS}
    # p104-rule-amend (10-27 司令の決定): 腕に使う τ″ = τ′_Q (3 panel) × (同じ panel の τ″_pool_v1 ÷ 同じ panel の τ_Q_v2pool)。
    # 2 panel に絞った偏りは pool_v1 と v2-pool に共通なので比で消える。gate 0 の τ の条件もこの値で読む
    amend = {t: TAU_Q[t] * tau2[t] / tauQ2[t] for t in TAUS}
    res['tau_pp_amend'] = {str(t): round(amend[t], 4) for t in TAUS}
    res['tau_pp_amend_vs_tau_prime_rel'] = {str(t): round(amend[t] / TAU_Q[t] - 1, 4) for t in TAUS}
    res['gate0_tau_same_amend'] = all(abs(amend[t] / TAU_Q[t] - 1) < 0.01 for t in TAUS)
    print('[p104 t1 tau]', json.dumps(res, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
