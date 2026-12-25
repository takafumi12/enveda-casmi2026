"""PROP-037: reach_main.parquet → 届く割合 R(d, S)・候補数 N(d, S)・最近傍の分布・gate の判定。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p037_summary.py
"""
import json, os, sys

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'data/processed/p037')
EVD = os.path.join(ROOT, 'experiments/evidence/p037-g0')
SETS = ['jalt_nowhere', 'jalt_pconly', 'e180_400']
R_MIN, N_MAX = 0.20, 5000  # gate (PROP-037 §3、事前固定)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(c - h, 4), round(c + h, 4))


def dmin(ds, S):
    """種の上位 S 本の最小手数。0 = 種が正解 (検索で届く)、1・2・3 (= 3 手以上)、None = 同式の種なし。"""
    v = [x for x in (ds[:S] if ds is not None else []) if x in (0, 1, 2, 3)]
    return min(v) if v else None


def main():
    d = pd.read_parquet(os.path.join(OUT, 'reach_main.parquet'))
    n2s = os.path.join(EVD, 'n2_sample.json')
    n2_ratio = None
    if os.path.exists(n2s):
        s = json.load(open(n2s))
        n2_ratio = float(np.median([x['n2'] / x['n1sq'] for x in s]))
    res = dict(n2_ratio_median=n2_ratio, sets={})
    for sname in SETS:
        g = d[d['set'] == sname]
        if not len(g):
            continue
        ok = g[g['prep_ok']]
        r = dict(n=len(g), prep_fail=int((~g['prep_ok']).sum()),
                 n_same_zero=int((g['n_same'] == 0).sum()),
                 n_same_median=float(g['n_same'].median()),
                 n1_truth_median=float(ok['n1_truth'].median()),
                 tc_same_max_q=[round(float(x), 3) for x in g['tc_same_max'].quantile([.1, .25, .5, .75, .9])],
                 tc_any_max_q=[round(float(x), 3) for x in g['tc_any_max'].quantile([.1, .25, .5, .75, .9])],
                 mcs_same_q=[round(float(x), 3) for x in g['mcs_same'].quantile([.1, .25, .5, .75, .9])],
                 scaf_same_rate=float(g['scaf_same'].dropna().astype(bool).mean()),
                 tc_same_ge07=float((g['tc_same_max'] >= 0.7).mean()),
                 table={})
        for kind, Ss in (('oracle', (1, 5, 20)), ('list', (1, 5, 25))):
            col = f'{kind}_d'
            if col not in g or g[col].isna().all():
                continue
            for S in Ss:
                dm = [dmin(x, S) for x in g[col]]
                n1s = [sum((x if x is not None else [])[:S]) for x in g[f'{kind}_n1']]
                n = len(g)
                c = pd.Series([('none' if v is None else str(v)) for v in dm]).value_counts().to_dict()
                k1 = sum(1 for v in dm if v == 1)
                k2 = sum(1 for v in dm if v in (1, 2))
                k0 = sum(1 for v in dm if v == 0)
                n1med = float(np.median(n1s))
                n2med = float(np.median([sum(v * v for v in (x if x is not None else [])[:S]) for x in g[f'{kind}_n1']]))
                if n2_ratio:
                    n2med *= n2_ratio
                r['table'][f'{kind}_S{S}'] = dict(
                    counts=c, R1=round(k1 / n, 4), R1_ci=wilson(k1, n), R12=round(k2 / n, 4), R12_ci=wilson(k2, n),
                    R0=round(k0 / n, 4), N1_median=n1med, N2_median_est=round(n2med))
        res['sets'][sname] = r
    # gate (nowhere・list 種)
    t = res['sets']['jalt_nowhere']['table']
    passes = []
    for key, v in t.items():
        for dd, R, N in (('1', v['R1'], v['N1_median']), ('<=2', v['R12'], v['N2_median_est'])):
            passes.append(dict(seed=key, d=dd, R=R, N=N, pass_=bool(R >= R_MIN and N <= N_MAX)))
    res['gate_rows'] = passes
    res['gate_list_pass'] = any(p['pass_'] for p in passes if p['seed'].startswith('list'))
    res['gate_oracle_pass'] = any(p['pass_'] for p in passes if p['seed'].startswith('oracle'))
    json.dump(res, open(os.path.join(EVD, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    for sname, r in res['sets'].items():
        print(f'== {sname} n={r["n"]} 同式なし {r["n_same_zero"]} 同式中央値 {r["n_same_median"]} '
              f'Tc同式 q={r["tc_same_max_q"]} MCS同式 q={r["mcs_same_q"]} 骨格一致 {r["scaf_same_rate"]:.3f}')
        for k, v in r['table'].items():
            print(f'  {k:10s} R1 {v["R1"]:.3f} {v["R1_ci"]}  R<=2 {v["R12"]:.3f} {v["R12_ci"]}  R0 {v["R0"]:.3f}  '
                  f'N1 {v["N1_median"]:.0f}  N2~{v["N2_median_est"]:.0f}  {v["counts"]}')
    print('gate list 種で通過:', res['gate_list_pass'], '/ oracle 種で通過:', res['gate_oracle_pass'])
    # 図: 最近傍 Tanimoto の分布
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for sname in SETS:
        g = d[d['set'] == sname]
        ax[0].hist(g['tc_same_max'].dropna(), bins=np.linspace(0, 1, 21), histtype='step', label=sname)
        ax[1].hist(g['mcs_same'].dropna(), bins=np.linspace(0, 1, 21), histtype='step', label=sname)
    ax[0].set_xlabel('Tanimoto to nearest same-formula candidate'); ax[1].set_xlabel('MCS atom fraction (nearest same-formula)')
    ax[0].legend(fontsize=8)
    for a in ax:
        a.set_ylabel('molecules')
    fig.tight_layout(); fig.savefig(os.path.join(EVD, 'nn_dist.png'), dpi=110)


if __name__ == '__main__':
    main()
