"""PROP-147 段 4 の「今の C + pop」の欄 (p147ap) の §2.6 (d) (ii) の揺れの床 (addendum p147-rule-apnb の線の由来)。

同じ上流 (δ_R の source、casmi26-p136d と cell 0〜20 が同じ) の NB の smoke 8 run (p136d・p143・p145・p147 の 5 欄) の
mm2a_0・mm2a_1 で、C の表 (working/p128/ctab.parquet) の行に A の表 (working/p121/A.parquet、A_a_inB の行) の pop を付け、
欠けの率 (全行・窓の行 = e1_rank の在る行) と有限の pop の分位 (0.1・0.25・0.5・0.75・0.9、全行・窓の行) を run ごとに出し、
28 対の差の最大を床とする。feat_r とは比べない (11-17 前の runner が scratch の floor.py で計算した物を器に置き直した)。
出力: experiments/evidence/p147-smoke/p147ap/nb_floor.json
使い方: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/ap_floor.py
"""
import itertools, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke/p147ap')
RUNS = {'p136d': 'p136/smoke_d', 'p143': 'p143/smoke', 'p145': 'p145/smoke',
        **{k: f'p147/smoke/{k}' for k in ['p147b2', 'p147b2o', 'p147b3n', 'p147b3c', 'p147ap']}}
Q = [0.1, 0.25, 0.5, 0.75, 0.9]


def run_stats(w):
    N = pd.read_parquet(os.path.join(w, 'p128/ctab.parquet'), columns=['molecule_id', 'key', 'e1_rank'])
    A = pd.read_parquet(os.path.join(w, 'p121/A.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'pop'])
    A = A[A.A_a_inB.astype(bool)]
    N['molecule_id'] = N.molecule_id.astype(str); A['molecule_id'] = A.molecule_id.astype(str)
    N = N.merge(A[['molecule_id', 'key', 'pop']], on=['molecule_id', 'key'], how='left', validate='many_to_one')
    p = N['pop'].values.astype(np.float32).astype(np.float64); fin = np.isfinite(p); win = N.e1_rank.notna().values
    assert len(N) and fin.any() and (fin & win).any(), f'{w}: ctab が空か pop が全欠け'
    return dict(rows=int(len(N)), rows_win=int(win.sum()), na_all=float((~fin).mean()), na_win=float((~fin[win]).mean()),
                q=[float(x) for x in np.quantile(p[fin], Q)], q_win=[float(x) for x in np.quantile(p[fin & win], Q)])


def main():
    out = dict(prop='PROP-147', kernel='p147ap', what='§2.6 (d) (ii) の揺れの床 (NB の smoke 8 run の間の差の最大)', runs=RUNS, quantiles=Q, lanes={})
    for l in ['mm2a_0', 'mm2a_1']:
        st = {r: run_stats(os.path.join(PR, d, l, 'kroot/kaggle/working')) for r, d in RUNS.items()}
        pairs = list(itertools.combinations(st, 2))
        out['lanes'][l] = dict(
            floor_na_all_pt=max(100 * abs(st[a]['na_all'] - st[b]['na_all']) for a, b in pairs),
            floor_na_win_pt=max(100 * abs(st[a]['na_win'] - st[b]['na_win']) for a, b in pairs),
            floor_q=[max(abs(st[a]['q'][i] - st[b]['q'][i]) for a, b in pairs) for i in range(len(Q))],
            floor_q_win=[max(abs(st[a]['q_win'][i] - st[b]['q_win'][i]) for a, b in pairs) for i in range(len(Q))],
            n_pairs=len(pairs), runs=st)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'nb_floor.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({l: {k: v for k, v in d.items() if k != 'runs'} for l, d in out['lanes'].items()}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
