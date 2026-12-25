"""PROP-122 健全性 H10 (.venv、CPU、数秒): h_c1′ の特徴の表 (p122/feat/h_c1) を旧 (p117/feat/h_c1) と K1 の抽出に照らす。
(a) h_c1′ の問い ⊆ h_c1 の問い・外れた問い = K1 で写しでない候補 0 本の問い
(b) 抽出が旧と同じ問いは表 (key・全列) が旧と一致
(c) 正解の lib = K1 の新しい抽出の score の最大 (戻した参照に照合 ≥ 0.95 の写しが 0 本 = 正解の lib < 0.95)
(d) 補った参照を持つ問いの数
出力: experiments/evidence/p122-s0/h10.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p122_h10.py [--mode r95]
"""
import argparse, json, os, pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='r95'); a = ap.parse_args()
    d = pickle.load(open(os.path.join(PR, 'p122/k1/draws.pkl'), 'rb'))
    K = pd.read_parquet(os.path.join(PR, 'p122/k1/rows.parquet'))
    O = pd.read_parquet(os.path.join(PR, 'p117/feat/h_c1.parquet')); N = pd.read_parquet(os.path.join(PR, 'p122/feat/h_c1.parquet'))
    for X in (O, N):
        X['molecule_id'] = X.molecule_id.astype(str)
    mo, mn = set(O.molecule_id), set(N.molecule_id)
    empty = {m for m, x in d.items() if len(x[a.mode]) == 0}
    same = {m for m, x in d.items() if len(x[a.mode]) and np.array_equal(x[a.mode], x['old'])}
    out = dict(mode=a.mode, n_old=len(mo), n_new=len(mn), new_subset_old=mn <= mo, dropped_eq_k1_empty=(mo - mn) == empty,
               n_dropped=len(mo - mn), n_same_draw=len(same & mn))
    cols = [c for c in O.columns]
    ne = 0
    for m in same & mn:
        a_, b_ = O[O.molecule_id == m][cols].reset_index(drop=True), N[N.molecule_id == m][cols].reset_index(drop=True)
        if not a_.equals(b_):
            ne += 1
    out['same_draw_table_mismatch'] = ne
    tl = N[N.y].groupby('molecule_id').lib.max()
    k1 = pd.Series({m: d[m][f't_lib_{a.mode}'] for m in tl.index}).astype(float)
    out['truth_lib_vs_k1_maxabs'] = float((tl - k1).abs().max())
    out['truth_lib_max'] = float(tl.max())
    sel = K[K.row.isin(np.concatenate([d[m][a.mode] for m in mn]))]
    out['readd_rows_copy'] = int(sel[a.mode if a.mode == 'r95' else 'r_copy'].sum())
    out['n_with_added_refs'] = int(sum(d[m][f'{a.mode}_nadd'] > 0 for m in mn))
    out['pass'] = bool(out['new_subset_old'] and out['dropped_eq_k1_empty'] and ne == 0 and out['truth_lib_vs_k1_maxabs'] < 1e-5
                       and out['readd_rows_copy'] == 0)
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p122-s0'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p122-s0/h10.json'), 'w'), indent=1, default=float)
    print(json.dumps(out, default=float))
    assert out['pass'], out


if __name__ == '__main__':
    main()
