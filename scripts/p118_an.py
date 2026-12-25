"""PROP-118 の考察の分析 (.venv)。学習はしない: p118-s1 / p118-aout の保存物を読むだけ。

1. C1 の損の分解 (量 × 1 分子あたりの影響): C1 の lane (J-c1np・h_c1・MM2-A × 3) で、正解に lib の旗がある分子を
   「lib の一致の強さ (lib < 0.7)」×「fz の順位 (rank_fz > 50)」の 4 つの升に分け、H′ (a) の上位 n_B に居て X の上位 n_B に居ない
   分子 (落とした分子) を数える。順位は悲観 (同点は上に数える)。H′ の点は a_out の A_a、X の点は preds/<lane>.parquet
2. 落とした分子の特徴の中央値 (lib・lib_rank・lib_gap・rank_fz・nref) と各腕での正解の順位
3. 木の数の要約 (p118-s1 の score.json の trees、T 組と H 組の割り)
出力: experiments/evidence/p118-an/an.json
"""
import json, os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = os.path.join(ROOT, 'data/processed/p118')
EV = os.path.join(ROOT, 'experiments/evidence/p118-an')
ARMS = [('a', 'A_a'), ('b', 'b'), ('c', 'c'), ('d', 'd'), ('d2', 'd2')]
FEAT = ['lib', 'lib_rank', 'lib_gap', 'rank_fz', 'nref']


def truth_table(lane, keep=None):
    A = pd.read_parquet(os.path.join(PR, 'a_out', lane + '.parquet'))
    R = pd.read_parquet(os.path.join(PR, 'preds', lane + '.parquet'))
    D = A.merge(R[['molecule_id', 'key', 'b', 'c', 'd', 'd2']], on=['molecule_id', 'key'], how='inner')
    assert len(D) == len(A), (lane, len(D), len(A))
    if keep is not None:
        D = D[D.molecule_id.isin(keep)]
    rows = []
    for m, g in D.groupby('molecule_id', sort=False):
        t = g[g.y == 1]
        if len(t) == 0:
            continue
        t = t.iloc[0]
        r = {k: int((g[c].values >= t[c]).sum()) for k, c in ARMS}  # 悲観の順位
        rows.append(dict(molecule_id=m, n_B=int(t.n_B), f_lib=bool(t.f_lib), **{f: float(t[f]) for f in FEAT},
                         **{'r_' + k: v for k, v in r.items()}))
    X = pd.DataFrame(rows)
    assert len(X) > 0, lane
    return X


def c1_summary(X):
    out = dict(n_truth=int(len(X)), n_truth_flib=int(X.f_lib.sum()))
    L = X[X.f_lib].copy()
    out['lib_q10_50_90'] = [round(float(v), 3) for v in L.lib.quantile([.1, .5, .9])]
    out['share_lib_lt07'] = round(float((L.lib < 0.7).mean()), 3)
    ina = L.r_a <= L.n_B
    cells = {}
    for (w, f), g in L.groupby([L.lib < 0.7, L.rank_fz > 50]):
        gi = g.r_a <= g.n_B
        cells[f"{'lib<0.7' if w else 'lib>=0.7'}|{'fz>50' if f else 'fz<=50'}"] = dict(
            n=int(len(g)), a_in=int(gi.sum()),
            drop={k: int((gi & (g['r_' + k] > g.n_B)).sum()) for k, _ in ARMS[1:]})
    out['cells'] = cells
    out['drop_total'] = {k: int((ina & (L['r_' + k] > L.n_B)).sum()) for k, _ in ARMS[1:]}
    dr = L[ina & ((L.r_b > L.n_B) | (L.r_c > L.n_B) | (L.r_d > L.n_B) | (L.r_d2 > L.n_B))]
    out['dropped_any'] = dict(n=int(len(dr)), **{('med_' + c): (round(float(dr[c].median()), 3) if len(dr) else None)
                                                 for c in FEAT + ['r_a', 'r_b', 'r_c', 'r_d', 'r_d2']})
    kept = L[ina & (L.lib < 0.7) & ~L.molecule_id.isin(dr.molecule_id)]
    out['kept_weak_lib'] = dict(n=int(len(kept)), **{('med_' + c): (round(float(kept[c].median()), 3) if len(kept) else None)
                                                     for c in FEAT})
    return out


def main():
    os.makedirs(EV, exist_ok=True)
    jn = set(pd.read_parquet(os.path.join(PR, 'a_out', 'j_np.parquet'), columns=['molecule_id']).molecule_id)
    res = {'c1': {}}
    res['c1']['j_c1np'] = c1_summary(truth_table('j_c1', keep=jn))
    for lane in ('h_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2'):
        res['c1'][lane] = c1_summary(truth_table(lane))
    sc = json.load(open(os.path.join(ROOT, 'experiments/evidence/p118-s1/score.json')))
    tr = {}
    for grp, v in sc['trees'].items():
        for arm, k in (('a', 'n_a'), ('b', 'b'), ('c', 'c'), ('d', 'n_d')):
            xs = [w[k] for w in v.values()]
            tr.setdefault(grp, {})[arm] = dict(min=int(min(xs)), med=float(np.median(xs)), max=int(max(xs)), n=len(xs),
                                                n_le20=int(sum(x <= 20 for x in xs)))
    res['trees'] = tr
    json.dump(res, open(os.path.join(EV, 'an.json'), 'w'), ensure_ascii=False, indent=1)
    for k, v in res['c1'].items():
        print(k, 'flib', v['n_truth_flib'], 'lib<0.7', v['share_lib_lt07'], 'drop', v['drop_total'])
        for c, w in v['cells'].items():
            print('   ', c, w)
        print('    dropped', v['dropped_any']); print('    kept_weak', v['kept_weak_lib'])
    print(json.dumps(tr))


if __name__ == '__main__':
    main()
