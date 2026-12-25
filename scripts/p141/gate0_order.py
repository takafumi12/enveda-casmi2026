"""PROP-141 gate 0 の補い (設計レビュー B1): 行の順の経路の上限と向きを数える (CPU 数分)。

経路 (コードで確認): R_s の engine 1 (scripts/p136/ahmed/v1fe_code_casmi/engine.py) の `_rank_norm` は stable argsort で、
値が同じ候補は窓の中の行の順 (= pool の行の順) で先の方が良い順位の列を得る (rank の列 29 箇所)。
値が同じになる主な型 = 候補の FP (10,226 bit) が同じ組 (fz・ap など FP から作る列が全部同じ)。FP が同じ組を「同点の組」の上限とする。

数えるもの:
  (1) pool の水準: test の質量の範囲 (150〜1,200 Da) で、FP と式が同じ別の行を持つ COCONUT だけ (src 2) の行の割合
      (= C2a 型の正解が同点の組に入りうる割合の上限)。同点の組の中の並びが v1 と v2 で違う割合
  (2) 評価の組の正解 (pool に居る分子) で、窓 (±10 ppm) の中に FP が同じ候補を持つ分子の数と、
      その組の中の正解の位置 (先頭からの序数) が v2 の並びで v1 より前 (v2 に有利) / 後 / 同じ
出力は evidence/p141-g0/g0_order.json (分子の識別子は書かない)。
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); SCR = os.path.dirname(HERE); ROOT = os.path.dirname(SCR)
sys.path.insert(0, SCR); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAIN = '/path/to/enveda'
PR = os.path.join(MAIN, 'data/processed')
POOLS = {'v2': os.path.join(MAIN, 'data/external/pub420/ds/casmi26-v2-pool'),
         'v1': os.path.join(PR, 'p103/s2/tables_v1/pool')}
PER_MOL = os.path.join(PR, 'p141/g0_cov_per_mol.parquet')
OUT_EV = os.path.join(ROOT, 'experiments/evidence/p141-g0')
PPM = 10.0


def load(name):
    d = pd.read_parquet(os.path.join(POOLS[name], 'pool_meta.parquet'), columns=['key', 'formula', 'mass', 'src'])
    fp = np.load(os.path.join(POOLS[name], 'pool_fp.npy'))
    assert len(fp) == len(d) and fp.shape[1] > 1000, name
    d['row'] = np.arange(len(d))          # pool の行の順 (= engine の窓の中の順)
    v = np.ascontiguousarray(fp).view(np.dtype((np.void, fp.shape[1]))).ravel()
    d['fph'] = pd.util.hash_array(np.array([x.tobytes() for x in v], dtype=object))
    assert d.fph.nunique() > 0.9 * len(d), name
    return d


def main():
    v1, v2 = load('v1'), load('v2')
    out = {'ppm': PPM, 'path': 'v1fe_code_casmi/engine.py の _rank_norm = stable argsort (値が同じなら行の順で先が上)'}
    # (1) pool の水準: 同点の組 (FP と式が同じ・COCONUT だけの行を含む) の大きさと、組の中の並びの違い
    m1 = v1[v1.mass.between(150, 1200)]
    g = m1.groupby(['formula', 'fph']).key.transform('size')
    coco = m1.src == 2
    out['pool_v1_coco_only_rows'] = int(coco.sum())
    out['pool_v1_coco_only_in_tie_group'] = int((coco & (g >= 2)).sum())
    out['pool_v1_coco_only_in_tie_group_share'] = float((coco & (g >= 2)).sum() / max(coco.sum(), 1))
    # 組の中の順: 共通の key だけで、v1 と v2 の行の順から組の中の序数を作って比べる
    com = m1[g >= 2].merge(v2[['key', 'row']].rename(columns={'row': 'row_v2'}), on='key', how='inner')
    com['o1'] = com.groupby(['formula', 'fph']).row.rank(method='first')
    com['o2'] = com.groupby(['formula', 'fph']).row_v2.rank(method='first')
    cc = com[com.src == 2]
    out['tie_rows_common_coco_only'] = int(len(cc))
    out['tie_rows_coco_only_order_differs_share'] = float((cc.o1 != cc.o2).mean()) if len(cc) else None
    # (2) 評価の組の正解
    D = pd.read_parquet(PER_MOL)
    # 式が要るので pool の式を引く (truth の行)
    D = D[D.in_v1 & D.in_v2].copy()
    k1 = v1.set_index('key'); k2 = v2.set_index('key')
    rows = []
    for r in D.itertuples():
        a, b = k1.loc[r.key], k2.loc[r.key]
        res = {'set': r.set, 'layer': r.layer, 'source': r.source, 'src_v1': int(a.src), 'src_v2': int(b.src)}
        for nm, P, t in (('v1', v1, a), ('v2', v2, b)):
            tol = t.mass * PPM * 1e-6
            lo, hi = np.searchsorted(P.mass.values, [t.mass - tol, t.mass + tol + 1e-12])
            w = P.iloc[lo:hi]
            tie = w[w.fph == t.fph]
            res[f'n_tie_{nm}'] = len(tie)
            res[f'pos_{nm}'] = int((tie.row < t.row).sum())   # 正解より前に居る同点の候補の数
            # 式が同じ候補 (質量の誤差 ppm が同じ → mass_ppm_rank が同点。COCONUT だけの候補は lib_max も 0 で同点)
            ft = w[(w.formula == t.formula) & (w.src == 2)] if t.src == 2 else w[w.formula == t.formula]
            res[f'n_ftie_{nm}'] = len(ft)
            res[f'fpos_{nm}'] = int((ft.row < t.row).sum())
        rows.append(res)
    R = pd.DataFrame(rows)
    R['tied'] = (R.n_tie_v1 >= 2) | (R.n_tie_v2 >= 2)
    R['dir'] = np.sign(R.pos_v1 - R.pos_v2)   # +1 = v2 の並びで正解が前 (v2 に有利)
    R['ftied'] = (R.n_ftie_v1 >= 2) | (R.n_ftie_v2 >= 2)
    R['fdir'] = np.sign(R.fpos_v1 - R.fpos_v2)
    cells = []
    for (s, ly, so), x in R.groupby(['set', 'layer', 'source']):
        cells.append(dict(set=s, layer=ly, source=so, n_mol=len(x), n_tied=int(x.tied.sum()),
                          v2_better=int((x.dir > 0).sum()), v2_worse=int((x.dir < 0).sum()),
                          same=int((x.tied & (x.dir == 0)).sum()),
                          n_ftied=int(x.ftied.sum()), f_v2_better=int((x.fdir > 0).sum()), f_v2_worse=int((x.fdir < 0).sum()),
                          f_same=int((x.ftied & (x.fdir == 0)).sum()), f_mean_shift=float((x.fpos_v1 - x.fpos_v2)[x.ftied].mean()) if x.ftied.any() else 0.0,
                          truth_src_v1=x.src_v1.value_counts().to_dict(), truth_src_v2=x.src_v2.value_counts().to_dict()))
    out['cells'] = cells
    with open(os.path.join(OUT_EV, 'g0_order.json'), 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != 'cells'}, ensure_ascii=False, indent=1))
    print(pd.DataFrame(cells).to_string())


if __name__ == '__main__':
    main()
