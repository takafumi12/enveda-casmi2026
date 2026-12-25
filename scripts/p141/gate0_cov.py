"""PROP-141 gate 0: 候補 DB を v2-pool に戻したとき、評価の組の正解の被覆と窓がどれだけ変わるか (CPU 数分)。

数えるもの (分子ごと → 組・層ごとに集計):
  (1) 正解の metric key が v2-pool / pool_v1 に居るか (全体と COCONUT 側 = src 2・3)。
      C2 (構造ごと外す) の正解は up1 で train 側から抜かれるので、届くのは COCONUT 側に居るときだけ。
  (2) 正解の質量 ±10 ppm の窓の候補数 (v2 / v1)、片方だけに居る key の数、
      共通の key で代表 SMILES が違う候補の数 (PROP-103 の P1 で fz が動いた唯一の型)。
正解の質量は pool_v1 の行 (無ければ v2 の行、どちらにも無ければ SMILES から) を使う。
読み込み失敗・key 0 件は assert で落とす。出力は evidence/p141-g0/ (分子ごとの表は data/processed/p141/、commit しない)。
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); SCR = os.path.dirname(HERE); ROOT = os.path.dirname(SCR)
sys.path.insert(0, SCR); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import metric  # noqa: E402
import p114_spec as SP  # noqa: E402

MAIN = '/path/to/enveda'
PR = os.path.join(MAIN, 'data/processed')
V2 = os.path.join(MAIN, 'data/external/pub420/ds/casmi26-v2-pool/pool_meta.parquet')
V1 = os.path.join(PR, 'p103/s2/tables_v1/pool/pool_meta.parquet')
EV1 = os.path.join(PR, 'p134/panels/ev1/meta.parquet')
OUT_EV = os.path.join(ROOT, 'experiments/evidence/p141-g0')
OUT_PR = os.path.join(PR, 'p141')
PPM = 10.0


def load_pool(p):
    d = pd.read_parquet(p, columns=['key', 'smiles', 'mass', 'src'])
    assert len(d) > 700_000 and d.key.notna().all(), p
    assert d.key.is_unique, p
    return d.sort_values('mass', kind='mergesort').reset_index(drop=True)


def panels():
    m = pd.read_parquet(EV1)
    assert len(m) == 1571
    rows = [pd.DataFrame(dict(set='EV1', layer=m.layer.astype(str), source=m.source.astype(str),
                              molecule_id=m.molecule_id.astype(str), key=m.key.astype(str), smiles=None))]
    for lane, ly in [('mb32', 'C2a'), ('e180_400', 'E180'), ('rest_0', 'E180'), ('rest_1', 'E180'), ('rest_2', 'E180')]:
        T = pd.read_parquet(os.path.join(SP.spec(lane)['comp'], 'truth.parquet'))
        assert len(T) > 0, lane
        ks = [metric.metric_key(s) for s in T.smiles.astype(str)]
        assert sum(k is not None for k in ks) == len(T), lane
        rows.append(pd.DataFrame(dict(set='MB32' if lane == 'mb32' else 'E180', layer=ly, source=lane,
                                      molecule_id=T.molecule_id.astype(str).values, key=ks, smiles=T.smiles.astype(str).values)))
    return pd.concat(rows, ignore_index=True)


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PR, exist_ok=True)
    v2, v1 = load_pool(V2), load_pool(V1)
    k2 = dict(zip(v2.key, range(len(v2)))); k1 = dict(zip(v1.key, range(len(v1))))
    sm2 = dict(zip(v2.key, v2.smiles))
    coco2 = set(v2.key[v2.src.isin([2, 3])]); coco1 = set(v1.key[v1.src.isin([2, 3])])
    only1 = set(v1.key) - set(v2.key); only2 = set(v2.key) - set(v1.key)
    P = panels()
    recs = []
    for r in P.itertuples():
        i1, i2 = k1.get(r.key), k2.get(r.key)
        if i1 is not None:
            mass = float(v1.mass[i1])
        elif i2 is not None:
            mass = float(v2.mass[i2])
        else:
            from rdkit import Chem
            from rdkit.Chem.Descriptors import ExactMolWt
            s = r.smiles if r.smiles else None
            mass = float(ExactMolWt(Chem.MolFromSmiles(metric.strip_stereo_smiles(s)))) if s else np.nan
        rec = dict(set=r.set, layer=r.layer, source=r.source, molecule_id=r.molecule_id, key=r.key, mass=mass,
                   in_v1=i1 is not None, in_v2=i2 is not None, coco_v1=r.key in coco1, coco_v2=r.key in coco2)
        if np.isfinite(mass):
            tol = mass * PPM * 1e-6
            a1, b1 = np.searchsorted(v1.mass.values, [mass - tol, mass + tol + 1e-12])
            a2, b2 = np.searchsorted(v2.mass.values, [mass - tol, mass + tol + 1e-12])
            w1 = v1.iloc[a1:b1]; w2 = v2.iloc[a2:b2]
            rec.update(n_win_v1=len(w1), n_win_v2=len(w2), n_only_v1=int(w1.key.isin(only1).sum()),
                       n_only_v2=int(w2.key.isin(only2).sum()),
                       n_smiles_diff=int(sum(sm2.get(k) is not None and sm2[k] != s for k, s in zip(w1.key, w1.smiles))))
        recs.append(rec)
    D = pd.DataFrame(recs)
    D.to_parquet(os.path.join(OUT_PR, 'g0_cov_per_mol.parquet'), index=False)
    D['reach_v1'] = np.where(D.layer.isin(['C2a', 'C2b']), D.coco_v1, D.in_v1)
    D['reach_v2'] = np.where(D.layer.isin(['C2a', 'C2b']), D.coco_v2, D.in_v2)
    out = {'ppm': PPM, 'pool_rows': {'v2': len(v2), 'v1': len(v1)}, 'only_keys': {'v1': len(only1), 'v2': len(only2)},
           'cells': []}
    grp = [('EV1', 'C1', 'np_examples'), ('EV1', 'C1', 'dev_np_c1'), ('EV1', 'C2a', None), ('EV1', 'C2b', None),
           ('MB32', 'C2a', None), ('E180', 'E180', None)]
    for s, ly, src in grp:
        g = D[(D.set == s) & (D.layer == ly)]
        if src:
            g = g[g.source == src]
        c = dict(set=s, layer=ly, source=src or 'all', n_mol=len(g),
                 in_v1=int(g.in_v1.sum()), in_v2=int(g.in_v2.sum()),
                 reach_v1=int(g.reach_v1.sum()), reach_v2=int(g.reach_v2.sum()),
                 v2_not_v1=int((g.reach_v2 & ~g.reach_v1).sum()), v1_not_v2=int((g.reach_v1 & ~g.reach_v2).sum()),
                 win_med_v1=float(g.n_win_v1.median()), win_med_v2=float(g.n_win_v2.median()),
                 win_ratio_mean=float((g.n_win_v1 / g.n_win_v2.clip(lower=1)).mean()),
                 mol_with_only_v1=int((g.n_only_v1 > 0).sum()), only_v1_share=float(g.n_only_v1.sum() / max(g.n_win_v1.sum(), 1)),
                 mol_with_only_v2=int((g.n_only_v2 > 0).sum()),
                 mol_with_smiles_diff=int((g.n_smiles_diff > 0).sum()), smiles_diff_share=float(g.n_smiles_diff.sum() / max(g.n_win_v1.sum(), 1)))
        out['cells'].append(c)
    tot = D[D.set.isin(['EV1', 'E180', 'MB32'])]
    out['total'] = dict(n_mol=len(tot), v2_not_v1=int((tot.reach_v2 & ~tot.reach_v1).sum()),
                        v1_not_v2=int((tot.reach_v1 & ~tot.reach_v2).sum()))
    s1 = dict(zip(v1.key, v1.src)); s2 = dict(zip(v2.key, v2.src))
    # 分子の識別子 (key・molecule_id) はコンペデータ由来なので evidence に書かない (分子ごとの表は data/processed/p141/)
    F = D[(D.reach_v1 != D.reach_v2)].assign(src_v1=lambda x: x.key.map(s1), src_v2=lambda x: x.key.map(s2))
    out['flip_summary'] = (F.groupby(['set', 'layer', 'source', 'reach_v1', 'reach_v2', 'src_v1', 'src_v2']).size()
                           .rename('n').reset_index().to_dict('records'))
    out['flip_mass_min_median_max'] = [float(F.mass.min()), float(F.mass.median()), float(F.mass.max())] if len(F) else []
    # pool の水準: test の質量の範囲 (157〜1,159 Da、余白を取って 150〜1,200) で COCONUT 側に居る key の片側の差。
    # C2a 型 (train に無く COCONUT に居る正解) の被覆がどちらの pool で広いかの、選び方の偏りの無い見積もり
    def coco_in(v):
        m = v.mass.between(150, 1200) & v.src.isin([2, 3])
        return set(v.key[m])
    c1, c2 = coco_in(v1), coco_in(v2)
    out['pool_coco_150_1200'] = dict(v1=len(c1), v2=len(c2), v1_not_v2=len(c1 - c2), v2_not_v1=len(c2 - c1),
                                     v1_not_v2_in_v2_as_train=len((c1 - c2) & set(v2.key)),
                                     v2_not_v1_in_v1_as_train=len((c2 - c1) & set(v1.key)))
    with open(os.path.join(OUT_EV, 'g0_cov.json'), 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(pd.DataFrame(out['cells']).to_string())
    print('total', out['total'])


if __name__ == '__main__':
    main()
