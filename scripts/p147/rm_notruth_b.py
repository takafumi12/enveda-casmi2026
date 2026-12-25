"""PROP-147 段 3 の rm の正解なしの問いの続き (記述): 構造の単位で揃うか・C1 の戻す行の数・同じ構造が H・hx の表で正解の行を持つか。
出力: experiments/evidence/p147-s3/rm_notruth_b.json。usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/rm_notruth_b.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rm_rows as RR  # noqa: E402
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
RM = os.path.join(PR, 'p147/rm')
Mt = pd.read_parquet(os.path.join(RM, 'panel/meta.parquet')); Mt['molecule_id'] = Mt.molecule_id.astype(str)
Tr = pd.read_parquet(os.path.join(RM, 'panel/truth.parquet')); Tr['molecule_id'] = Tr.molecule_id.astype(str)
F = pd.read_parquet(os.path.join(RM, 'feat_r/rm.parquet'), columns=['molecule_id', 'mkey']); F['molecule_id'] = F.molecule_id.astype(str)
TS = RR.mkey_sets(list(zip(Tr.molecule_id, Tr.smiles.astype(str))))
F['y_mk'] = [isinstance(k, str) and k in TS[m] for m, k in zip(F.molecule_id.values, F.mkey.values)]
q = F.groupby('molecule_id').y_mk.any().rename('pos')
X = Mt.merge(q, on='molecule_id', how='inner', validate='1:1')
X['nt'] = ~X.pos.astype(bool)
X['n_readd'] = [len(r) if r is not None else -1 for r in X.readd_rows]
N = X[X.kind.str.endswith('n')]
rep = dict(prop='PROP-147', id='p147-s3 rm の正解なしの問い 続き (記述)')
# 構造の単位: 構造ごとの正解なしの率 (0 か 1 に寄るなら構造の性質)
g = N.groupby('key').nt.agg(['mean', 'size']); g = g[g['size'] >= 2]
rep['np_struct_level'] = dict(n_struct_ge2=int(len(g)), all_nt=int((g['mean'] == 1).sum()), none_nt=int((g['mean'] == 0).sum()),
                              mixed=int(((g['mean'] > 0) & (g['mean'] < 1)).sum()))
# C1 と C2 の両方に居る構造の正解なしの一致
c1 = N[N.kind == 'rmc1n'].groupby('key').nt.max(); c2 = N[N.kind != 'rmc1n'].groupby('key').nt.max()
both = c1.index.intersection(c2.index)
rep['np_c1_vs_c2_same_struct'] = pd.crosstab(c1[both].rename('c1_nt'), c2[both].rename('c2_nt')).to_dict()
c1q = N[N.kind == 'rmc1n']
rep['rmc1n_readd'] = {str(k): dict(n=int(len(v)), nt=round(float(v.nt.mean()), 4)) for k, v in c1q.groupby(pd.cut(c1q.n_readd, [-2, 0, 2, 5, 10, 1000]).astype(str))}
# 同じ構造が H・hx の表 (δ の同じ候補集め) で正解の行を持つか
hit = {}
for nm, p in (('hx', os.path.join(PR, 'p147/feat_r/hx.parquet')), ('h', os.path.join(PR, 'p134/feat/h.parquet')), ('h_c1', os.path.join(PR, 'p134/feat/h_c1.parquet'))):
    if not os.path.exists(p):
        hit[nm] = 'なし'; continue
    cols = pd.read_parquet(p, columns=None).columns if False else None
    T = pd.read_parquet(p, columns=['molecule_id', 'key', 'y'])
    tk = set(T.key[T.y.astype(bool)])
    allk = set(T.key)
    sub = N.drop_duplicates('key')
    hit[nm] = {nt: dict(n=int(len(s)), truth_key_as_pos_row=round(float(s.key.isin(tk).mean()), 4), key_in_table=round(float(s.key.isin(allk).mean()), 4))
               for nt, s in (('notruth', sub[sub.nt]), ('truth', sub[~sub.nt]))}
rep['same_struct_in_other_tables'] = hit
json.dump(rep, open(os.path.join(ROOT, 'experiments/evidence/p147-s3/rm_notruth_b.json'), 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(rep, ensure_ascii=False, default=str))
