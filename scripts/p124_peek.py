"""PROP-124 起案時の下見 (B″ の倍率の素、判定の結果は見ない。段 0 で p124-s0 の evidence に数え直す)。
np 型 = 正解の e1_raw < 1 ∧ lib1 (正解が lib の 1 位) ∧ 正解の e1_rank != 1 (e1 と lib の 1 位が割れる)。
学習 (h ∪ h_c1″ の base の問い、層ごと) と J-c1np・J-c1x の特徴の表で、問いごとに数える (出力は集計だけ)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p124_peek.py  (~3 分)
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p123_fit as P

def per_q(F, q):
    t = F[F.y].sort_values('lib_rank').groupby(q).head(1).set_index(q)
    out = pd.DataFrame(index=t.index)
    out['lib1'] = (t.lib_rank == 1) & (t.lib > 0)
    out['e1lt1'] = t.e1_raw.fillna(-np.inf) < 1
    out['e1top'] = t.e1_rank == 1
    out['np'] = out.lib1 & out.e1lt1 & ~out.e1top
    out['lmax'] = F.groupby(q).lib.max().reindex(out.index)
    return out

X, base, cnt = P.h_table()
T = X[base]
res = {'counts': cnt}
for ly in ('C1', 'C2a', 'C2b'):
    Tl = T[T.layer == ly]
    o = per_q(Tl, 'qid')
    res[f'train_{ly}'] = dict(n=len(o), lib1=round(o.lib1.mean(), 3), e1lt1=round(o.e1lt1.mean(), 3),
                             lib1_e1lt1=int((o.lib1 & o.e1lt1).sum()), np=int(o.np.sum()),
                             lib1_not_e1top=int((o.lib1 & ~o.e1top).sum()), np_lmax_lt08=int((o.np & (o.lmax < 0.8)).sum()))
for nm, path in (('j_c1np', P.JC1NP), ('j_c1x', P.JC1X)):
    F = pd.read_parquet(path); F['molecule_id'] = F.molecule_id.astype(str)
    o = per_q(F, 'molecule_id')
    res[nm] = dict(n=len(o), lib1=round(o.lib1.mean(), 3), e1lt1=round(o.e1lt1.mean(), 3),
                   lib1_e1lt1=int((o.lib1 & o.e1lt1).sum()), np=int(o.np.sum()), np_frac=round(o.np.mean(), 3),
                   np_lmax_lt08=int((o.np & (o.lmax < 0.8)).sum()))
print(json.dumps(res, indent=1, default=float, ensure_ascii=False))
