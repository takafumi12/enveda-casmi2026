"""PROP-129 ユーザーの進め方レビュー (11-05) の確認事項 (3) の数え (p129-g0c、止める線にしない・集計だけ)。

(a) 学習の問い (δ の H の OOF の base = 1,143) で lambdarank に有効な問い (A の集合に正解が居て、候補 ≥ 2 = 正負の対がある) の数を層別に。
    層は正解の行の e1_rank の有無で名付ける (h_c1 = C1、h で e1_rank あり = C2a、なし = C2b)。δ の重みの layer 列 (問いの表) とは
    C2a/C2b で 11 問いずれる (654/239) → 段 0 の K2 で layer 列で数え直す。
(b) base の外の問い (学習に入らない) のうち正解の行を持つ数。
(c) 各 panel の分子のうち A の集合に正解が居る数 (= C の並べ替えが届く分子。C の点は使わない)。

  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p129_g0c.py
出力: experiments/evidence/p129-g0c/g0c.json (集計値だけ、分子 id を含まない)
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, 'data', 'processed', 'p128')
OUT = os.path.join(ROOT, 'experiments', 'evidence', 'p129-g0c', 'g0c.json')
LANES = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'j_c1np', 'j_c1x']


def main():
    o = pickle.load(open(os.path.join(B, 'fit', 'oof.pkl'), 'rb'))
    X = pd.concat([pd.read_parquet(os.path.join(B, 'feat', f'{n}.parquet'), columns=['molecule_id', 'y', 'e1_rank'])
                   for n in ('h', 'h_c1')], ignore_index=True)
    q = pd.Series(np.asarray(o['qid'], dtype=object))
    assert len(X) == len(q) and (q.str.split(':', n=1).str[1].values == X.molecule_id.astype(str).values).all()
    X['qid'] = q.values
    base = np.asarray(o['base'], dtype=bool)
    Xb = X[base]
    assert Xb.qid.nunique() == 1143
    assert not X[(~base) & X.qid.isin(set(Xb.qid))].shape[0], 'base の問いに base の外の行'
    rows = []
    for qid, g in Xb.groupby('qid', sort=False):
        t = g[g.y == 1]
        lay = 'C1' if not qid.startswith('h:') else ('C2a' if t.e1_rank.notna().any() else 'C2b')
        rows.append(dict(lay=lay, n=len(g), npos=int(g.y.sum())))
    R = pd.DataFrame(rows)
    R['valid'] = (R.npos >= 1) & (R.n > R.npos)
    train = {ly: dict(n_q=int(len(G)), valid=int(G.valid.sum()), no_pos=int((G.npos == 0).sum()), multi_pos=int((G.npos >= 2).sum()),
                      single_cand=int((G.n == 1).sum()), n_cand_median=float(G.n.median()))
             for ly, G in R.groupby('lay')}
    nb = X[~base]
    gg = nb.groupby('qid').y.sum()
    excluded = dict(n_q=int(len(gg)), with_truth_row=int((gg > 0).sum()), from_h=int(pd.Series(gg.index).str.startswith('h:').sum()))
    panels = {}
    for ln in LANES:
        d = pd.read_parquet(os.path.join(B, 'feat', f'{ln}.parquet'), columns=['molecule_id', 'y'])
        m = d.groupby('molecule_id').y.max()
        panels[ln] = dict(n_mol=int(len(m)), truth_in_A=int(m.sum()))
    out = dict(prop='PROP-129', stage='g0c (ユーザーの進め方レビュー 11-05 の確認事項 3・§8 の候補集合の外)', train=train,
               train_total=dict(n_q=int(len(R)), valid=int(R.valid.sum())), excluded_from_train=excluded, panels=panels,
               note='学習の問いは全部 正解 1 本 (δ の表の作りで正解の居ない問いは binary でも学習に入らない)。層の名付けは e1_rank の有無')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
