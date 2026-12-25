"""PROP-137 起案の段の数え (設計レビュー 4 巡目 S20・M9 の前提の確かめ)。正解の順位・点は読まない。

MM2-A の 1,180 分子の正解の構造が、測る版 (up1) の前段の学習から外した行の構造とどう重なるかを 3 つに分けて数える。
  (k)  key の一致: 正解の key が「行を外した構造」の key に一致する
        (k-s) 構造ごと外した (holdout = struct、up1 に同じ構造の行は残らない)
        (k-q) 行の一部だけ外した (holdout = query の問いの行、または守りの組の問いの写し excl = copy。up1 に同じ構造の行が残る)
  (t)  Tc の近傍だけ: key は一致せず、外した構造のどれかと ECFP4 の Tc >= 0.85 (casmi.roles.TC_SIB、塊と同じ線)
  (n)  どちらも無い
合わせて M9 の前提「重ならない分子は up1 と提出用の前段の両方が構造を学んでいる」を数える:
  正解の key が train にあり、up1 の学習に残る行 (spectra.excl == '') を 1 本以上持つ分子の数。
提出用の fragnet (jh) が外した構造の key との重なりも層ごとに数える (S22)。同じ数えを MB32 にも (併記)。塊の数は層の中の Tc >= 0.85 の union-find。

起動: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p137/gate0_overlap_pre.py <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

from casmi import roles as RO

D = Path('/path/to/enveda/data/processed').resolve()
RV1 = D / 'splits/roles_v1'  # up1 を学んだ台帳の版 (roles_v2 は FC1 の足しだけで外す行は同じ、下で assert)
TC = RO.TC_SIB

S = pd.read_parquet(RV1 / 'structs.parquet', columns=['group_id', 'key', 'smiles_orig', 'role', 'holdout', 'source'])
SP = pd.read_parquet(RV1 / 'spectra.parquet', columns=['row', 'group_id', 'excl'])
EK = pd.read_parquet(RV1 / 'excl_keys.parquet')
SP2 = pd.read_parquet(D / 'splits/roles_v2/spectra.parquet', columns=['row', 'excl'])
assert (SP.excl.values == SP2.excl.values).all(), 'roles_v1 と v2 で外す行が違う'
assert len(S) > 270000 and (SP.excl != '').sum() == 121666 and len(EK) == 12977, (len(S), (SP.excl != '').sum(), len(EK))

gx = SP[SP.excl != ''].groupby('group_id').excl.agg(lambda x: ','.join(sorted(set(x))))
n_keep = SP[SP.excl == ''].groupby('group_id').size()
S['excl_kind'] = S.group_id.map(gx)
S['n_keep'] = S.group_id.map(n_keep).fillna(0).astype(int)
X = S[S.excl_kind.notna() & S.key.notna()].reset_index(drop=True)  # 行を 1 本でも外した構造
assert len(X) > 10000
# 構造ごと外した構造は up1 に行が残らない / 問いだけ外した構造は残る、を表で確かめる
st = X[X.holdout == 'struct']
qu = X[X.holdout != 'struct']  # 問いの行だけ (query) か、問いの写しだけ (copy、holdout = none) を外した構造
assert (st.n_keep == 0).all(), '構造ごと外したのに up1 に行が残る'
assert set(qu.holdout) <= {'query', 'none'} and len(st) + len(qu) == len(X)
key_struct = set(st.key) | set(EK.key[EK.why == 'holdout_struct'])
key_query = set(qu.key) - key_struct
key_guard = set(EK.key[EK.why == 'guard_external'])
JH = set(pd.read_parquet(D / 'p103/s2/p102s1_v1/exclude_keys.parquet').metric_key)  # 提出用の fragnet (jh) が外した構造の key
assert len(JH) > 5000, len(JH)
keep_keys = set(S.key[(S.n_keep > 0) & S.key.notna()])  # up1 の学習に行が残る構造の key
train_keys = set(S.key.dropna())
x_fp = RO._fps(X.smiles_orig.tolist())
x_is_struct = (X.holdout == 'struct').to_numpy()


def n_clusters(fp):
    par = list(range(len(fp)))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(fp)):
        for j, s in enumerate(DataStructs.BulkTanimotoSimilarity(fp[i], fp[i + 1:])):
            if s >= TC:
                a, b = f(i), f(i + 1 + j)
                if a != b:
                    par[max(a, b)] = min(a, b)
    return len({f(i) for i in range(len(fp))})


def panel(names):
    t = pd.concat([pd.read_parquet(D / f'p134/feat/{n}.parquet', columns=['molecule_id', 'key', 'smiles', 'y'])
                   for n in names])
    n_mol = t.molecule_id.nunique()
    t = t[t.y].drop_duplicates('molecule_id').reset_index(drop=True)  # y は表を作った段で casmi.metric の key で付けた正解の印
    return n_mol, t


_T = {}  # 組ごとの分子の表 (bin・tc の列つき)。K-skew の gate 0 が runpy で読む (出力の json は変わらない)


def count(names):
    n_mol, t = panel(names)
    _T[tuple(names)] = t
    assert len(t) > 0, '正解の行が 1 つも無い'
    fp = RO._fps(t.smiles.tolist())
    mx_all, mx_struct = [], []
    for q in fp:
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(q, x_fp))
        mx_all.append(s.max())
        mx_struct.append(s[x_is_struct].max())
    t['tc_all'] = mx_all
    t['tc_struct'] = mx_struct
    ks = t.key.isin(key_struct)
    kq = t.key.isin(key_query) & ~ks
    near = ~ks & ~kq & (t.tc_all >= TC)
    none = ~ks & ~kq & ~near
    t['bin'] = np.select([ks, kq, near], ['key_struct', 'key_query', 'tc_only'], 'none')
    in_train = t.key.isin(train_keys)
    kept = t.key.isin(keep_keys)
    out = dict(
        n_mol=int(n_mol), n_truth_in_candidates=int(len(t)),
        key_struct=int(ks.sum()), key_query=int(kq.sum()), tc_only=int(near.sum()), none=int(none.sum()),
        tc_only_near_struct=int((near & (t.tc_struct >= TC)).sum()),
        key_in_guard_external=int(t.key.isin(key_guard).sum()),
        truth_key_in_train=int(in_train.sum()), truth_key_kept_in_up1=int(kept.sum()),
        none_kept_in_up1=int((none & kept).sum()), tc_only_kept_in_up1=int((near & kept).sum()),
        key_query_kept_in_up1=int((kq & kept).sum()),
        in_fragnet_jh_excl={b: int((t.key.isin(JH) & (t.bin == b)).sum()) for b in sorted(t.bin.unique())},
        key_query_kind=t[kq].key.map(qu.drop_duplicates('key').set_index('key').excl_kind).value_counts().to_dict(),
        key_query_rows_kept_quantiles={str(q): float(np.quantile(t[kq].key.map(qu.groupby('key').n_keep.sum()), q))
                                       for q in (0.0, 0.25, 0.5, 0.75)} if kq.any() else {},
        clusters={b: int(n_clusters([fp[i] for i in np.flatnonzero((t.bin == b).to_numpy())])) for b in t.bin.unique()},
        tc_all_quantiles={str(q): round(float(np.quantile(t.tc_all, q)), 3) for q in (0.5, 0.9, 0.95, 0.99)},
        tc_ge={str(c): int((~ks & ~kq & (t.tc_all >= c)).sum()) for c in (0.7, 0.8, 0.85, 0.9)},
    )
    assert out['key_struct'] + out['key_query'] + out['tc_only'] + out['none'] == len(t)
    return out


res = dict(
    script='scripts/p137/gate0_overlap_pre.py', roles='roles_v1', tc_line=TC,
    excluded=dict(rows=int((SP.excl != '').sum()), structs=int(len(X)), struct_holdout=int(len(st)), partial_holdout=int(len(qu)), partial_kind=qu.excl_kind.value_counts().to_dict(),
                  key_struct=len(key_struct), key_query=len(key_query), key_guard_external=len(key_guard)),
    mm2a=count(['mm2a_0', 'mm2a_1', 'mm2a_2']),
    mb32=count(['mb32']),
)
print(json.dumps(res, indent=1, ensure_ascii=False))
if len(sys.argv) > 1:
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n')
