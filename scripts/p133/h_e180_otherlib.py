"""enveda-180 で別の library も持つ構造 (timsTOF の C1 の材料) の library の内訳と、構造ごとに外すと抜ける train の行 (.venv、CPU 2、PROP-133 の改訂の起案)。usage: cd <repo>; scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p133/h_e180_otherlib.py"""
import pandas as pd, numpy as np, os
PR = os.path.realpath('data') + '/processed'; S = PR + '/splits/split_v2'
g = pd.read_parquet(S + '/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key']).drop_duplicates('group_id')
r = pd.read_parquet(S + '/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib'])
H = set(pd.read_parquet(PR + '/p096/h_set.parquet').metric_key); MSG = set(pd.read_parquet(PR + '/p003/msg_keys.parquet').key)
r = r[r.fold.astype(str).isin(list('01234'))]
gi = g[~g.metric_key.isin(H) & ~g.metric_key.isin(MSG)]
libs = r.groupby('group_id').ingest_lib.agg(set)
e = libs[libs.map(lambda s: 'enveda-180' in s and len(s) >= 2)]
e = e[e.index.isin(set(gi.group_id))]
print('other-lib e180', len(e))
from collections import Counter
c = Counter(l for s in e for l in s if l != 'enveda-180'); print(c.most_common())
rows = r[r.group_id.isin(set(e.index))]; print('rows', len(rows), len(rows) / len(r), rows.ingest_lib.value_counts().to_dict())
print('np q', np.percentile(g.set_index('group_id').np_score.reindex(e.index).dropna(), [10, 50, 90]))
