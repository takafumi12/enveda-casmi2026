"""PROP-121: 頭 4 本 (lightgbm 4.7.0 で学び text で保存) を別の版の lightgbm で読み、A′ の A_a と比べる (Kaggle の image は 4.6.0 = p035 probe の log)。
使い方: <venv の python> scripts/p121_lgbver.py <out.json> [lane ...]"""
import json, os, sys
import numpy as np, pandas as pd
import lightgbm as lgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from a121 import head as AH
out = sys.argv[1]; lanes = sys.argv[2:] or ['e180_400', 'mb32', 'jnp_c1']
B, got = AH.load_heads(os.path.join(ROOT, 'data/processed/p121/head'))
res = {'lightgbm': lgb.__version__, 'head_sha': {str(k): v for k, v in got.items()}, 'lanes': {}}
for ln in lanes:
    A = pd.read_parquet(os.path.join(ROOT, f'data/processed/p121/a0/A/{ln}.parquet'))
    a = AH.score(A, B)
    d = np.abs(a.astype(np.float64) - A.A_a.values.astype(np.float64))
    br = AH.bounds(A.molecule_id.values); rk = AH.rank_within(a, br)
    res['lanes'][ln] = {'n_rows': int(len(A)), 'max_abs_diff': float(d.max()), 'n_diff_gt_1e-6': int((d > 1e-6).sum()),
                        'n_rank_diff': int((rk != A.A_a_rank.values).sum())}
    print(ln, res['lanes'][ln])
json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
