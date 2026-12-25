"""PROP-129 段 3 の単体の検査 (CPU、smoke の前): upload する木 (casmi26-p129-c) の c129・重み 8 本を手元の lane の表 (p129/feat) に掛け、
(u1) relx の主 10 列を NB と同じ呼び方 (入力 6 列 + grp) で作り直すと保存の rx__ (float32) と全行一致 (NaN の位置も)
(u2) 8 本の raw が p129/pred の deltaLR (段 2 の判定に使った値) と一致 (差 ≤ 1e-12)
(u3) c129.agg.agg_scores の点が p129_fit の段 2 と同じ式
出力 experiments/evidence/p129-smoke/unit.json。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p129_unit.py
"""
import json, os, pickle, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
TREE = os.path.join(PR, 'kaggle_assets/casmi26-p129-c/casmi26-p129-c')
sys.dont_write_bytecode = True   # upload する木に __pycache__ を作らない (smoke 2 回目の CHAIN_FAILED の原因 = この import)
sys.path.insert(0, TREE)
import c129  # noqa: E402
from c129 import agg  # noqa: E402
import lightgbm as lgb  # noqa: E402
assert os.path.realpath(c129.__file__).startswith(TREE), c129.__file__
FJ = json.load(open(os.path.join(TREE, 'features.json')))
B = [lgb.Booster(model_file=os.path.join(TREE, 'models', f'deltaLR_s{s}.txt')) for s in FJ['seeds']]
res = {}
for t in ('mb32', 'e180_400', 'jnp_c1', 'j_c1x'):
    F = pd.read_parquet(os.path.join(PR, 'p129/feat', f'{t}.parquet'))
    m = F.molecule_id.astype(str).values
    IN = pd.DataFrame({'_m129': m, **{c: F[c].values for c in ('A_a', 'e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score', 'gl', 'ice')}})
    RX = c129.relx(IN, grp='_m129', parts=('main',))
    u1 = {}
    for c in c129.R_MAIN:
        a = RX[c].astype('float32').values; b = F[c].values.astype('float32')
        u1[c] = int(((np.isnan(a) != np.isnan(b)) | (~np.isnan(a) & (a != b))).sum())
    X = F[FJ['feats']].copy()
    for c in c129.R_MAIN:
        X[c] = RX[c].astype('float32').values
    raws = np.array([b.predict(X, raw_score=True) for b in B])
    loc = np.array([pickle.load(open(os.path.join(PR, 'p129/pred', f'deltaLR_s{s}.pkl'), 'rb'))['P'][t] for s in FJ['seeds']])
    assert loc.shape == raws.shape, (loc.shape, raws.shape)
    s, r = agg.agg_scores('lambdarank', m, raws)
    s0, _ = agg.agg_scores('lambdarank', m, loc)
    res[t] = dict(rows=len(F), u1_mismatch=u1, u2_max_abs=float(np.abs(raws - loc).max()), u3_max_abs=float(np.abs(s - s0).max()), s_eq_r=bool((s == r).all()))
    print(t, json.dumps(res[t]), flush=True)
ok = all(sum(v['u1_mismatch'].values()) == 0 and v['u2_max_abs'] <= 1e-12 and v['u3_max_abs'] <= 1e-12 and v['s_eq_r'] for v in res.values())
res['pass'] = ok
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p129-smoke'), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, 'experiments/evidence/p129-smoke/unit.json'), 'w'), indent=1)
print('PASS' if ok else 'FAIL')
