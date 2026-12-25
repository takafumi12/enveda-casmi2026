"""PROP-128 p128-rule の値の確かめ (記述、規則は変えない)。H の OOF の C2a の δ − β″_abs (−0.148) が作りの誤りでないかを見る:
(1) DB の候補 (e1_raw が在る行) だけの中の正解の順位 (δ・β″_abs の 8 seed 平均の確率) と 1 位が DB の候補の割合
(2) δ の e1__ 列と β″_abs の e1_raw の対応 (問いの中の Spearman、線形の R²) = 行・列のずれの検査
(3) 単独の点 (e1_raw・δ_thin の OOF・fz) で DB の中の MRR
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p128_rulecheck.py → experiments/evidence/p128-rule/rulecheck.json"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd  # noqa: E402
import p128_fit as F  # noqa: E402
P = F.P
X, base, cnt = P.h_table()
o = pickle.load(open(os.path.join(F.OUT, 'oof.pkl'), 'rb'))
assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
X['thin'] = o['raw_thin']
indb = X.e1_raw.notna()
lay = X[base].drop_duplicates('qid').set_index('qid').layer
res = dict(prop='PROP-128', stage='p128-rule の値の確かめ (記述)', arms={}, single={}, align={})
for a in ('delta', 'b2_abs'):
    pr = np.mean([o['oof'][a][s][0] for s in o['oof'][a]], axis=0)
    D = pd.DataFrame(dict(q=X.qid, s=pr, a=X.A_a_rank, k=X.mkey.fillna('#' + X.key), y=X.y, db=indb))[base]
    D = D.sort_values(['q', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['q', 'k'], keep='first')
    D['pos'] = D.groupby('q').cumcount() + 1
    top = D[D.pos == 1].set_index('q')
    t = D[D.y].groupby('q').agg(pos=('pos', 'min'), db=('db', 'max'))
    Ddb = D[D.db].copy(); Ddb['pos'] = Ddb.groupby('q').cumcount() + 1
    tdb = Ddb[Ddb.y].groupby('q').pos.min()
    res['arms'][a] = {}
    for ly in ('C1', 'C2a', 'C2b'):
        qs = lay.index[lay == ly]; tt = t.reindex(qs); rdb = tdb.reindex(qs)
        res['arms'][a][ly] = dict(n=len(qs), mrr=float(np.where(tt.pos <= 25, 1 / tt.pos, 0).mean()),
                                  top1_db=float(top.db.reindex(qs).mean()), truth_db=float(tt.db.mean()),
                                  n_truth_db=int(rdb.notna().sum()),
                                  mrr_within_db=float(np.where(rdb <= 25, 1 / rdb, 0)[rdb.notna().values].mean()) if rdb.notna().any() else None)
B = X[base & indb].copy()


def wsp(a, b):
    r = [g[a].rank().corr(g[b].rank()) for _, g in B.groupby('qid') if len(g) >= 5 and g[a].nunique() > 1 and g[b].nunique() > 1]
    return dict(median=float(np.median(r)), n_q=len(r))


for c in ['thin', 'e1__fz', 'e1__fp_ll', 'e1__ap', 'e1__lib_max', 'e1__fr_int']:
    res['align'][f'spearman_e1_raw~{c}'] = wsp('e1_raw', c)
E1 = F.e1cols(X.columns)
Z = np.c_[B[E1].fillna(0).values, np.ones(len(B))]; yv = B.e1_raw.values
coef, *_ = np.linalg.lstsq(Z, yv, rcond=None)
res['align']['r2_e1_raw~linear(e1__121)'] = float(1 - np.var(yv - Z @ coef) / np.var(yv))


def mrr_within(col, ly):
    D = B[B.qid.isin(set(lay.index[lay == ly]))][['qid', col, 'A_a_rank', 'mkey', 'key', 'y']].copy()
    D['k'] = D.mkey.fillna('#' + D.key)
    D = D.sort_values(['qid', col, 'A_a_rank'], ascending=[True, False, True], kind='stable').drop_duplicates(['qid', 'k'])
    D['pos'] = D.groupby('qid').cumcount() + 1
    t = D[D.y].groupby('qid').pos.min()
    return float(np.where(t <= 25, 1 / t, 0).mean())


for col in ['e1_raw', 'thin', 'fz']:
    res['single'][col] = {ly: mrr_within(col, ly) for ly in ('C1', 'C2a')}
t123 = json.load(open(os.path.join(F.ROOT, 'experiments/evidence/p123-rule/trees.json')))['arms']['b2_abs']['h_oof']
pc2 = json.load(open(os.path.join(F.ROOT, 'experiments/evidence/p123-s0/pc2.json')))['arms']['b2_abs']['pc2_mean']
R = json.load(open(os.path.join(F.EVR, 'rules.json')))
res['identity'] = dict(b2_abs_h_oof_p123_seed7={k: v['mrr'] for k, v in t123.items()}, b2_abs_h_oof_8seed=R['h_oof']['mrr']['b2_abs'],
                       pc2_p123=pc2, pc2_p128=R['layer_marker']['b2_abs']['jnp_c1']['pc2_mean'],
                       pc2_equal=bool(abs(pc2 - R['layer_marker']['b2_abs']['jnp_c1']['pc2_mean']) < 1e-12))
out = os.path.join(F.EVR, 'rulecheck.json')
assert not os.path.exists(out)
json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False)[:3000])
