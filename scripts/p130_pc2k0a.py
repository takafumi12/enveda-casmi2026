"""PROP-130 §3.4 条件 2 の P(C2) を K0a の器 (A の段の 17 列の分子の集約・層の判別器) で、腕の実際の学習の問い (ranks.pkl の qids) で読む。
司令の判断 (§10 2026-11-05、s1 の値の前)。出力 experiments/evidence/p130-s1/pc2_k0a.json"""
import json, os, pickle, sys
sys.path.insert(0, os.getcwd() + '/scripts'); sys.path.insert(0, os.getcwd() + '/src')
import numpy as np, pandas as pd
import p130_k0 as K
P = K.P
RK = pickle.load(open('/path/to/enveda/data/processed/p130/pred/ranks.pkl', 'rb'))['qids']
Q, A, cnt = K.j_queries()
X, base, c = P.h_table(); assert c == {'C1': 250, 'C2a': 654, 'C2b': 239}
# identity (K0a と同じ)
AH_abs, mH_abs = P.agg_feats(X, base, P.F_ABS)
J0 = pd.read_parquet(os.path.join(K.FEAT120_ORIG, 'jnp_c1.parquet')); J0['molecule_id'] = J0.molecule_id.astype(str)
AJ0 = K.agg_all(J0, P.F_ABS)[AH_abs.columns]
pj = np.mean([1 - K.clf(AH_abs, (mH_abs.layer == 'C1').values, None, sd).predict(AJ0) for sd in (7, 17, 27)], 0)
assert abs(pj.mean() - 0.6437162859584371) < 1e-9, pj.mean()
AH, mH = P.agg_feats(X, base, K.COLS17)
hq = set(AH.index)
JN = {}
J = pd.read_parquet(os.path.join(K.FEAT, 'jnp_c1.parquet')); J['molecule_id'] = J.molecule_id.astype(str); JN['jnp_c1'] = K.agg_all(J, K.COLS17)[AH.columns]
XC = pd.read_parquet(os.path.join(K.FEAT, 'j_c1np.parquet')); XC['molecule_id'] = XC.molecule_id.astype(str); JN['j_c1np'] = K.agg_all(XC, K.COLS17)[AH.columns]
assert all(len(v) == 250 for v in JN.values())
out = dict(note='K0a の器 (p130_k0.k0a の clf・agg_feats・17 列・seed 7/17/27) を腕の実際の学習の問い (ranks.pkl の qids) で学ぶ。主 = 層の重み・jnp_c1',
           h_qid_match=None, arms={}, diff={})
PJ = {}
for arm in ('delta', 'delta_J', 'delta_Ja'):
    qs = RK[arm]
    hs = [q for q in qs if q.split(':')[0] in ('h', 'h_c1')]
    parts_A, parts_m = [AH], [mH[['layer']]]
    nby = {}
    for l in ('j_alt', 'j_e180', 'j_c1x'):
        ms = [q.split(':', 1)[1] for q in qs if q.split(':')[0] == l]
        if not ms: continue
        keep = set(Q[l].index[Q[l].keep]); assert set(ms) <= keep, (arm, l, len(set(ms) - keep))
        F = A[l][A[l].molecule_id.isin(set(ms))].copy()
        F['qid'] = l + ':' + F.molecule_id; F['layer'] = F.molecule_id.map(Q[l].layer); F['f'] = -1
        Aj, mj = P.agg_feats(F, pd.Series(True, index=F.index), K.COLS17); assert len(Aj) == len(ms), (arm, l)
        parts_A.append(Aj[AH.columns]); parts_m.append(mj[['layer']])
    assert len(hs) == len(AH) == 1143, (len(hs), len(AH))
    Atr = pd.concat(parts_A); mtr = pd.concat(parts_m); assert len(Atr) == len(qs), (arm, len(Atr), len(qs))
    y = (mtr.layer == 'C1').values
    r = dict(n_q=int(len(Atr)), n_by_layer={k: int(v) for k, v in mtr.layer.value_counts().items()})
    for wn in ('layer_w', 'unw'):
        w = K.wvec(mtr) if wn == 'layer_w' else None
        ms_ = [K.clf(Atr, y, w, sd) for sd in (7, 17, 27)]
        for k, AJ in JN.items():
            p = np.array([1 - m.predict(AJ) for m in ms_]); PJ[(arm, wn, k)] = p.mean(0)
            r[f'{wn}|{k}'] = dict(pc2_mean=float(p.mean()), pc2_by_seed=[float(v) for v in p.mean(1)])
    out['arms'][arm] = r
    print(arm, json.dumps(r, ensure_ascii=False)[:600], flush=True)
for b in ('delta_J', 'delta_Ja'):
    for wn in ('layer_w', 'unw'):
        for k in JN:
            d = PJ[(b, wn, k)] - PJ[('delta', wn, k)]; lo, hi = K.boot_mean_diff(d)
            out['diff'][f'{b}-delta|{wn}|{k}'] = dict(d=float(d.mean()), lo=lo, hi=hi, frac_up=float((d > 0).mean()))
prim = out['diff']['delta_J-delta|layer_w|jnp_c1']
out['cond2'] = dict(pc2_diff=prim['d'], over_003=bool(prim['d'] > 0.03), note='条件 2 = P(C2) 差 > +0.03 かつ J-c1np の上端 < 0')
os.makedirs(os.getcwd() + '/experiments/evidence/p130-s1', exist_ok=True)
json.dump(out, open(os.getcwd() + '/experiments/evidence/p130-s1/pc2_k0a.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out['diff'], ensure_ascii=False, indent=0))
