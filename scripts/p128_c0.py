"""PROP-128 段 3 (.venv、CPU 16 コア ~10 分): まとめた δ の 8 本を text で保存し、NB の部品 (src/c128/nb.py) と保存の重みを手元の値と照合する。
規則は experiments/evidence/p128-rule/rules.json (凍結)、θ は experiments/evidence/p128-s1/s1.json (q50 = 1.9543314552835986)。

  (a) δ 8 seed を p128_fit.train (rules の arms.delta: 150 列・単調・木 251・rows base) で学び直し text で保存
      → 読み直しの予測 = 学習直後の予測 (差 0)・読み直しの重みの seed ごとの順位 = 保存の p128/pred/ranks.pkl (11 set、全分子)
  (b) まとめた C (s̄ = 確率の平均で並べ、r̄ = raw の平均で守りの差、SMILES の無い行を除く) と δ+守り (θ q50) の RR
      = p128-s1b の分子ごとの表 (data/processed/p128/s1b/per_mol9.parquet の dA・dAg、9 lane) で全分子一致
  (c) NB の部品の parity: 9 lane で c128.nb.e1_attach + m6 を注入の出力 (p111_feats.pkl) と β″_abs の表に掛けた値
      = δ の表 (data/processed/p128/feat/<lane>.parquet) の e1__ 121 列・M6・e1_ok (NaN の位置も含めビット一致)
  (d) smoke の照合の参照: 9 lane の行ごとの s̄・r̄・守りの位置 → data/processed/p128/c0/ref/<lane>.parquet (git 外)
出力: experiments/evidence/p128-c0/identity.json (集計だけ)、data/processed/p128/c0/{models/delta_s<seed>.txt, features.json, ref/}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p128_c0.py
"""
import hashlib, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_fit as Q  # noqa: E402  (P.FEAT120 = p128/feat に差し替わる)
import p128_table as TB  # noqa: E402
from c127.guard import ranked_table, guard  # noqa: E402
import c128  # noqa: E402
from c128 import nb as CN  # noqa: E402

P, FT, PR = Q.P, Q.FT, Q.PR
EV = os.path.join(ROOT, 'experiments/evidence/p128-c0')
OUT = os.path.join(PR, 'p128/c0')
MOD = os.path.join(OUT, 'models')
SEEDS = P.SEEDS8
SETS = Q.LANES9 + ['j_c1np', 'j_c1x']
THETA_LABEL = 'q50'
T0 = time.time()


def log(*a):
    print(f'[p128 c0 {time.time()-T0:.0f}s]', *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def tpos_of(Rt, mids):
    t = Rt[Rt.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def stage_c():
    """NB の部品の parity (9 lane)"""
    R = json.load(open(os.path.join(Q.EVR, 'rules.json')))
    feats = R['arms']['delta']['feats']
    e1 = CN.e1_names(feats)
    out = {}
    for l in Q.LANES9:
        T = TB.base_table(l).reset_index(drop=True)
        rec, cols, _rk = TB.recs(l)
        Rn = {m: (ok, M) for m, (ok, ks, M) in rec.items()}
        D = CN.m6(CN.e1_attach(T, Rn, cols, e1))
        ref = pd.read_parquet(os.path.join(Q.FEAT, f'{l}.parquet'))
        assert len(ref) == len(D) and (ref.molecule_id.astype(str).values == D.molecule_id.astype(str).values).all()
        cc = ['e1__' + c for c in e1] + CN.M6
        bad = {}
        for c in cc:
            a, b = D[c].values.astype(np.float32), ref[c].values.astype(np.float32)
            n = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
            if n:
                bad[c] = n
        okne = int((D.e1_ok.values != ref.e1_ok.values).sum())
        out[l] = dict(rows=int(len(D)), cols=len(cc), bad_cols=bad, e1_ok_mismatch=okne)
        log('parity', l, out[l])
    return out, feats


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(MOD, exist_ok=True); os.makedirs(os.path.join(OUT, 'ref'), exist_ok=True)
    import lightgbm as lgb
    R = json.load(open(os.path.join(Q.EVR, 'rules.json')))
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1/s1.json')))
    assert s1['guard']['theta_sel'] == THETA_LABEL
    theta = float(s1['guard']['theta_value'])
    assert theta == R['theta']['grid'][R['theta']['labels'].index(THETA_LABEL)]
    c = R['arms']['delta']
    feats, mono, NT = c['feats'], c['mono'], int(c['n_trees'])
    assert len(feats) == 150 and NT == 251 and c['rows'] == 'base'
    # (c) 部品の parity を先に (学習より軽い)
    parity, _ = stage_c()
    # (a) 学び直し・保存・読み直し
    X, base, cnt = P.h_table()
    assert cnt == R['train']['queries']['base']
    T = X[base].reset_index(drop=True)
    K = pickle.load(open(os.path.join(PR, 'p128/pred/ranks.pkl'), 'rb'))
    rk = K['rk']
    FL = {}
    for l in SETS:
        F = pd.read_parquet(os.path.join(Q.FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        FL[l] = F
    PRED = {l: dict(prob=[], raw=[]) for l in FL}
    S0, reload, msha = {}, {}, {}
    for sd in SEEDS:
        bst = Q.train(T, feats, mono, sd, NT)
        assert bst.current_iteration() == NT
        mp = os.path.join(MOD, f'delta_s{sd}.txt')
        bst.save_model(mp)
        msha[sd] = sha256(mp)
        b2 = lgb.Booster(model_file=mp)
        assert b2.feature_name() == feats and b2.current_iteration() == NT
        for l, F in FL.items():
            Xf = F[feats]
            pr, rw = bst.predict(Xf), bst.predict(Xf, raw_score=True)
            pr2, rw2 = b2.predict(Xf), b2.predict(Xf, raw_score=True)
            reload[f'{l}|{sd}'] = float(max(np.abs(pr - pr2).max(), np.abs(rw - rw2).max()))
            PRED[l]['prob'].append(pr2); PRED[l]['raw'].append(rw2)
            t = FT.ranks(F, pr2)
            mids = sorted(F.molecule_id.unique())
            got = t.reindex(mids).fillna(0).astype(int).values
            ref = np.array([rk[('delta', sd)].get((l, m), 0) for m in mids])
            S0[f'{l}|{sd}'] = int((got != ref).sum())
        log('seed', sd, 'S0 不一致', sum(v for k, v in S0.items() if k.endswith(f'|{sd}')),
            'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
    # (b) まとめた C と守り (SMILES の無い行を除く = NB の作り) を s1b の dA・dAg と照合、(d) 参照の表
    S9 = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet')); S9['molecule_id'] = S9.molecule_id.astype(str)
    agg, fire = {}, {}
    for l in Q.LANES9:
        F = FL[l]
        pr, rw = np.vstack(PRED[l]['prob']), np.vstack(PRED[l]['raw'])
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=pr.mean(0), r=rw.mean(0), a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                              e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values, _row=np.arange(len(F))))
        Rt = ranked_table(D)
        Xg, info = guard(Rt, theta)
        mids = sorted(F.molecule_id.unique())
        pc, pg = dict(zip(mids, tpos_of(Rt, mids))), dict(zip(mids, tpos_of(Xg, mids)))
        S = S9[S9.lane == l]
        rr = lambda p: 1.0 / p if p > 0 else 0.0  # noqa: E731
        mc = int(sum(abs(rr(pc[m]) - v) > 1e-12 for m, v in zip(S.molecule_id, S.dA)))
        mg = int(sum(abs(rr(pg[m]) - v) > 1e-12 for m, v in zip(S.molecule_id, S.dAg)))
        agg[l] = dict(n=int(len(S)), mismatch_dA=mc, mismatch_dAg=mg, fire=int(info.fire.sum()))
        fire[l] = int(info.fire.sum())
        posc = Rt.set_index(['m', 'k']).pos; posg = Xg.set_index(['m', 'k']).pos
        ref = F[['molecule_id', 'key', 'mkey', 'smiles', 'e1_rank', 'A_a_rank']].copy()
        ref['s'], ref['r'] = D.s.values, D.r.values
        mk = list(zip(D.m, D.k))
        ref['pos_c'] = [posc.get(t, 0) if not pd.isna(s) and s != '' else 0 for t, s in zip(mk, D.smiles)]
        ref['pos_g'] = [posg.get(t, 0) if not pd.isna(s) and s != '' else 0 for t, s in zip(mk, D.smiles)]
        ref.to_parquet(os.path.join(OUT, 'ref', f'{l}.parquet'), index=False)
        log('agg', l, agg[l])
    json.dump(dict(prop='PROP-128', arm='delta', feats=feats, n_trees=NT, seeds=SEEDS, theta=theta, theta_label=THETA_LABEL,
                   e1_names=CN.e1_names(feats), m6=CN.M6, models={f'delta_s{sd}.txt': msha[sd] for sd in SEEDS}),
              open(os.path.join(OUT, 'features.json'), 'w'), indent=1)
    idn = dict(prop='PROP-128', stage='p128-c0 (段 3: まとめた δ の保存と NB の部品の照合)', c128_version=c128.VERSION,
               queries=cnt, n_train_rows=int(len(T)), n_trees=NT, n_feats=len(feats), theta=theta,
               S0=dict(n_mismatch=int(sum(S0.values())), n_cells=len(S0), by={k: v for k, v in S0.items() if v}, pass_=bool(sum(S0.values()) == 0)),
               reload=dict(max_abs=float(max(reload.values())), pass_=bool(max(reload.values()) == 0.0)),
               agg=dict(by=agg, pass_=all(v['mismatch_dA'] == 0 and v['mismatch_dAg'] == 0 for v in agg.values())),
               parity=dict(by=parity, pass_=all(not v['bad_cols'] and v['e1_ok_mismatch'] == 0 for v in parity.values())),
               models={str(sd): dict(path=os.path.relpath(os.path.join(MOD, f'delta_s{sd}.txt'), ROOT), sha256=msha[sd]) for sd in SEEDS},
               features_json_sha256=sha256(os.path.join(OUT, 'features.json')), lightgbm=lgb.__version__,
               num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '0')), secs=round(time.time() - T0, 1))
    json.dump(idn, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('identity', {k: idn[k]['pass_'] for k in ('S0', 'reload', 'agg', 'parity')})
    assert all(idn[k]['pass_'] for k in ('S0', 'reload', 'agg', 'parity')), 'identity が通らない'


if __name__ == '__main__':
    main()
