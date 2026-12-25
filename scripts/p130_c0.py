"""PROP-130 の LB の段の前半 (.venv、CPU 16 コア ~15 分): まとめた δ_J の 8 本を text で保存し、手元の順位と照合する (p128_c0 の型)。
規則は experiments/evidence/p130-rule/rules.json (凍結、arms.delta_J: 150 列・単調・木 370)、θ は experiments/evidence/p130-s1/s1.json
(guard.theta_sel = q50 = 1.8899601718792158)。学習の問いは p130_fit.build() の sel['delta_J'] (H ∪ J の主、3,035 問い)。

  (a) δ_J 8 seed を p128_fit.train で学び直し text で保存 → 読み直しの予測 = 学習直後の予測 (差 0)・読み直しの重みの seed ごとの順位
      = 保存の data/processed/p130/pred/ranks.pkl の rk[('delta_J', seed)] (p130_fit の SETS_EVAL 13 set、全分子)
  (b) まとめた C (s̄ = 確率の平均で並べ、r̄ = raw の平均で守りの差、SMILES の無い行を除く = NB の作り) と δ_J+守り (θ q50) の RR
      = p130-s1b の分子ごとの表 (data/processed/p130/s1b/per_mol9.parquet の dJE・dJEg、9 lane) で全分子一致
  (c) NB の部品 (c128.nb の e1_attach・m6) の parity は δ と同じ lane の表 (p128/feat) なので p128-c0 の identity.json を引く (走らせない)
  (d) smoke の照合の参照: 9 lane の行ごとの s̄・r̄・守りの位置 → data/processed/p130/c0/ref/<lane>.parquet (git 外)
出力: experiments/evidence/p130-c0/identity.json (集計だけ)、data/processed/p130/c0/{models/delta_J_s<seed>.txt, features.json, ref/}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p130_c0.py
"""
import hashlib, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p130_fit as J  # noqa: E402  (p128_fit の器を H ∪ J に向ける)
from c127.guard import ranked_table, guard  # noqa: E402
import c128  # noqa: E402
from c128 import nb as CN  # noqa: E402

F8 = J.F8; P = J.P; PR = J.PR
EV = os.path.join(ROOT, 'experiments/evidence/p130-c0')
OUT = os.path.join(PR, 'p130/c0')
MOD = os.path.join(OUT, 'models')
ARM = 'delta_J'
THETA_LABEL = 'q50'
T0 = time.time()


def log(*a):
    print(f'[p130 c0 {time.time()-T0:.0f}s]', *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def tpos_of(Rt, mids):
    t = Rt[Rt.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def main():
    assert not J.SMOKE
    assert not os.path.exists(os.path.join(EV, 'identity.json')), 'identity.json は書き済み (上書きしない)'
    os.makedirs(EV, exist_ok=True); os.makedirs(MOD, exist_ok=True); os.makedirs(os.path.join(OUT, 'ref'), exist_ok=True)
    import lightgbm as lgb
    R = json.load(open(os.path.join(J.EVR, 'rules.json')))
    assert not R['smoke']
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-s1/s1.json')))
    assert s1['lb_arm']['arm'] == ARM and s1['guard']['theta_sel'] == THETA_LABEL
    theta = float(s1['guard']['theta_value'])
    assert theta == R['theta']['grid'][R['theta']['labels'].index(THETA_LABEL)]
    NT = int(R['arms'][ARM]['n_trees'])
    assert NT == 370
    B = J.build()
    F_D, X, sel = B['F_D'], B['X'], B['sel']
    assert F_D == R['features']['delta'] and len(F_D) == 150
    mv = F8.mono_vec(F_D)
    assert mv == R['features']['mono']
    T = X[sel[ARM]].reset_index(drop=True)
    nq = T.groupby('layer').qid.nunique().to_dict()
    log('学習の問い', nq, '行', len(T))
    K = pickle.load(open(os.path.join(PR, 'p130/pred/ranks.pkl'), 'rb'))
    rk, seeds = K['rk'], K['seeds']
    assert seeds == P.SEEDS8
    assert sorted(K['qids'][ARM]) == sorted(T.qid.unique()), '学習の問いが段 2 と違う'
    FL = {}
    for l in J.SETS_EVAL:
        F = pd.read_parquet(os.path.join(PR, J.SET_SRC[l] + '.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), l
        FL[l] = F
    PRED = {l: dict(prob=[], raw=[]) for l in FL}
    S0, reload, msha = {}, {}, {}
    for sd in seeds:
        bst = F8.train(T, F_D, mv, sd, NT)
        assert bst.current_iteration() == NT
        mp = os.path.join(MOD, f'{ARM}_s{sd}.txt')
        bst.save_model(mp)
        msha[sd] = sha256(mp)
        b2 = lgb.Booster(model_file=mp)
        assert b2.feature_name() == F_D and b2.current_iteration() == NT
        for l, F in FL.items():
            Xf = F[F_D]
            pr, rw = bst.predict(Xf), bst.predict(Xf, raw_score=True)
            pr2, rw2 = b2.predict(Xf), b2.predict(Xf, raw_score=True)
            reload[f'{l}|{sd}'] = float(max(np.abs(pr - pr2).max(), np.abs(rw - rw2).max()))
            PRED[l]['prob'].append(pr2); PRED[l]['raw'].append(rw2)
            t = F8.FT.ranks(F, pr2)
            mids = sorted(F.molecule_id.unique())
            got = t.reindex(mids).fillna(0).astype(int).values
            ref = np.array([rk[(ARM, sd)].get((l, m), 0) for m in mids])
            assert len(mids) == len(K['mids'][l]) and mids == list(K['mids'][l]), (l, '分子が段 2 と違う')
            S0[f'{l}|{sd}'] = int((got != ref).sum())
        log('seed', sd, 'S0 不一致', sum(v for k, v in S0.items() if k.endswith(f'|{sd}')),
            'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
    # (b) まとめた C と守り (NB の作り) を s1b の dJE・dJEg と照合、段 2 の ENS (SMILES の無い行を残す作り) とも照合、(d) 参照の表
    S9 = pd.read_parquet(os.path.join(PR, 'p130/s1b/per_mol9.parquet')); S9['molecule_id'] = S9.molecule_id.astype(str)
    iq = R['theta']['labels'].index(THETA_LABEL)
    rr = lambda p: 1.0 / p if p > 0 else 0.0  # noqa: E731
    agg = {}
    for l in J.SETS_EVAL:
        F = FL[l]
        pr, rw = np.vstack(PRED[l]['prob']), np.vstack(PRED[l]['raw'])
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=pr.mean(0), r=rw.mean(0), a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                              e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values, _row=np.arange(len(F))))
        Rt = ranked_table(D)
        Xg, info = guard(Rt, theta)
        mids = sorted(F.molecule_id.unique())
        pc, pg = dict(zip(mids, tpos_of(Rt, mids))), dict(zip(mids, tpos_of(Xg, mids)))
        e_c = int(sum(pc[m] != K['ENS'][ARM].get((l, m), 0) for m in mids))
        e_g = int(sum(pg[m] != K['ENS'][ARM + '_guard_all'].get((iq, l, m), 0) for m in mids))
        a = dict(n=len(mids), ens_c_mismatch=e_c, ens_g_mismatch=e_g, fire=int(info.fire.sum()))
        if l in F8.LANES9:
            S = S9[S9.lane == l]
            assert len(S) == len(mids)
            a['mismatch_dJE'] = int(sum(abs(rr(pc[m]) - v) > 1e-12 for m, v in zip(S.molecule_id, S.dJE)))
            a['mismatch_dJEg'] = int(sum(abs(rr(pg[m]) - v) > 1e-12 for m, v in zip(S.molecule_id, S.dJEg)))
            posc = Rt.set_index(['m', 'k']).pos; posg = Xg.set_index(['m', 'k']).pos
            ref = F[['molecule_id', 'key', 'mkey', 'smiles', 'e1_rank', 'A_a_rank']].copy()
            ref['s'], ref['r'] = D.s.values, D.r.values
            mk = list(zip(D.m, D.k))
            ref['pos_c'] = [posc.get(t, 0) if not pd.isna(s) and s != '' else 0 for t, s in zip(mk, D.smiles)]
            ref['pos_g'] = [posg.get(t, 0) if not pd.isna(s) and s != '' else 0 for t, s in zip(mk, D.smiles)]
            ref.to_parquet(os.path.join(OUT, 'ref', f'{l}.parquet'), index=False)
        agg[l] = a
        log('agg', l, a)
    json.dump(dict(prop='PROP-130', arm=ARM, feats=F_D, n_trees=NT, seeds=seeds, theta=theta, theta_label=THETA_LABEL,
                   e1_names=CN.e1_names(F_D), m6=CN.M6, models={f'{ARM}_s{sd}.txt': msha[sd] for sd in seeds}),
              open(os.path.join(OUT, 'features.json'), 'w'), indent=1)
    p8 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-c0/identity.json')))
    lanes_ok = all(agg[l]['mismatch_dJE'] == 0 and agg[l]['mismatch_dJEg'] == 0 for l in F8.LANES9)
    idn = dict(prop='PROP-130', stage='p130-c0 (LB の段の前半: まとめた δ_J の保存と手元の順位の照合)', c128_version=c128.VERSION,
               arm=ARM, queries=nq, n_train_rows=int(len(T)), n_trees=NT, n_feats=len(F_D), theta=theta, theta_label=THETA_LABEL,
               S0=dict(n_mismatch=int(sum(S0.values())), n_cells=len(S0), by={k: v for k, v in S0.items() if v}, pass_=bool(sum(S0.values()) == 0)),
               reload=dict(max_abs=float(max(reload.values())), pass_=bool(max(reload.values()) == 0.0)),
               agg=dict(by=agg, pass_=lanes_ok, ens_note='ens_c/ens_g = 段 2 の ENS (SMILES の無い行を残す) との位置の不一致 (記述、守りの差の型は p128-c0 と同じ)'),
               parity=dict(ref='experiments/evidence/p128-c0/identity.json', pass_=bool(p8['parity']['pass_']),
                           note='δ_J の NB の部品は δ と同じ lane の表 (p128/feat) と同じ 150 列なので p128-c0 の parity を引く'),
               models={str(sd): dict(path=os.path.relpath(os.path.join(MOD, f'{ARM}_s{sd}.txt'), ROOT), sha256=msha[sd]) for sd in seeds},
               features_json_sha256=sha256(os.path.join(OUT, 'features.json')), lightgbm=lgb.__version__,
               num_threads=int(os.environ.get('CASMI_MAX_WORKERS', '0')), secs=round(time.time() - T0, 1))
    json.dump(idn, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('identity', {k: idn[k]['pass_'] for k in ('S0', 'reload', 'agg', 'parity')})
    assert all(idn[k]['pass_'] for k in ('S0', 'reload', 'agg', 'parity')), 'identity が通らない'


if __name__ == '__main__':
    main()
