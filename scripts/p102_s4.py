"""PROP-102 段 4 (`submission-p102-s4-rule`、10-25 登録): derivation 19 列を外した ranker own3d_nodv (測る版と提出版で同じ booster) の学習・list・capture。

行 = rows_fn/jh_own3d_fix (p102-s3 の主の行)。特徴 = own3d_fix の 160 列から derivation__ の 19 列を除いた 141 列 (0 固定ではなく除く)。
params・500 round・seed 0-3・全 query 3,140・PROP-100 のラベルは own3d_fix と同じ。
stage train (.venv): identity = 同じ経路で 160 列のまま学ぶと保存物 own3d_fix.pkl と点が一致 (mb116 の全候補) → own3d_nodv を学ぶ
    → data/processed/p102/rankers/own3d_nodv.pkl。検査: features に derivation__ が 0 件・141 列・ENS4 と fragnet の gain > 0
stage lists (.venv): eval 3 panel を採点し cell 17 と同じ並べ方 → data/processed/p102/lists/own3d_nodv/<panel>.json
    identity: 同じ経路で own3d_fix × rows_fn/jh_own3d_fix の eval = p102 lists/own3d_fix
stage capture (.venv_fwd): jnp_c1 の cell 17 の capture の BASE を own3d_nodv の list に差した pkl → data/processed/p102/c1/own3d_nodv_capture.pkl
    identity: 同じ関数で own3d_fix の list から作った BASE = p102/c1/own3d_fix_capture.pkl の BASE
出力 (evidence): experiments/evidence/p102-s4/{train.json, lists.json}
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s4.py --stage train
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p102_s4.py --stage lists
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s4.py --stage capture
"""
import argparse, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_fix as F  # noqa: E402

MAIN, P100, P102 = F.MAIN, F.P100, F.P102
EV = os.path.join(ROOT, 'experiments/evidence/p102-s4')
SRC = 'jh_own3d_fix'
ARM, BASE_ARM = 'own3d_nodv', 'own3d_fix'


def _ev(name, d=None):
    os.makedirs(EV, exist_ok=True)
    p = os.path.join(EV, name)
    if d is None:
        return json.load(open(p))
    json.dump(d, open(p, 'w'), indent=1, ensure_ascii=False)


def stage_train():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    import p100_train as PT
    base = pickle.load(open(os.path.join(P102, 'rankers', f'{BASE_ARM}.pkl'), 'rb'))
    feats, params, rounds = list(base['features']), dict(base['params']), int(base['rounds'])
    dv = [f for f in feats if f.startswith('derivation__')]
    assert len(feats) == 160 and len(dv) == 19 and rounds == 500, (len(feats), len(dv))
    keep = [f for f in feats if not f.startswith('derivation__')]
    Q = pd.read_parquet(os.path.join(P100, 'queries.parquet'))
    mids = set(Q[Q['drop'] == ''].molecule_id)
    Y, _ = pickle.load(open(os.path.join(P100, 'labels_own.pkl'), 'rb'))
    rec, met = F._rows(os.path.join(P102, 'rows_fn', SRC, 'rows/rows'))
    cols = F._cols_own(met[0]['cols'])
    X, y, g, k = PT.matrix(rec, Y, cols, feats, mids, ('c1', 'c2', 'c3'), 'd')
    gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])
    assert np.isfinite(X).all()

    def fit(Xm, names, tag):
        bs, t0 = [], time.time()
        for seed in (0, 1, 2, 3):
            p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            ds = lgb.Dataset(Xm, label=y, group=gs, feature_name=names, free_raw_data=False)
            bs.append(lgb.train(p, ds, num_boost_round=rounds).model_to_string())
        print(f'[p102 s4] {tag} trained {time.time() - t0:.0f}s', flush=True)
        return bs

    E, ecols = F._eval(os.path.join(P102, 'rows_fn', SRC, 'eval/mb116'))
    epos = {c: i for i, c in enumerate(F._cols_own(ecols))}
    Me = np.concatenate([E[m]['M'] for m in sorted(E)])

    def pr(bs, names):
        Xe = np.ascontiguousarray(Me[:, [epos[f] for f in names]], dtype=np.float32)
        return np.mean([lgb.Booster(model_str=s).predict(Xe, num_threads=params['num_threads']) for s in bs], 0)
    out = dict(rule='submission-p102-s4-rule', rows=os.path.relpath(os.path.join(P102, 'rows_fn', SRC, 'rows/rows'), MAIN),
               n_rows=int(len(y)), n_groups=len(k), n_query=len({kk[0] for kk in k}), removed=dv)
    bI = fit(X, feats, f'{BASE_ARM} (identity)')
    idd = float(np.abs(pr(bI, feats) - pr(base['boosters'], feats)).max())
    out['identity_retrain_own3d_fix_maxdiff_mb116'] = idd
    assert idd < 1e-9, f'学び直しの経路が保存物 own3d_fix.pkl を再現しない {idd}'
    ki = [feats.index(f) for f in keep]
    bs = fit(np.ascontiguousarray(X[:, ki]), keep, ARM)
    gn = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in bs], 0); gn = gn / gn.sum()
    gb = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in base['boosters']], 0); gb = gb / gb.sum()
    nm = [lgb.Booster(model_str=s).feature_name() for s in bs]
    assert all(n == keep for n in nm) and not any(f.startswith('derivation') for f in keep) and len(keep) == 141
    ens = {f: round(float(gn[keep.index(f)]), 4) for f in F.ENS4}
    fn = round(float(sum(gn[i] for i, f in enumerate(keep) if f.startswith('fragnet__'))), 4)
    assert all(v > 0 for v in ens.values()) and fn > 0, (ens, fn)
    d_mb = pr(bs, keep) - pr(base['boosters'], feats)
    out.update(n_features=len(keep), gain_ens4=ens, gain_fragnet_sum=fn,
               gain_derivation_sum_in_own3d_fix=round(float(sum(gb[feats.index(f)] for f in dv)), 4),
               gain_top10=[(keep[i], round(float(gn[i]), 4)) for i in np.argsort(-gn)[:10]],
               score_absdiff_vs_own3d_fix_mb116=dict(mean=float(np.abs(d_mb).mean()), max=float(np.abs(d_mb).max())))
    assert out['score_absdiff_vs_own3d_fix_mb116']['max'] > 0, '点が own3d_fix と同じ (配線)'
    pickle.dump(dict(features=keep, params=params, rounds=rounds, boosters=bs, rows=out['rows'], removed=dv),
                open(os.path.join(P102, 'rankers', f'{ARM}.pkl'), 'wb'))
    _ev('train.json', out)
    print('[p102 s4] train', json.dumps({kk: out[kk] for kk in ('n_features', 'gain_ens4', 'gain_fragnet_sum', 'gain_derivation_sum_in_own3d_fix', 'identity_retrain_own3d_fix_maxdiff_mb116')}, ensure_ascii=False), flush=True)


def stage_lists():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import p100_score as PS
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop = PS.pop_arr()
    RK = {a: pickle.load(open(os.path.join(P102, 'rankers', f'{a}.pkl'), 'rb')) for a in (BASE_ARM, ARM)}
    B = {a: [lgb.Booster(model_str=s) for s in d['boosters']] for a, d in RK.items()}
    assert not any(f.startswith('derivation') for f in RK[ARM]['features'])
    out = dict(rule='submission-p102-s4-rule', identity={}, moved={})
    for panel in F.PANELS:
        rec, cols = F._eval(os.path.join(P102, 'rows_fn', SRC, 'eval', panel))
        pos = {c: i for i, c in enumerate(F._cols_own(cols))}
        lists = {}
        for arm, d in RK.items():
            lists[arm] = {}
            for m, r in rec.items():
                X = np.ascontiguousarray(r['M'][:, [pos[f] for f in d['features']]], dtype=np.float32)
                sc = np.mean([b.predict(X, num_threads=nth) for b in B[arm]], 0)
                idx, scs, forms = PS.order_list(sc, r, pop)
                lists[arm][m] = dict(smis=[r['smiles'][i] for i in idx], keys=[r['key'][i] for i in idx], lib_max=r['lib_max'], scs=scs, forms=forms)
        L0 = json.load(open(os.path.join(P102, 'lists', BASE_ARM, f'{panel}.json')))
        mis = [m for m in L0 if L0[m]['smis'] != lists[BASE_ARM][m]['smis'] or L0[m]['keys'] != lists[BASE_ARM][m]['keys']]
        out['identity'][panel] = dict(n=len(L0), own3d_fix_list_mismatch=len(mis))
        assert not mis, f'{panel}: 採点の経路が lists/own3d_fix を再現しない {len(mis)}'
        La = lists[ARM]
        mv = dict(top25_keys_changed=sum(La[m]['keys'][:25] != L0[m]['keys'][:25] for m in L0),
                  top1_changed=sum(La[m]['keys'][:1] != L0[m]['keys'][:1] for m in L0))
        assert mv['top25_keys_changed'] > 0, f'{panel}: list が own3d_fix と 1 分子も違わない (配線)'
        out['moved'][panel] = mv
        od = os.path.join(P102, 'lists', ARM)
        os.makedirs(od, exist_ok=True)
        json.dump(La, open(os.path.join(od, f'{panel}.json'), 'w'))
        print('[p102 s4] lists', panel, out['identity'][panel], mv, flush=True)
    _ev('lists.json', out)


def stage_capture():
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    D = pickle.load(open(os.path.join(MAIN, 'processed/p096/c1/none/capture/cell10.pkl'), 'rb'))
    B0 = D['names']['BASE']

    def mk(arm):
        L = json.load(open(os.path.join(P102, 'lists', arm, 'jnp_c1.json')))
        return {m: (list(L[str(m)]['smis']), list(L[str(m)]['keys']), float(B0[m][2]), list(L[str(m)]['scs']), list(L[str(m)]['forms'])) for m in B0}
    nz = lambda t: [list(x) if isinstance(x, (list, tuple)) else x for x in t]  # noqa: E731
    ref = pickle.load(open(os.path.join(P102, 'c1', f'{BASE_ARM}_capture.pkl'), 'rb'))['names']['BASE']
    b = mk(BASE_ARM)
    mis = [m for m in B0 if nz(b[m]) != nz(ref[m])]
    assert not mis, f'capture の作り方が own3d_fix_capture を再現しない {len(mis)}'
    D2 = dict(D, names=dict(D['names']))
    D2['names']['BASE'] = mk(ARM)
    ch = sum(D2['names']['BASE'][m][1][:25] != list(ref[m][1][:25]) for m in B0)
    assert ch > 0
    pickle.dump(D2, open(os.path.join(P102, 'c1', f'{ARM}_capture.pkl'), 'wb'), protocol=4)
    o = _ev('lists.json')
    o['capture'] = dict(n=len(B0), identity_vs_own3d_fix_capture=0, top25_changed_vs_own3d_fix=int(ch))
    _ev('lists.json', o)
    print(f'[p102 s4] capture {ARM} (own3d_fix と上位 25 本が違う分子 {ch}/{len(B0)})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train', 'lists', 'capture'])
    {'train': stage_train, 'lists': stage_lists, 'capture': stage_capture}[ap.parse_args().stage]()
