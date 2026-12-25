"""PROP-102 段 3 (`p102-s3-rule`、10-24 登録): 全部自前の主の腕 own3d_fix の ranker・list・capture (記述の腕 own3d・feD_fix_jh も)。

腕 (行は data/processed/p102/rows_fn/jh_<src>/{rows/rows,eval/<panel>}、scripts/p102_s1_rows_fn.py が fragnet 14 列を自前の jh の表で差し替えた):
  own3d_fix  (主)  = Q + 自前の D で D7 の 7 列 (ENS4 を直す) + fragnet の自前の表。derivation の 7 列は Ahmed の表のまま (司令の決定)
  own3d      (記述) = fzD 3 列だけ自前の D、ENS4 は 0 のまま (欠けの分を分ける)
  feD_fix_jh (記述) = fzD は fe_D、ENS4 を fe_D で埋める (D の分を分ける)
stage train (.venv): 各腕の行に PROP-100 のラベル (labels_own.pkl) を付け、own_d と同じ params・500 round・seed 0-3・全 query で学ぶ
    → data/processed/p102/rankers/<腕>.pkl
    検査: group・smiles・ラベルの長さが PROP-100 own の行と全一致 / fragnet 14 列以外が dcol/<src> の行と全一致 (fragnet の列の差は数える) /
          ENS4 の gain が 4 列とも > 0 (own3d を除く) / fragnet 14 列の gain の和 > 0
    identity: 同じ経路で dcol/feD_fix の行から学び直すと保存物 own_d_fix.pkl と点が一致 (mb116 の全候補)
stage lists (.venv): eval 3 panel を各腕の ranker で採点し cell 17 と同じ並べ方 (p100_score.order_list) で 60 本の list
    → data/processed/p102/lists/<腕>/<panel>.json。identity: 同じ経路で own_d_fix × dcol/feD_fix の eval = p102 lists/own_d_fix
stage capture (.venv_fwd): jnp_c1 の cell 17 の capture の BASE を各腕の list に差した pkl → data/processed/p102/c1/<腕>_capture.pkl
    identity: 同じ関数で own_d_fix の list から作った BASE = p102/c1/own_d_fix_capture.pkl の BASE
出力 (evidence): experiments/evidence/p102-s3/{train.json, lists.json}
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s3.py --stage train
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p102_s3.py --stage lists
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s3.py --stage capture
"""
import argparse, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_fix as F  # noqa: E402

MAIN, P100, P102 = F.MAIN, F.P100, F.P102
EV = os.path.join(ROOT, 'experiments/evidence/p102-s3')
ENS4, PANELS = F.ENS4, F.PANELS
# 腕名 → (rows_fn の src, dcol の src, ENS4 を assert するか)
ARMS = {'own3d_fix': ('jh_own3d_fix', 'own3d_fix', True),
        'own3d': ('jh_own3d', 'own3d', False),
        'feD_fix_jh': ('jh_feD_fix', 'feD_fix', True)}
MAIN_ARM = 'own3d_fix'


def _save_ev(name, d):
    os.makedirs(EV, exist_ok=True)
    json.dump(d, open(os.path.join(EV, name), 'w'), indent=1, ensure_ascii=False)


def stage_train():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    from casmi import metric
    import p100_train as PT
    assert metric.rdkit_version_ok()
    o100 = pickle.load(open(os.path.join(P100, 'rankers', 'own_d.pkl'), 'rb'))
    ofix = pickle.load(open(os.path.join(P102, 'rankers', 'own_d_fix.pkl'), 'rb'))
    feats, params, rounds = list(o100['features']), dict(o100['params']), int(o100['rounds'])
    assert rounds == 500 and len(feats) == 160 and all(f in feats for f in ENS4)
    assert ofix['features'] == feats and ofix['params'] == params and ofix['rounds'] == rounds
    fn_feats = [f for f in feats if f.startswith('fragnet__')]
    assert len(fn_feats) == 14, fn_feats
    Q = pd.read_parquet(os.path.join(P100, 'queries.parquet'))
    Q = Q[Q['drop'] == ''].reset_index(drop=True)
    mids = set(Q.molecule_id)
    Y, _ = pickle.load(open(os.path.join(P100, 'labels_own.pkl'), 'rb'))
    rec0, met0 = F._rows(os.path.join(P100, 'rows/own/rows'))
    cols0 = F._cols_own(met0[0]['cols'])
    X0, y0, g0, k0 = PT.matrix(rec0, Y, cols0, feats, mids, ('c1', 'c2', 'c3'), 'd')
    gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g0[1:] != g0[:-1]]), len(g0)])
    ei = [feats.index(f) for f in ENS4]
    fi = [feats.index(f) for f in fn_feats]
    nfi = [i for i in range(len(feats)) if i not in fi]

    def fit(X, tag):
        bs, t0 = [], time.time()
        for seed in (0, 1, 2, 3):
            p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            ds = lgb.Dataset(X, label=y0, group=gs, feature_name=feats, free_raw_data=False)
            bs.append(lgb.train(p, ds, num_boost_round=rounds).model_to_string())
        print(f'[p102 s3] {tag} trained {time.time() - t0:.0f}s', flush=True)
        return bs

    def gain(bs):
        g = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in bs], 0)
        return g / g.sum()

    out = dict(rule='p102-s3-rule', n_rows=int(len(y0)), n_groups=len(k0), n_query=len({k[0] for k in k0}), arms={})
    # identity: 学習の経路が dcol/feD_fix の行から own_d_fix.pkl を再現する (mb116 の全候補で点の差)
    recI, metI = F._rows(os.path.join(P102, 'dcol/feD_fix/rows/rows'))
    XI, yI, gI, kI = PT.matrix(recI, Y, F._cols_own(metI[0]['cols']), feats, mids, ('c1', 'c2', 'c3'), 'd')
    assert kI == k0 and (yI == y0).all() and (gI == g0).all()
    bI = fit(XI, 'own_d_fix (identity)')
    E, ecols = F._eval(os.path.join(P102, 'dcol/feD_fix/eval/mb116'))
    epos = {c: i for i, c in enumerate(F._cols_own(ecols))}
    Xe = np.concatenate([E[m]['M'][:, [epos[f] for f in feats]] for m in sorted(E)]).astype(np.float32)
    pr = lambda bs: np.mean([lgb.Booster(model_str=s).predict(Xe, num_threads=params['num_threads']) for s in bs], 0)  # noqa: E731
    idd = float(np.abs(pr(bI) - pr(ofix['boosters'])).max())
    out['identity_retrain_own_d_fix_maxdiff_mb116'] = idd
    print('[p102 s3] identity retrain own_d_fix maxdiff', idd, flush=True)
    assert idd < 1e-9, f'学び直しの経路が保存物 own_d_fix.pkl を再現しない {idd}'
    del recI, XI
    gfix = gain(ofix['boosters'])
    for arm, (src, dsrc, ens_ok) in ARMS.items():
        rec, met = F._rows(os.path.join(P102, 'rows_fn', src, 'rows/rows'))
        recD, metD = F._rows(os.path.join(P102, 'dcol', dsrc, 'rows/rows'))
        assert set(rec) == set(rec0) == set(Y) == set(recD), f'{arm}: group の集合が違う'
        bad = [k for k in rec0 if list(rec[k]['smiles']) != list(rec0[k]['smiles']) or len(Y[k]) != len(rec0[k]['smiles'])]
        assert not bad, f'{arm}: smiles / ラベルの長さが違う group {len(bad)}'
        for m in met:
            assert m['p102_fragnet_tables'] == 'jh' and m['dcol']['variant'] == dsrc and m['dcol']['i5']['i5_ok'], (arm, m['dcol'])
        cols = F._cols_own(met[0]['cols'])
        assert cols == cols0 == F._cols_own(metD[0]['cols'])
        X, y, g, k = PT.matrix(rec, Y, cols, feats, mids, ('c1', 'c2', 'c3'), 'd')
        XD, _, _, kD = PT.matrix(recD, Y, cols, feats, mids, ('c1', 'c2', 'c3'), 'd')
        assert k == k0 == kD and (y == y0).all() and (g == g0).all() and np.isfinite(X).all()
        c = dict(non_fragnet_maxdiff_vs_dcol=float(np.abs(X[:, nfi] - XD[:, nfi]).max()),
                 fragnet_changed_frac_vs_ahmed=round(float((np.abs(X[:, fi] - XD[:, fi]) > 1e-6).any(1).mean()), 4),
                 fragnet_nonzero_frac=round(float((X[:, fi] != 0).any(1).mean()), 4),
                 ens4_std={f: float(X[:, i].std()) for f, i in zip(ENS4, ei)})
        assert c['non_fragnet_maxdiff_vs_dcol'] == 0.0, (arm, c)
        assert c['fragnet_changed_frac_vs_ahmed'] > 0, f'{arm}: fragnet の列が Ahmed の表と同じ (差し替えの配線)'
        if ens_ok:
            assert all(v > 0 for v in c['ens4_std'].values()), (arm, c['ens4_std'])
        else:
            assert all(v == 0 for v in c['ens4_std'].values()), (arm, c['ens4_std'])
        del recD, XD
        bs = fit(X, arm)
        gn = gain(bs)
        o = dict(rows=os.path.relpath(os.path.join(P102, 'rows_fn', src, 'rows/rows'), MAIN), checks=c,
                 gain_ens4={f: round(float(gn[i]), 4) for f, i in zip(ENS4, ei)},
                 gain_fragnet_sum=round(float(gn[fi].sum()), 4), gain_fragnet_sum_own_d_fix=round(float(gfix[fi].sum()), 4),
                 gain_fragnet={f: round(float(gn[i]), 4) for f, i in zip(fn_feats, fi)},
                 gain_fzD={f: round(float(gn[feats.index(f)]), 4) for f in ('model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z')},
                 gain_top10=[(feats[i], round(float(gn[i]), 4)) for i in np.argsort(-gn)[:10]])
        if ens_ok:
            assert all(v > 0 for v in o['gain_ens4'].values()), f'{arm}: ENS4 の gain が 0 (配線) {o["gain_ens4"]}'
        assert o['gain_fragnet_sum'] > 0, f'{arm}: fragnet の gain が 0'
        pickle.dump(dict(features=feats, params=params, rounds=rounds, boosters=bs, rows=o['rows']),
                    open(os.path.join(P102, 'rankers', f'{arm}.pkl'), 'wb'))
        out['arms'][arm] = o
        print('[p102 s3] train', arm, json.dumps({kk: o[kk] for kk in ('checks', 'gain_ens4', 'gain_fragnet_sum', 'gain_fzD')}, ensure_ascii=False), flush=True)
        _save_ev('train.json', out)


def stage_lists():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import p100_score as PS
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop = PS.pop_arr()
    srcs = {'own_d_fix': os.path.join(P102, 'dcol/feD_fix/eval')}
    srcs.update({a: os.path.join(P102, 'rows_fn', s, 'eval') for a, (s, _, _) in ARMS.items()})
    RK = {a: pickle.load(open(os.path.join(P102, 'rankers', f'{a}.pkl'), 'rb')) for a in srcs}
    B = {a: [lgb.Booster(model_str=s) for s in d['boosters']] for a, d in RK.items()}
    assert all(d['features'] == RK['own_d_fix']['features'] for d in RK.values())
    out = dict(rule='p102-s3-rule', identity={}, moved={})
    for panel in PANELS:
        lists = {}
        for arm, d in RK.items():
            rec, cols = F._eval(os.path.join(srcs[arm], panel))
            pos = {c: i for i, c in enumerate(F._cols_own(cols))}
            lists[arm] = {}
            for m, r in rec.items():
                X = r['M'][:, [pos[f] for f in d['features']]]
                sc = np.mean([b.predict(np.ascontiguousarray(X, dtype=np.float32), num_threads=nth) for b in B[arm]], 0)
                idx, scs, forms = PS.order_list(sc, r, pop)
                lists[arm][m] = dict(smis=[r['smiles'][i] for i in idx], keys=[r['key'][i] for i in idx],
                                     lib_max=r['lib_max'], scs=scs, forms=forms)
        L0 = json.load(open(os.path.join(P102, 'lists', 'own_d_fix', f'{panel}.json')))
        mis = [m for m in L0 if L0[m]['smis'] != lists['own_d_fix'][m]['smis'] or L0[m]['keys'] != lists['own_d_fix'][m]['keys']]
        out['identity'][panel] = dict(n=len(L0), own_d_fix_list_mismatch=len(mis), examples=mis[:3])
        assert not mis, f'{panel}: 採点の経路が p102 lists/own_d_fix を再現しない {len(mis)}'
        out['moved'][panel] = {}
        for arm in ARMS:
            La = lists[arm]
            assert set(La) == set(L0)
            mv = dict(top25_keys_changed_vs_own_d_fix=sum(La[m]['keys'][:25] != L0[m]['keys'][:25] for m in L0),
                      top1_changed_vs_own_d_fix=sum(La[m]['keys'][:1] != L0[m]['keys'][:1] for m in L0))
            assert mv['top25_keys_changed_vs_own_d_fix'] > 0, f'{panel} {arm}: list が own_d_fix と 1 分子も違わない (配線)'
            out['moved'][panel][arm] = mv
            od = os.path.join(P102, 'lists', arm)
            os.makedirs(od, exist_ok=True)
            json.dump(La, open(os.path.join(od, f'{panel}.json'), 'w'))
        print('[p102 s3] lists', panel, out['identity'][panel], out['moved'][panel], flush=True)
    _save_ev('lists.json', out)


def stage_capture():
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    D = pickle.load(open(os.path.join(MAIN, 'processed/p096/c1/none/capture/cell10.pkl'), 'rb'))
    B0 = D['names']['BASE']

    def mk(Lpath):
        L = json.load(open(Lpath))
        return {m: (list(L[str(m)]['smis']), list(L[str(m)]['keys']), float(B0[m][2]), list(L[str(m)]['scs']), list(L[str(m)]['forms']))
                for m in B0}
    nz = lambda t: [list(x) if isinstance(x, (list, tuple)) else x for x in t]  # noqa: E731
    ref = pickle.load(open(os.path.join(P102, 'c1', 'own_d_fix_capture.pkl'), 'rb'))['names']['BASE']
    b = mk(os.path.join(P102, 'lists', 'own_d_fix', 'jnp_c1.json'))
    mis = [m for m in B0 if nz(b[m]) != nz(ref[m])]
    assert not mis, f'capture の作り方が own_d_fix_capture を再現しない {len(mis)}'
    o = json.load(open(os.path.join(EV, 'lists.json')))
    o['capture'] = dict(n=len(B0), identity_vs_own_d_fix_capture=0)
    for arm in ARMS:
        D2 = dict(D, names=dict(D['names']))
        D2['names']['BASE'] = mk(os.path.join(P102, 'lists', arm, 'jnp_c1.json'))
        ch = sum(D2['names']['BASE'][m][1][:25] != list(ref[m][1][:25]) for m in B0)
        assert ch > 0, f'{arm}: 上位 25 本が own_d_fix と 1 分子も違わない (配線)'
        pickle.dump(D2, open(os.path.join(P102, 'c1', f'{arm}_capture.pkl'), 'wb'), protocol=4)
        o['capture'][f'{arm}_top25_changed_vs_own_d_fix'] = int(ch)
        print(f'[p102 s3] capture {arm} を書いた (own_d_fix と上位 25 本が違う分子 {ch}/{len(B0)})', flush=True)
    _save_ev('lists.json', o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train', 'lists', 'capture'])
    a = ap.parse_args()
    {'train': stage_train, 'lists': stage_lists, 'capture': stage_capture}[a.stage]()
