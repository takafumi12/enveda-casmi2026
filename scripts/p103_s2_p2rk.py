"""PROP-103 段 2 腕 P2 (p103-s2-rule): pool_v1 の上で作り直した engine 1 の学習行・D (seed 11・12) で ranker を学び直し、list と jnp_c1 の capture を作る。

腕 p2s11・p2s12 (D の seed だけ違う 2 本、線は 2 本の平均の Pc に当てる):
  行 = data/processed/p103/s2/e1/p2 (engine 1 = 資産の木 assets_v1d、queries_v1 (I11)) → p102_dcol.py (P103_OWN_D = dft_v1/own_d_s<seed>、
       own3d_fix だけ) → p102_s1_rows_fn.py (fragnet 14 列を p102tables_v1/jh、rec = pool_v1) = data/processed/p103/s2/p2/rows_fn_s<seed>/jh_own3d_fix
  ラベル = queries_v1 の truth_keys (PROP-100 と同じ集合) を casmi.metric の key で P2 の行の smiles に当てる (p100_train.labels、cache p2/labels_own.pkl)
stage train (.venv): own3d_fix と同じ features・params・500 round・seed 0-3・全 query
    → data/processed/p103/s2/p2/rankers/<腕>.pkl
    検査 (I3・I5): c1/c2 で正解の pid (v1) が候補にあるのに正例が無い group 0・正例のある group ≥ 0.90 / c3 の正例は全て生成物 (pid < 0)・
          c3 の候補に drop_pids (v1) が 0 / c2・c3 の正解の行の lib_max = 0 / 行の meta の analog_leak 0 /
          fragnet 14 列以外が dcol の行と全一致・fragnet が Ahmed の表と違う / ENS4 の std・gain > 0 / D の 3 列が seed で違う
    identity: 同じ経路で PROP-102 の own3d_fix の行 (p102/rows_fn/jh_own3d_fix) から学び直すと p102/rankers/own3d_fix.pkl と mb116 の点が一致
stage lists (.venv): 採点と並べ方は p102_s3・p103_s2_p1lists と同じ (p100_score.order_list、知名度 = tables_v1/pop)
    identity: 同じ関数で P1 の eval を own3d_fix で採点すると p1/lists と全分子一致 → data/processed/p103/s2/p2/lists_<腕>/<panel>.json
stage capture (.venv_fwd): jnp_c1 の cell 17 の capture の BASE を各腕の list に (p103_s2_p1lists と同じ mk、identity も同じ)
    → data/processed/p103/s2/p2/c1/<腕>_capture.pkl
evidence: experiments/evidence/p103-s2/p2_train.json・p2_lists.json
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s2_p2rk.py --stage train
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p2rk.py --stage lists
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s2_p2rk.py --stage capture
"""
import argparse, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_s3 as S3  # noqa: E402

F, MAIN, P100, P102 = S3.F, S3.MAIN, S3.P100, S3.P102
ENS4, PANELS = F.ENS4, S3.PANELS
S2 = os.path.join(MAIN, 'processed/p103/s2')
P2 = os.path.join(S2, 'p2')
QV1 = os.path.join(S2, 'queries_v1.parquet')
POP = os.path.join(S2, 'tables_v1/pop')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2')
ARMS = {'p2s11': 11, 'p2s12': 12}
REF = 'own3d_fix'
FZD3 = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z']


def rows_dir(arm):
    return os.path.join(P2, f'rows_fn_s{ARMS[arm]}', 'jh_own3d_fix')


def dcol_dir(arm):
    return os.path.join(P2, f'dcol_s{ARMS[arm]}', 'own3d_fix')


def _save(name, d):
    os.makedirs(EV, exist_ok=True)
    json.dump(d, open(os.path.join(EV, name), 'w'), indent=1, ensure_ascii=False, default=float)


def stage_train():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    from casmi import metric
    import p100_train as PT
    assert metric.rdkit_version_ok()
    ref = pickle.load(open(os.path.join(P102, 'rankers', f'{REF}.pkl'), 'rb'))
    feats, params, rounds = list(ref['features']), dict(ref['params']), int(ref['rounds'])
    assert rounds == 500 and len(feats) == 160 and all(f in feats for f in ENS4)
    fn_feats = [f for f in feats if f.startswith('fragnet__')]
    assert len(fn_feats) == 14
    fi = [feats.index(f) for f in fn_feats]
    nfi = [i for i in range(len(feats)) if i not in fi]
    ei = [feats.index(f) for f in ENS4]
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    Q = pd.read_parquet(QV1)
    Q = Q[Q['drop'] == ''].reset_index(drop=True)
    mids = set(Q.molecule_id)
    qpid = dict(zip(Q.molecule_id, Q.pid.astype(int)))
    qdrop = {m: set(int(x) for x in d) for m, d in zip(Q.molecule_id, Q.drop_pids)}

    def fit(X, y, g, tag):
        gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])
        bs, t0 = [], time.time()
        for seed in (0, 1, 2, 3):
            p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            ds = lgb.Dataset(X, label=y, group=gs, feature_name=feats, free_raw_data=False)
            bs.append(lgb.train(p, ds, num_boost_round=rounds).model_to_string())
        print(f'[p2 train] {tag} trained {time.time() - t0:.0f}s', flush=True)
        return bs

    def gain(bs):
        g = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in bs], 0)
        return g / g.sum()

    out = dict(rule='p103-s2-rule', ref=f'p102/rankers/{REF}.pkl', queries=os.path.relpath(QV1, MAIN), arms={})
    # identity: 学習の経路が PROP-102 の own3d_fix の行・ラベルから own3d_fix.pkl を再現する (mb116 の全候補の点)
    Y0, _ = pickle.load(open(os.path.join(P100, 'labels_own.pkl'), 'rb'))
    Q0 = pd.read_parquet(os.path.join(P100, 'queries.parquet'))
    mids0 = set(Q0[Q0['drop'] == ''].molecule_id)
    assert mids0 == mids
    recI, metI = F._rows(os.path.join(P102, 'rows_fn/jh_own3d_fix/rows/rows'))
    XI, yI, gI, _ = PT.matrix(recI, Y0, F._cols_own(metI[0]['cols']), feats, mids, ('c1', 'c2', 'c3'), 'd')
    bI = fit(XI, yI, gI, f'{REF} (identity)')
    E, ecols = F._eval(os.path.join(P102, 'rows_fn/jh_own3d_fix/eval/mb116'))
    epos = {c: i for i, c in enumerate(F._cols_own(ecols))}
    Xe = np.concatenate([E[m]['M'][:, [epos[f] for f in feats]] for m in sorted(E)]).astype(np.float32)
    pr = lambda bs: np.mean([lgb.Booster(model_str=s).predict(Xe, num_threads=params['num_threads']) for s in bs], 0)  # noqa: E731
    idd = float(np.abs(pr(bI) - pr(ref['boosters'])).max())
    out['identity_retrain_own3d_fix_maxdiff_mb116'] = idd
    print('[p2 train] identity retrain own3d_fix maxdiff', idd, flush=True)
    assert idd < 1e-9, f'学び直しの経路が own3d_fix.pkl を再現しない {idd}'
    n_groups_p100 = dict(rows=len(recI), pos_groups=int(sum(Y0[k].any() for k in recI)))
    del recI, XI, E, Xe

    # ラベル (P2 の行、PT.labels を cache の場所だけ替えて)
    PT.OUT = P2
    a0 = next(iter(ARMS))
    rec0, met0 = F._rows(os.path.join(rows_dir(a0), 'rows/rows'))
    Y, chk = PT.labels('own', rec0, Q, workers)
    assert set(Y) == set(rec0)
    bad = [k for k in rec0 if k[1] in ('c1', 'c2') and qpid[k[0]] in set(rec0[k]['pid'].tolist()) and not Y[k].any()]
    miss = [k for k in rec0 if k[1] in ('c1', 'c2') and not Y[k].any()]
    c3leak = [k for k in rec0 if k[1] == 'c3' and set(rec0[k]['pid'].tolist()) & qdrop[k[0]]]
    leak = sum(m['cnt'].get('analog_leak', 0) for m in met0)
    out['labels'] = dict(chk={kk: v for kk, v in chk.items()}, no_pos_with_truth_pid=len(bad), no_pos_window_miss=len(miss) - len(bad),
                         c3_cand_in_drop_pids=len(c3leak), analog_leak=leak,
                         rows_meta=dict(groups=sum(m['cnt']['groups'] for m in met0), errors=sum(m['cnt']['errors'] for m in met0)),
                         pos_rate={cl: round(chk['pos'][cl] / chk['groups'][cl], 4) for cl in chk['groups']},
                         p100=n_groups_p100, p2_groups=len(rec0), p2_pos_groups=int(sum(Y[k].any() for k in rec0)))
    print('[p2 train] labels', json.dumps(out['labels'], ensure_ascii=False, default=str)[:1500], flush=True)
    assert not bad, f'正解の pid が候補にあるのに正例が無い group {len(bad)} {bad[:3]}'
    for cl in ('c1', 'c2'):
        assert chk['pos'][cl] / chk['groups'][cl] >= 0.90, (cl, chk)
    assert chk['c3_pos_pool'] == 0, f'[I5] c3 に pool の正例 {chk["c3_pos_pool"]}'
    assert not c3leak, f'[I5] c3 の候補に隠した構造の pid {len(c3leak)} {c3leak[:3]}'
    assert chk['libmax_truth_nz'] == 0, chk
    assert leak == 0, leak
    _save('p2_train.json', out)

    Xs = {}
    for arm in ARMS:
        rec, met = (rec0, met0) if arm == a0 else F._rows(os.path.join(rows_dir(arm), 'rows/rows'))
        recD, metD = F._rows(os.path.join(dcol_dir(arm), 'rows/rows'))
        assert set(rec) == set(rec0) == set(recD), f'{arm}: group の集合が違う'
        badg = [k for k in rec0 if list(rec[k]['smiles']) != list(rec0[k]['smiles']) or len(Y[k]) != len(rec[k]['smiles'])]
        assert not badg, f'{arm}: smiles / ラベルの長さが違う group {len(badg)}'
        for m in met:
            assert m['p102_fragnet_tables'] == 'jh' and m['dcol']['variant'] == 'own3d_fix' and m['dcol']['i5']['i5_ok'], (arm, m['dcol'])
            assert m['dcol']['own_d'].endswith(f'own_d_s{ARMS[arm]}/dft_ema.pt'), (arm, m['dcol']['own_d'])
        cols = F._cols_own(met[0]['cols'])
        assert cols == F._cols_own(metD[0]['cols'])
        X, y, g, k = PT.matrix(rec, Y, cols, feats, mids, ('c1', 'c2', 'c3'), 'd')
        XD, _, _, kD = PT.matrix(recD, Y, cols, feats, mids, ('c1', 'c2', 'c3'), 'd')
        assert k == kD and np.isfinite(X).all()
        c = dict(n_rows=int(len(y)), n_groups=len(k), n_query=len({kk[0] for kk in k}),
                 non_fragnet_maxdiff_vs_dcol=float(np.abs(X[:, nfi] - XD[:, nfi]).max()),
                 fragnet_changed_frac_vs_ahmed=round(float((np.abs(X[:, fi] - XD[:, fi]) > 1e-6).any(1).mean()), 4),
                 fragnet_nonzero_frac=round(float((X[:, fi] != 0).any(1).mean()), 4),
                 ens4_std={f: float(X[:, i].std()) for f, i in zip(ENS4, ei)})
        assert c['non_fragnet_maxdiff_vs_dcol'] == 0.0, (arm, c)
        assert c['fragnet_changed_frac_vs_ahmed'] > 0, f'{arm}: fragnet の列が Ahmed の表と同じ (差し替えの配線)'
        assert all(v > 0 for v in c['ens4_std'].values()), (arm, c['ens4_std'])
        del recD, XD
        Xs[arm] = X[:, [feats.index(f) for f in FZD3]]
        bs = fit(X, y, g, arm)
        gn = gain(bs)
        o = dict(rows=os.path.relpath(os.path.join(rows_dir(arm), 'rows/rows'), MAIN), checks=c,
                 gain_ens4={f: round(float(gn[i]), 4) for f, i in zip(ENS4, ei)},
                 gain_fragnet_sum=round(float(gn[fi].sum()), 4),
                 gain_fzD={f: round(float(gn[feats.index(f)]), 4) for f in FZD3},
                 gain_top10=[(feats[i], round(float(gn[i]), 4)) for i in np.argsort(-gn)[:10]])
        assert all(v > 0 for v in o['gain_ens4'].values()), f'{arm}: ENS4 の gain が 0 (配線) {o["gain_ens4"]}'
        assert o['gain_fragnet_sum'] > 0, f'{arm}: fragnet の gain が 0'
        os.makedirs(os.path.join(P2, 'rankers'), exist_ok=True)
        pickle.dump(dict(features=feats, params=params, rounds=rounds, boosters=bs, rows=o['rows']),
                    open(os.path.join(P2, 'rankers', f'{arm}.pkl'), 'wb'))
        out['arms'][arm] = o
        print('[p2 train]', arm, json.dumps({kk: o[kk] for kk in ('checks', 'gain_ens4', 'gain_fragnet_sum', 'gain_fzD')}, ensure_ascii=False), flush=True)
        _save('p2_train.json', out)
    a, b = list(ARMS)
    out['fzD_seed_maxdiff'] = float(np.abs(Xs[a] - Xs[b]).max())
    assert out['fzD_seed_maxdiff'] > 0, 'D の列が seed 11・12 で同じ (D の ckpt の配線)'
    _save('p2_train.json', out)


def stage_lists():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    import p103_s2_p1lists as P1L
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop1 = np.load(os.path.join(POP, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(POP, 'pool_lpmid.npy')).astype(np.float64)
    n1 = len(pd.read_parquet(os.path.join(S2, 'tables_v1/pool/pool_meta.parquet'), columns=['pid']))
    assert len(pop1) == n1, (len(pop1), n1)
    dref = pickle.load(open(os.path.join(P102, 'rankers', f'{REF}.pkl'), 'rb'))
    Bref = [lgb.Booster(model_str=s) for s in dref['boosters']]
    RK = {a: pickle.load(open(os.path.join(P2, 'rankers', f'{a}.pkl'), 'rb')) for a in ARMS}
    out = dict(rule='p103-s2-rule', pop=os.path.relpath(POP, MAIN), identity={}, moved={})
    for panel in PANELS:
        L1 = json.load(open(os.path.join(S2, 'p1', 'lists', f'{panel}.json')))
        Lb = P1L.score_lists(os.path.join(S2, 'p1/rows_fn/jh_own3d_fix/eval', panel), dref, Bref, pop1, nth)
        mis = [m for m in L1 if L1[m]['smis'] != Lb[m]['smis'] or L1[m]['keys'] != Lb[m]['keys']]
        out['identity'][panel] = dict(n=len(L1), p1_mismatch=len(mis))
        assert not mis, f'{panel}: 採点の経路が p1/lists を再現しない {len(mis)}'
        L0 = json.load(open(os.path.join(P102, 'lists', REF, f'{panel}.json')))
        out['moved'][panel] = {}
        for arm, d in RK.items():
            B = [lgb.Booster(model_str=s) for s in d['boosters']]
            La = P1L.score_lists(os.path.join(rows_dir(arm), 'eval', panel), d, B, pop1, nth)
            assert set(La) == set(L1), panel
            mv = dict(n=len(L1), top25_keys_changed_vs_p1=sum(La[m]['keys'][:25] != L1[m]['keys'][:25] for m in L1),
                      top1_changed_vs_p1=sum(La[m]['keys'][:1] != L1[m]['keys'][:1] for m in L1),
                      top25_keys_changed_vs_base=sum(La[m]['keys'][:25] != L0[m]['keys'][:25] for m in L0),
                      top1_changed_vs_base=sum(La[m]['keys'][:1] != L0[m]['keys'][:1] for m in L0))
            assert mv['top25_keys_changed_vs_p1'] > 0, f'{panel} {arm}: list が P1 と 1 分子も違わない (配線)'
            out['moved'][panel][arm] = mv
            od = os.path.join(P2, f'lists_{arm}')
            os.makedirs(od, exist_ok=True)
            json.dump(La, open(os.path.join(od, f'{panel}.json'), 'w'))
        print('[p2 lists]', panel, out['identity'][panel], out['moved'][panel], flush=True)
    _save('p2_lists.json', out)


def stage_capture():
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    Dc = pickle.load(open(os.path.join(MAIN, 'processed/p096/c1/none/capture/cell10.pkl'), 'rb'))
    B0 = Dc['names']['BASE']

    def mk(Lpath):
        L = json.load(open(Lpath))
        return {m: (list(L[str(m)]['smis']), list(L[str(m)]['keys']), float(B0[m][2]), list(L[str(m)]['scs']), list(L[str(m)]['forms']))
                for m in B0}
    nz = lambda t: [list(x) if isinstance(x, (list, tuple)) else x for x in t]  # noqa: E731
    ref = pickle.load(open(os.path.join(S2, 'p1', 'c1', 'p1_capture.pkl'), 'rb'))['names']['BASE']
    b = mk(os.path.join(S2, 'p1', 'lists', 'jnp_c1.json'))
    mis = [m for m in B0 if nz(b[m]) != nz(ref[m])]
    assert not mis, f'capture の作り方が p1_capture を再現しない {len(mis)}'
    o = json.load(open(os.path.join(EV, 'p2_lists.json')))
    o['capture'] = dict(n=len(B0), identity_vs_p1_capture=0)
    os.makedirs(os.path.join(P2, 'c1'), exist_ok=True)
    for arm in ARMS:
        D2 = dict(Dc, names=dict(Dc['names']))
        D2['names']['BASE'] = mk(os.path.join(P2, f'lists_{arm}', 'jnp_c1.json'))
        ch = sum(D2['names']['BASE'][m][1][:25] != list(ref[m][1][:25]) for m in B0)
        assert ch > 0, f'{arm}: 上位 25 本が P1 と 1 分子も違わない (配線)'
        pickle.dump(D2, open(os.path.join(P2, 'c1', f'{arm}_capture.pkl'), 'wb'), protocol=4)
        o['capture'][f'{arm}_top25_changed_vs_p1'] = int(ch)
        print(f'[p2 capture] {arm} を書いた (P1 と上位 25 本が違う分子 {ch}/{len(B0)})', flush=True)
    _save('p2_lists.json', o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train', 'lists', 'capture'])
    a = ap.parse_args()
    {'train': stage_train, 'lists': stage_lists, 'capture': stage_capture}[a.stage]()
