"""PROP-103 段 3 前の腕 p2nodv_s11 (`p103-s3-rule`): δ′4 の ranker の型 (δ4 の own3d_nodv と同じ) を P2 s11 の行で学ぶ。

行 = data/processed/p103/s2/p2/rows_fn_s11/jh_own3d_fix (P2 の s11 の行、D = dft_v1/own_d_s11、fragnet = p102tables_v1/jh)。
特徴 = own3d_fix の 160 列から derivation__ の 19 列を除いた 141 列 (0 固定ではなく除く)。params・500 round・seed 0-3・全 query・
ラベル = P2 のラベル (cache data/processed/p103/s2/p2/labels_own.pkl) は p2s11 と同じ。
stage train (.venv): identity = 同じ経路で 160 列のまま学ぶと p2/rankers/p2s11.pkl と mb116 の点が一致 (< 1e-9) → p2nodv_s11 を学ぶ
    → data/processed/p103/s3/nodv/rankers/p2nodv_s11.pkl。検査: derivation__ 0 件・141 列・ENS4 と fragnet の gain > 0・点が p2s11 と違う
stage lists (.venv): identity = 同じ経路で p2s11 を採点すると p2/lists_p2s11 と全分子一致 → data/processed/p103/s3/nodv/lists_p2nodv_s11/<panel>.json
stage capture (.venv_fwd): jnp_c1 の cell 17 の capture の BASE を p2nodv_s11 の list に (identity: 同じ関数で p2s11 の list → p2/c1/p2s11_capture.pkl の BASE)
    → data/processed/p103/s3/nodv/c1/p2nodv_s11_capture.pkl
evidence: experiments/evidence/p103-s3/nodv_train.json・nodv_lists.json
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s3_nodv.py --stage train
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s3_nodv.py --stage lists
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s3_nodv.py --stage capture
"""
import argparse, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s2_p2rk as P2K  # noqa: E402

F, MAIN, ENS4, PANELS = P2K.F, P2K.MAIN, P2K.ENS4, P2K.PANELS
S2, P2, QV1, POP = P2K.S2, P2K.P2, P2K.QV1, P2K.POP
OUT = os.path.join(MAIN, 'processed/p103/s3/nodv')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s3')
ARM, SRC = 'p2nodv_s11', 'p2s11'


def _ev(name, d=None):
    os.makedirs(EV, exist_ok=True)
    p = os.path.join(EV, name)
    if d is None:
        return json.load(open(p))
    json.dump(d, open(p, 'w'), indent=1, ensure_ascii=False, default=float)


def stage_train():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    import p100_train as PT
    base = pickle.load(open(os.path.join(P2, 'rankers', f'{SRC}.pkl'), 'rb'))
    feats, params, rounds = list(base['features']), dict(base['params']), int(base['rounds'])
    dv = [f for f in feats if f.startswith('derivation__')]
    assert len(feats) == 160 and len(dv) == 19 and rounds == 500, (len(feats), len(dv))
    keep = [f for f in feats if not f.startswith('derivation__')]
    Q = pd.read_parquet(QV1)
    Q = Q[Q['drop'] == ''].reset_index(drop=True)
    mids = set(Q.molecule_id)
    cache = os.path.join(P2, 'labels_own.pkl')
    assert os.path.exists(cache), cache
    Y, _ = pickle.load(open(cache, 'rb'))
    rdir = os.path.join(P2K.rows_dir(SRC), 'rows/rows')
    assert os.path.realpath(rdir) == os.path.realpath(os.path.join(MAIN, base['rows'])), (rdir, base['rows'])
    rec, met = F._rows(rdir)
    assert set(Y) == set(rec)
    for m in met:
        assert m['dcol']['own_d'].endswith('own_d_s11/dft_ema.pt') and m['p102_fragnet_tables'] == 'jh', m['dcol']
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
        print(f'[p103 s3 nodv] {tag} trained {time.time() - t0:.0f}s', flush=True)
        return bs

    E, ecols = F._eval(os.path.join(P2K.rows_dir(SRC), 'eval/mb116'))
    epos = {c: i for i, c in enumerate(F._cols_own(ecols))}
    Me = np.concatenate([E[m]['M'] for m in sorted(E)])

    def pr(bs, names):
        Xe = np.ascontiguousarray(Me[:, [epos[f] for f in names]], dtype=np.float32)
        return np.mean([lgb.Booster(model_str=s).predict(Xe, num_threads=params['num_threads']) for s in bs], 0)
    out = dict(rule='p103-s3-rule', rows=os.path.relpath(rdir, MAIN), n_rows=int(len(y)), n_groups=len(k),
               n_query=len({kk[0] for kk in k}), removed=dv)
    bI = fit(X, feats, f'{SRC} (identity)')
    idd = float(np.abs(pr(bI, feats) - pr(base['boosters'], feats)).max())
    out['identity_retrain_p2s11_maxdiff_mb116'] = idd
    print('[p103 s3 nodv] identity retrain p2s11 maxdiff', idd, flush=True)
    assert idd < 1e-9, f'学び直しの経路が p2s11.pkl を再現しない {idd}'
    ki = [feats.index(f) for f in keep]
    bs = fit(np.ascontiguousarray(X[:, ki]), keep, ARM)
    gn = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in bs], 0); gn = gn / gn.sum()
    gb = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in base['boosters']], 0); gb = gb / gb.sum()
    nm = [lgb.Booster(model_str=s).feature_name() for s in bs]
    assert all(n == keep for n in nm) and not any(f.startswith('derivation') for f in keep) and len(keep) == 141
    ens = {f: round(float(gn[keep.index(f)]), 4) for f in ENS4}
    fn = round(float(sum(gn[i] for i, f in enumerate(keep) if f.startswith('fragnet__'))), 4)
    assert all(v > 0 for v in ens.values()) and fn > 0, (ens, fn)
    d_mb = pr(bs, keep) - pr(base['boosters'], feats)
    out.update(n_features=len(keep), gain_ens4=ens, gain_fragnet_sum=fn,
               gain_derivation_sum_in_p2s11=round(float(sum(gb[feats.index(f)] for f in dv)), 4),
               gain_top10=[(keep[i], round(float(gn[i]), 4)) for i in np.argsort(-gn)[:10]],
               score_absdiff_vs_p2s11_mb116=dict(mean=float(np.abs(d_mb).mean()), max=float(np.abs(d_mb).max())))
    assert out['score_absdiff_vs_p2s11_mb116']['max'] > 0, '点が p2s11 と同じ (配線)'
    os.makedirs(os.path.join(OUT, 'rankers'), exist_ok=True)
    pickle.dump(dict(features=keep, params=params, rounds=rounds, boosters=bs, rows=out['rows'], removed=dv),
                open(os.path.join(OUT, 'rankers', f'{ARM}.pkl'), 'wb'))
    _ev('nodv_train.json', out)
    print('[p103 s3 nodv] train', json.dumps({kk: out[kk] for kk in ('n_features', 'gain_ens4', 'gain_fragnet_sum', 'gain_derivation_sum_in_p2s11')}, ensure_ascii=False), flush=True)


def stage_lists():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import lightgbm as lgb
    import pandas as pd
    import p103_s2_p1lists as P1L
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop1 = np.load(os.path.join(POP, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(POP, 'pool_lpmid.npy')).astype(np.float64)
    n1 = len(pd.read_parquet(os.path.join(S2, 'tables_v1/pool/pool_meta.parquet'), columns=['pid']))
    assert len(pop1) == n1, (len(pop1), n1)
    RK = {SRC: pickle.load(open(os.path.join(P2, 'rankers', f'{SRC}.pkl'), 'rb')),
          ARM: pickle.load(open(os.path.join(OUT, 'rankers', f'{ARM}.pkl'), 'rb'))}
    assert not any(f.startswith('derivation') for f in RK[ARM]['features'])
    B = {a: [lgb.Booster(model_str=s) for s in d['boosters']] for a, d in RK.items()}
    out = dict(rule='p103-s3-rule', identity={}, moved={})
    for panel in PANELS:
        ed = os.path.join(P2K.rows_dir(SRC), 'eval', panel)
        L0 = json.load(open(os.path.join(P2, f'lists_{SRC}', f'{panel}.json')))
        Lb = P1L.score_lists(ed, RK[SRC], B[SRC], pop1, nth)
        mis = [m for m in L0 if L0[m]['smis'] != Lb[m]['smis'] or L0[m]['keys'] != Lb[m]['keys']]
        out['identity'][panel] = dict(n=len(L0), p2s11_list_mismatch=len(mis))
        assert not mis, f'{panel}: 採点の経路が lists_p2s11 を再現しない {len(mis)}'
        La = P1L.score_lists(ed, RK[ARM], B[ARM], pop1, nth)
        assert set(La) == set(L0), panel
        mv = dict(top25_keys_changed_vs_p2s11=sum(La[m]['keys'][:25] != L0[m]['keys'][:25] for m in L0),
                  top1_changed_vs_p2s11=sum(La[m]['keys'][:1] != L0[m]['keys'][:1] for m in L0))
        assert mv['top25_keys_changed_vs_p2s11'] > 0, f'{panel}: list が p2s11 と 1 分子も違わない (配線)'
        out['moved'][panel] = mv
        od = os.path.join(OUT, f'lists_{ARM}')
        os.makedirs(od, exist_ok=True)
        json.dump(La, open(os.path.join(od, f'{panel}.json'), 'w'))
        print('[p103 s3 nodv] lists', panel, out['identity'][panel], mv, flush=True)
    _ev('nodv_lists.json', out)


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
    ref = pickle.load(open(os.path.join(P2, 'c1', f'{SRC}_capture.pkl'), 'rb'))['names']['BASE']
    b = mk(os.path.join(P2, f'lists_{SRC}', 'jnp_c1.json'))
    mis = [m for m in B0 if nz(b[m]) != nz(ref[m])]
    assert not mis, f'capture の作り方が p2s11_capture を再現しない {len(mis)}'
    D2 = dict(Dc, names=dict(Dc['names']))
    D2['names']['BASE'] = mk(os.path.join(OUT, f'lists_{ARM}', 'jnp_c1.json'))
    ch = sum(D2['names']['BASE'][m][1][:25] != list(ref[m][1][:25]) for m in B0)
    assert ch > 0, '上位 25 本が p2s11 と 1 分子も違わない (配線)'
    os.makedirs(os.path.join(OUT, 'c1'), exist_ok=True)
    pickle.dump(D2, open(os.path.join(OUT, 'c1', f'{ARM}_capture.pkl'), 'wb'), protocol=4)
    o = _ev('nodv_lists.json')
    o['capture'] = dict(n=len(B0), identity_vs_p2s11_capture=0, top25_changed_vs_p2s11=int(ch))
    _ev('nodv_lists.json', o)
    print(f'[p103 s3 nodv] capture {ARM} (p2s11 と上位 25 本が違う分子 {ch}/{len(B0)})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train', 'lists', 'capture'])
    {'train': stage_train, 'lists': stage_lists, 'capture': stage_capture}[ap.parse_args().stage]()
