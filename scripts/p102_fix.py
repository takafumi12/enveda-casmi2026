"""PROP-102 `p102-fix-rule` (10-24): ENS4 の欠けを直した列 (feD_fix) で own ranker を学び直し、段 0 の測り直し (p102-s0fix) の engine 1 の list を作る。

ENS4 = fzABD_gap・fzABD_rank・rank_spread・rank_worst。PROP-100 own 経路の保存物では RK の位置で全部 0 だった (p102-s2-dcol)。
feD_fix (scripts/p102_dcol.py) = fzD は fe_D のまま、ENS4 を fe_D の A・B・D で埋めた列 (それ以外の列・候補・smiles は PROP-100 own と同じ)。

stage train (.venv): data/processed/p102/dcol/feD_fix/rows/rows の行に PROP-100 のラベル (labels_own.pkl、metric key) を付け、own_d と同じ
    params・500 round・seed 0-3・全 query で学ぶ → data/processed/p102/rankers/own_d_fix.pkl
    検査: 行の group・smiles が PROP-100 own の行と全一致 (ラベルの使い回しの前提) / X の ENS4 以外の列が PROP-100 own の X と全一致 /
          ENS4 の 4 列は PROP-100 own の X で全部 0、feD_fix の X で非定数 / 学習後の ENS4 の gain が 4 列とも > 0 (assert)
    identity: 同じ経路で PROP-100 own の行から own_d を学び直し、保存物 own_d.pkl と eval の点が一致 (同じ num_threads・deterministic)
stage lists (.venv): eval (e180_400・mb116・jnp_c1) を own_d_fix で採点し cell 17 と同じ並べ方 (p100_score.order_list) で 60 本の list
    → data/processed/p102/lists/own_d_fix/<panel>.json。identity: 同じ経路で own_d.pkl × PROP-100 own の eval = p100 lists/own_d (smis・keys 全一致)
stage capture (.venv_fwd): jnp_c1 の cell 17 の capture の BASE を own_d_fix の list に差した pkl (p100_jnp.capture と同じ)
    → data/processed/p102/c1/own_d_fix_capture.pkl。identity: 同じ関数で own_d の list から作った BASE = p100/c1/own_d_capture.pkl の BASE
出力 (evidence): experiments/evidence/p102-s0fix/{train.json, lists.json}
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_fix.py --stage train
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p102_fix.py --stage lists
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_fix.py --stage capture
"""
import argparse, glob, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P100 = os.path.join(MAIN, 'processed/p100'); P102 = os.path.join(MAIN, 'processed/p102')
FIX = os.path.join(P102, 'dcol/feD_fix')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s0fix')
ARM = 'own_d_fix'
ENS4 = ['model_views__fzABD_gap', 'model_views__fzABD_rank', 'model_views__rank_spread', 'model_views__rank_worst']
PANELS = ('e180_400', 'mb116', 'jnp_c1')


def _save_ev(name, d):
    os.makedirs(EV, exist_ok=True)
    json.dump(d, open(os.path.join(EV, name), 'w'), indent=1, ensure_ascii=False)


def _rows(dirp):
    fs = sorted(glob.glob(os.path.join(dirp, 'c*of*.pkl')))
    assert fs, dirp
    rec, metas = {}, []
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        rec.update(d['rec']); metas.append(d['meta'])
    n = {int(m['chunk'].split('/')[1]) for m in metas}
    assert len(n) == 1 and len(fs) == n.pop(), f'{dirp}: chunk が欠けている {len(fs)}'
    return rec, metas


def _cols_own(cols):
    """p100_train と同じ: own の行の NOD4 (cols の末尾) を __nod に改名 → RK の ENS4 は cols[:160] の位置で引かれる"""
    assert len(cols) == 170 and cols[-4:] == ENS4, cols[-4:]
    return cols[:-4] + [c + '__nod' for c in ENS4]


def stage_train():
    sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
    import lightgbm as lgb
    import pandas as pd
    from casmi import metric
    import p100_train as PT
    assert metric.rdkit_version_ok()
    o100 = pickle.load(open(os.path.join(P100, 'rankers', 'own_d.pkl'), 'rb'))
    feats, params, rounds = list(o100['features']), dict(o100['params']), int(o100['rounds'])
    assert rounds == 500 and len(feats) == 160 and all(f in feats for f in ENS4)
    Q = pd.read_parquet(os.path.join(P100, 'queries.parquet'))
    Q = Q[Q['drop'] == ''].reset_index(drop=True)
    mids = set(Q.molecule_id)                                  # 全 query (frac 1.0)
    Y, chk = pickle.load(open(os.path.join(P100, 'labels_own.pkl'), 'rb'))
    recF, metF = _rows(os.path.join(FIX, 'rows/rows'))
    rec0, met0 = _rows(os.path.join(P100, 'rows/own/rows'))
    assert set(recF) == set(rec0) == set(Y), 'group の集合が PROP-100 own と違う'
    bad = [k for k in rec0 if list(recF[k]['smiles']) != list(rec0[k]['smiles']) or len(Y[k]) != len(rec0[k]['smiles'])]
    assert not bad, f'smiles / ラベルの長さが違う group {len(bad)} {bad[:3]}'
    colsF, cols0 = _cols_own(metF[0]['cols']), _cols_own(met0[0]['cols'])
    assert colsF == cols0
    for m in metF:
        assert m['dcol']['variant'] == 'feD_fix' and m['dcol']['i5']['i5_ok'], m['dcol']
    out = dict(rule='p102-fix-rule', arm=ARM, rows=os.path.relpath(os.path.join(FIX, 'rows/rows'), MAIN), checks={})
    XF, yF, gF, kF = PT.matrix(recF, Y, colsF, feats, mids, ('c1', 'c2', 'c3'), 'd')
    X0, y0, g0, k0 = PT.matrix(rec0, Y, cols0, feats, mids, ('c1', 'c2', 'c3'), 'd')
    assert kF == k0 and (yF == y0).all() and (gF == g0).all()
    ei = [feats.index(f) for f in ENS4]
    oi = [i for i in range(len(feats)) if i not in ei]
    out['checks'] = dict(n_rows=int(len(yF)), n_groups=len(kF), n_query=len({k[0] for k in kF}),
                         groups_by_class={cl: sum(1 for k in kF if k[1] == cl) for cl in ('c1', 'c2', 'c3')},
                         non_ens4_maxdiff=float(np.abs(XF[:, oi] - X0[:, oi]).max()),
                         ens4_p100_absmax={f: float(np.abs(X0[:, i]).max()) for f, i in zip(ENS4, ei)},
                         ens4_fix_std={f: float(XF[:, i].std()) for f, i in zip(ENS4, ei)},
                         ens4_fix_nonzero_frac={f: round(float((XF[:, i] != 0).mean()), 4) for f, i in zip(ENS4, ei)})
    c = out['checks']
    assert c['non_ens4_maxdiff'] == 0.0, c['non_ens4_maxdiff']
    assert all(v == 0.0 for v in c['ens4_p100_absmax'].values()), c['ens4_p100_absmax']
    assert all(v > 0 for v in c['ens4_fix_std'].values()), c['ens4_fix_std']
    assert np.isfinite(XF).all()
    gs = np.diff(np.r_[np.flatnonzero(np.r_[True, gF[1:] != gF[:-1]]), len(gF)])
    print('[p102 fix] checks', json.dumps(c, ensure_ascii=False), flush=True)

    def fit(X, tag):
        bs, t0 = [], time.time()
        for seed in (0, 1, 2, 3):
            p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            ds = lgb.Dataset(X, label=yF, group=gs, feature_name=feats, free_raw_data=False)
            bs.append(lgb.train(p, ds, num_boost_round=rounds).model_to_string())
        print(f'[p102 fix] {tag} trained {time.time() - t0:.0f}s', flush=True)
        return bs

    # identity: 同じ経路で PROP-100 own の行から学び直すと保存物 own_d.pkl と同じ点 (eval mb116 の全候補で)
    b0 = fit(X0, 'own_d (identity)')
    E, ecols = _eval(os.path.join(P100, 'eval/own/mb116'))
    epos = {cc: i for i, cc in enumerate(_cols_own(ecols))}
    Xe = np.concatenate([E[m]['M'][:, [epos[f] for f in feats]] for m in sorted(E)]).astype(np.float32)
    pr = lambda bs: np.mean([lgb.Booster(model_str=s).predict(Xe, num_threads=params['num_threads']) for s in bs], 0)  # noqa: E731
    idd = float(np.abs(pr(b0) - pr(o100['boosters'])).max())
    out['identity_retrain_own_d_maxdiff_mb116'] = idd
    print('[p102 fix] identity retrain own_d maxdiff', idd, flush=True)
    assert idd < 1e-9, f'学び直しの経路が保存物 own_d.pkl を再現しない {idd}'
    bF = fit(XF, ARM)
    gain = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in bF], 0)
    gain = gain / gain.sum()
    g0n = np.mean([lgb.Booster(model_str=s).feature_importance('gain') for s in o100['boosters']], 0)
    g0n = g0n / g0n.sum()
    top = np.argsort(-gain)[:10]
    out['gain_ens4'] = {f: round(float(gain[i]), 4) for f, i in zip(ENS4, ei)}
    out['gain_ens4_own_d'] = {f: round(float(g0n[i]), 4) for f, i in zip(ENS4, ei)}
    out['gain_fzD'] = {f: round(float(gain[feats.index(f)]), 4) for f in ('model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z')}
    out['gain_fzD_own_d'] = {f: round(float(g0n[feats.index(f)]), 4) for f in ('model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z')}
    out['gain_top10'] = [(feats[i], round(float(gain[i]), 4)) for i in top]
    assert all(v > 0 for v in out['gain_ens4'].values()), f'ENS4 の gain が 0 (配線) {out["gain_ens4"]}'
    os.makedirs(os.path.join(P102, 'rankers'), exist_ok=True)
    pickle.dump(dict(features=feats, params=params, rounds=rounds, boosters=bF),
                open(os.path.join(P102, 'rankers', f'{ARM}.pkl'), 'wb'))
    print('[p102 fix] gain', json.dumps({k: out[k] for k in ('gain_ens4', 'gain_ens4_own_d', 'gain_fzD', 'gain_fzD_own_d')}), flush=True)
    _save_ev('train.json', out)


def _eval(dirp):
    fs = sorted(glob.glob(os.path.join(dirp, 'c*of*.pkl')))
    assert fs, dirp
    rec, cols = {}, None
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        rec.update({m: r for (m, _), r in d['rec'].items()}); cols = d['meta']['cols']
    return rec, cols


def stage_lists():
    sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
    import lightgbm as lgb
    import p100_score as PS
    nth = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pop = PS.pop_arr()
    RK = {'own_d': pickle.load(open(os.path.join(P100, 'rankers', 'own_d.pkl'), 'rb')),
          ARM: pickle.load(open(os.path.join(P102, 'rankers', f'{ARM}.pkl'), 'rb'))}
    B = {a: [lgb.Booster(model_str=s) for s in d['boosters']] for a, d in RK.items()}
    assert RK['own_d']['features'] == RK[ARM]['features']
    out = dict(rule='p102-fix-rule', identity={}, moved={})
    for panel in PANELS:
        src = {'own_d': os.path.join(P100, 'eval/own', panel), ARM: os.path.join(FIX, 'eval', panel)}
        lists = {}
        for arm, d in RK.items():
            rec, cols = _eval(src[arm])
            pos = {c: i for i, c in enumerate(_cols_own(cols))}
            lists[arm] = {}
            for m, r in rec.items():
                X = r['M'][:, [pos[f] for f in d['features']]]
                sc = np.mean([b.predict(np.ascontiguousarray(X, dtype=np.float32), num_threads=nth) for b in B[arm]], 0)
                idx, scs, forms = PS.order_list(sc, r, pop)
                lists[arm][m] = dict(smis=[r['smiles'][i] for i in idx], keys=[r['key'][i] for i in idx],
                                     lib_max=r['lib_max'], scs=scs, forms=forms)
        L0 = json.load(open(os.path.join(P100, 'lists', 'own_d', f'{panel}.json')))
        mis = [m for m in L0 if L0[m]['smis'] != lists['own_d'][m]['smis'] or L0[m]['keys'] != lists['own_d'][m]['keys']]
        out['identity'][panel] = dict(n=len(L0), own_d_list_mismatch=len(mis), examples=mis[:3])
        assert set(L0) == set(lists[ARM]) and not mis, f'{panel}: 採点の経路が p100 lists/own_d を再現しない {len(mis)}'
        Lf = lists[ARM]
        out['moved'][panel] = dict(top25_keys_changed=sum(Lf[m]['keys'][:25] != L0[m]['keys'][:25] for m in L0),
                                   top1_changed=sum(Lf[m]['keys'][:1] != L0[m]['keys'][:1] for m in L0),
                                   set60_changed=sum(set(Lf[m]['keys']) != set(L0[m]['keys']) for m in L0))
        assert out['moved'][panel]['top25_keys_changed'] > 0, f'{panel}: own_d_fix の list が own_d と 1 分子も違わない (配線)'
        od = os.path.join(P102, 'lists', ARM)
        os.makedirs(od, exist_ok=True)
        json.dump(Lf, open(os.path.join(od, f'{panel}.json'), 'w'))
        print('[p102 fix] lists', panel, out['identity'][panel], out['moved'][panel], flush=True)
    _save_ev('lists.json', out)


def stage_capture():
    # p100_jnp.capture と同じ (capture の pkl は Ahmed の casmi の名前を含むので Ahmed の code を先に)
    v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    D = pickle.load(open(os.path.join(MAIN, 'processed/p096/c1/none/capture/cell10.pkl'), 'rb'))
    B0 = D['names']['BASE']

    def mk(Lpath):
        L = json.load(open(Lpath))
        return {m: (list(L[str(m)]['smis']), list(L[str(m)]['keys']), float(B0[m][2]), list(L[str(m)]['scs']), list(L[str(m)]['forms']))
                for m in B0}
    # identity: 同じ関数で own_d の list から作った BASE = PROP-100 の own_d_capture の BASE
    ref = pickle.load(open(os.path.join(P100, 'c1', 'own_d_capture.pkl'), 'rb'))['names']['BASE']
    b_own = mk(os.path.join(P100, 'lists', 'own_d', 'jnp_c1.json'))
    nz = lambda t: [list(x) if isinstance(x, (list, tuple)) else x for x in t]  # noqa: E731
    mis = [m for m in B0 if nz(b_own[m]) != nz(ref[m])]
    assert not mis, f'capture の作り方が PROP-100 own_d_capture を再現しない {len(mis)} {mis[:3]}'
    D2 = dict(D, names=dict(D['names']))
    D2['names']['BASE'] = mk(os.path.join(P102, 'lists', ARM, 'jnp_c1.json'))
    ch = sum(D2['names']['BASE'][m][1][:25] != list(ref[m][1][:25]) for m in B0)
    assert ch > 0, 'own_d_fix の上位 25 本が own_d と 1 分子も違わない (配線)'
    os.makedirs(os.path.join(P102, 'c1'), exist_ok=True)
    pickle.dump(D2, open(os.path.join(P102, 'c1', f'{ARM}_capture.pkl'), 'wb'), protocol=4)
    print(f'[p102 fix] capture を書いた (own_d と上位 25 本が違う分子 {ch}/{len(B0)}、identity 0 差)', flush=True)
    o = json.load(open(os.path.join(EV, 'lists.json')))
    o['capture'] = dict(n=len(B0), identity_vs_p100_own_d_capture=0, top25_changed_vs_own_d=int(ch))
    _save_ev('lists.json', o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train', 'lists', 'capture'])
    a = ap.parse_args()
    {'train': stage_train, 'lists': stage_lists, 'capture': stage_capture}[a.stage]()
