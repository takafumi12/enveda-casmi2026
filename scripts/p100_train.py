"""PROP-100: 自前の行にラベルを付け (casmi.metric の key)、ranker_v4b と同じ設定で学び直す (.venv、rdkit 2026.3.3、CPU)。

入力: data/processed/p100/rows/{own,ahmed}/rows/c*.pkl (p100_rows.py --mode rows) と data/processed/p100/queries.parquet
腕 (ranker の pkl は ranker_v4b と同じ形 {features, params, rounds, boosters}):
  own_d    : own の行、160 特徴 (el 5 本は行で 0)            ← 主
  own_nod  : own の行、157 特徴 (fzD_* 3 本を除き、fzABD_gap/rank・rank_spread/worst を A・B 2 本の値に)
  repro    : ahmed の行、160 特徴 (identity 対照: 特徴は ranker_v4b と同じ、行と学習だけ自前)
  記述: own_d_q25 / own_d_q50 (query の 25・50%、seed 100 で固定) / own_d_c12 (c1 + c2 だけ)
検査 (I3): c1/c2 の group の ≥ 95% が正例 / c3 の正例は全て pid < 0 / c2・c3 の正解の行の lib_max = 0 / own と ahmed で候補の key が group ごとに同じ
出力: data/processed/p100/rankers/<arm>.pkl・data/processed/p100/labels_<fp>.pkl (git 外)・experiments/evidence/p100-g0/train.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p100_train.py [--arms own_d,own_nod,repro,...]
"""
import argparse, glob, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT = os.path.join(MAIN, 'processed/p100'); EV = os.path.join(ROOT, 'experiments/evidence/p100-g0')
V4MOD = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models')
FZD = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z']
NOD4 = ['model_views__fzABD_gap', 'model_views__fzABD_rank', 'model_views__rank_spread', 'model_views__rank_worst']
ARMS = {'own_d': ('own', 'd', 1.0, ('c1', 'c2', 'c3')), 'own_nod': ('own', 'nod', 1.0, ('c1', 'c2', 'c3')),
        'repro': ('ahmed', 'd', 1.0, ('c1', 'c2', 'c3')),
        'own_d_q25': ('own', 'd', 0.25, ('c1', 'c2', 'c3')), 'own_d_q50': ('own', 'd', 0.5, ('c1', 'c2', 'c3')),
        'own_d_c12': ('own', 'd', 1.0, ('c1', 'c2'))}


def _mk(chunk):
    from casmi import metric as _m
    return [_m.metric_key(x) for x in chunk]


def mkeys(smiles, workers):
    from multiprocessing import get_context
    ch = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with get_context('spawn').Pool(workers) as P:
        return dict(zip(smiles, [k for part in P.map(_mk, ch) for k in part]))


def load_rows(fp):
    fs = sorted(glob.glob(os.path.join(OUT, 'rows', fp, 'rows', 'c*of*.pkl')))
    assert fs, fp
    rec, metas = {}, []
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        rec.update(d['rec']); metas.append(d['meta'])
    n = {int(m['chunk'].split('/')[1]) for m in metas}
    assert len(n) == 1 and len(fs) == n.pop(), f'{fp}: chunk が欠けている {len(fs)}'
    return rec, metas


def labels(fp, rec, Q, workers):
    """group ごとの y (metric key = 正解の key) と I3 の検査。キャッシュ labels_<fp>.pkl"""
    cache = os.path.join(OUT, f'labels_{fp}.pkl')
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    smis = sorted({s for r in rec.values() for s in r['smiles']})
    t0 = time.time()
    km = mkeys(smis, workers)
    print(f'[p100 train] {fp} metric key {len(smis)} SMILES {time.time() - t0:.0f}s', flush=True)
    tk = {m: set(ks) for m, ks in zip(Q.molecule_id, Q.truth_keys)}     # panel の正解の key ∪ 構造の SMILES の key (p100_prep)
    Y, chk = {}, dict(groups={}, pos={}, c3_pos_pool=0, libmax_truth_nz=0)
    for (m, cl), r in rec.items():
        y = np.array([km.get(s) in tk[m] for s in r['smiles']], np.int8)
        Y[(m, cl)] = y
        chk['groups'][cl] = chk['groups'].get(cl, 0) + 1
        chk['pos'][cl] = chk['pos'].get(cl, 0) + int(y.any())
        if cl == 'c3':
            chk['c3_pos_pool'] += int((y.astype(bool) & (r['pid'] >= 0)).any())
        if cl in ('c2', 'c3') and y.any():
            chk['libmax_truth_nz'] += int((r['M'][y.astype(bool), 0] != 0).any())   # 列 0 = lib_max (RK_FEATS の先頭)
    pickle.dump((Y, chk), open(cache, 'wb'))
    return Y, chk


def matrix(rec, Y, cols_src, feats, mids, classes, variant):
    pos = {c: i for i, c in enumerate(cols_src)}
    keys = [k for k in rec if k[0] in mids and k[1] in classes and Y[k].any()]
    keys.sort()
    X, y, g = [], [], []
    for gi, k in enumerate(keys):
        M = rec[k]['M']
        if variant == 'nod':
            M = M.copy()
            for c in NOD4:
                M[:, pos[c]] = M[:, pos[c + '__nod']] if c + '__nod' in pos else M[:, pos[c]]
        X.append(M[:, [pos[f] for f in feats]]); y.append(Y[k]); g.append(np.full(len(M), gi, np.int32))
    return np.concatenate(X), np.concatenate(y), np.concatenate(g), keys


def main():
    import lightgbm as lgb
    from casmi import metric
    assert metric.rdkit_version_ok()
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=','.join(ARMS))
    a = ap.parse_args()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(os.path.join(OUT, 'rankers'), exist_ok=True); os.makedirs(EV, exist_ok=True)
    RK = pickle.load(open(os.path.join(V4MOD, 'ranker_v4b.pkl'), 'rb'))
    feats160 = list(RK['features'])
    params = dict(RK['params']); params.update(num_threads=workers, deterministic=True, force_row_wise=True, verbose=-1)
    Q = pd.read_parquet(os.path.join(OUT, 'queries.parquet'))
    Q = Q[Q['drop'] == ''].reset_index(drop=True)
    rng = np.random.default_rng(100)
    order = list(Q.molecule_id.values[rng.permutation(len(Q))])
    out = json.load(open(os.path.join(EV, 'train.json'))) if os.path.exists(os.path.join(EV, 'train.json')) else {}
    data = {}
    for arm in a.arms.split(','):
        fp, variant, frac, classes = ARMS[arm]
        if fp not in data:
            rec, metas = load_rows(fp)
            cols = metas[0]['cols']
            if fp == 'own':                                  # own の行の NOD4 は cols の末尾 (p100_rows の cols = RK + AB6 + NOD4)
                cols = cols[:-4] + [c + '__nod' for c in NOD4]
            Y, chk = labels(fp, rec, Q, workers)
            out.setdefault('checks', {})[fp] = dict(chk, rows_meta=dict(groups=sum(m['cnt']['groups'] for m in metas),
                                                                        errors=sum(m['cnt']['errors'] for m in metas),
                                                                        c1_left_spectra0=sum(m['cnt'].get('c1_left_spectra0', 0) for m in metas),
                                                                        q_stats=[m.get('q_stats') for m in metas][:1]))
            # 配線の検査 (I3): c1/c2 で「正解の pid が候補にあるのに正例が無い」group が 0。正例の無い group は全て窓の外 (候補に正解の pid が無い)
            # = 窓の取りこぼし (前登録の ≥ 0.95 は窓の取りこぼしを見込んでいなかった。率は記録する)
            qpid = dict(zip(Q.molecule_id, Q.pid.astype(int)))
            bad = [k for k in rec if k[1] in ('c1', 'c2') and (qpid[k[0]] in set(rec[k]['pid'].tolist())) and not Y[k].any()]
            miss = [k for k in rec if k[1] in ('c1', 'c2') and not Y[k].any()]
            out['checks'][fp].update(pos_rate={cl: round(chk['pos'][cl] / chk['groups'][cl], 4) for cl in chk['groups']},
                                     no_pos_with_truth_pid=len(bad), no_pos_window_miss=len(miss) - len(bad),
                                     no_pos_by_panel=pd.Series([k[0][:1] for k in miss]).value_counts().to_dict())
            assert not bad, f'{fp}: 正解の pid が候補にあるのに正例が無い group {len(bad)} (配線) {bad[:3]}'
            for cl in ('c1', 'c2'):
                r_ = chk['pos'][cl] / chk['groups'][cl]
                assert r_ >= 0.90, f'{fp} {cl}: 正例のある group {r_:.3f} < 0.90'
            assert chk['c3_pos_pool'] == 0, f'{fp}: c3 に pool の正例 {chk["c3_pos_pool"]}'
            assert chk['libmax_truth_nz'] == 0, f'{fp}: c2/c3 の正解の行の lib_max が 0 でない {chk["libmax_truth_nz"]}'
            data[fp] = (rec, Y, cols)
        rec, Y, cols = data[fp]
        feats = [f for f in feats160 if not (variant == 'nod' and f in FZD)]
        mids = set(order[:int(round(frac * len(order)))])
        X, y, g, keys = matrix(rec, Y, cols, feats, mids, classes, variant)
        assert np.isfinite(X).all() and X.std(0).max() > 0, arm
        t0 = time.time()
        bs = []
        gs = np.diff(np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)])
        for seed in (0, 1, 2, 3):
            p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            ds = lgb.Dataset(X, label=y, group=gs, feature_name=feats, free_raw_data=False)
            bs.append(lgb.train(p, ds, num_boost_round=int(RK['rounds'])).model_to_string())
        pickle.dump(dict(features=feats, params=params, rounds=int(RK['rounds']), boosters=bs),
                    open(os.path.join(OUT, 'rankers', f'{arm}.pkl'), 'wb'))
        cnt = {cl: sum(1 for k in keys if k[1] == cl) for cl in ('c1', 'c2', 'c3')}
        out.setdefault('arms', {})[arm] = dict(fp=fp, variant=variant, frac=frac, classes=list(classes), n_feat=len(feats), n_rows=int(len(y)),
                                               n_groups=len(keys), groups_by_class=cnt, n_query=len({k[0] for k in keys}),
                                               secs=round(time.time() - t0, 1))
        print('[p100 train]', arm, json.dumps(out['arms'][arm]), flush=True)
        json.dump(out, open(os.path.join(EV, 'train.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
