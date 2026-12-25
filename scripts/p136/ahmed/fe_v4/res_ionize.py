"""Resources of the 'ionize' family (fams/ionize.py).

  python work/analysis/fe_v4/res_ionize.py --step rec --procs 4   -> res/ionize/pool_ionrec.npy (by pid),
                                                                     res/ionize/train_ionrec.npy (by train sid)
  python work/analysis/fe_v4/res_ionize.py --step fit --procs 4   -> res/ionize/model_k{0..K-1}.txt (multiclass
                                                                     LightGBM, cross-fit by score-key hash),
                                                                     res/ionize/pool_lp.npy (by pid), meta.json
     (shipped model = defaults: --lr 0.08 --leaves 31 --es 40; ~36 min on the loaded machine, 4 threads)

Records are intrinsic chemistry of the SMILES (fams.ionize.ion_record). Train structures that share a score key with a
pool entry reuse that entry's record (same structure after tautomer canonicalisation); the rest are computed.
Model training uses ONLY spectra of structures whose work/split.parquet fold == 'train'; the target is the adduct /
polarity of each spectrum, never train membership.
"""
import os, sys, time, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'res', 'ionize')


def rec_chunk(smis):
    from fams.ionize import ion_record, ION_FIELDS
    return np.stack([ion_record(s) for s in smis]) if len(smis) else np.zeros((0, len(ION_FIELDS)), np.float32)


def run_recs(smis, procs, name):
    import multiprocessing as mp
    t0 = time.time()
    chunks = [smis[i:i + 1000] for i in range(0, len(smis), 1000)]
    parts = []
    with mp.get_context('spawn').Pool(procs) as pool:
        for i, r in enumerate(pool.imap(rec_chunk, chunks, chunksize=1)):
            parts.append(r)
            if i % 50 == 0:
                print(f'  {name}: {i+1}/{len(chunks)} chunks {time.time()-t0:.0f}s', flush=True)
    out = np.concatenate(parts).astype(np.float32)
    print(f'{name}: {out.shape} {time.time()-t0:.0f}s', flush=True)
    return out


def step_rec(a):
    os.makedirs(OUT, exist_ok=True)
    pm = pd.read_parquet(f'{ROOT}/work/pool_meta.parquet', columns=['key', 'smiles'])
    if not os.path.exists(f'{OUT}/pool_ionrec.npy'):
        np.save(f'{OUT}/pool_ionrec.npy', run_recs(list(pm.smiles.values), a.procs, 'pool'))
    prec = np.load(f'{OUT}/pool_ionrec.npy', mmap_mode='r')
    tr = pd.read_parquet(f'{ROOT}/work/train_structs.parquet', columns=['sid', 'smiles', 'key']).sort_values('sid')
    assert (tr.sid.values == np.arange(len(tr))).all()
    k2p = dict(zip(pm.key.values, range(len(pm))))
    pid = np.array([k2p.get(k, -1) for k in tr.key.values], np.int64)
    miss = np.flatnonzero(pid < 0)
    print(f'train structures {len(tr)}, reuse pool record {int((pid >= 0).sum())}, compute {len(miss)}', flush=True)
    R = np.zeros((len(tr), prec.shape[1]), np.float32)
    R[pid >= 0] = prec[pid[pid >= 0]]
    if len(miss):
        R[miss] = run_recs(list(tr.smiles.values[miss]), a.procs, 'train-extra')
    np.save(f'{OUT}/train_ionrec.npy', R)


PARAMS = dict(objective='multiclass', learning_rate=0.08, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, max_bin=63, verbose=-1, seed=0,
              bagging_seed=0, feature_fraction_seed=0, deterministic=True, force_row_wise=True)


def training_rows():
    """Unique (sid, lib, class) tuples of library spectra of fold=='train' structures (target = adduct class)."""
    from fams.ionize import adduct_class, CLASSES
    sm = pd.read_parquet(f'{ROOT}/work/spec_meta.parquet', columns=['adduct', 'lib', 'mode', 'sid'])
    sp = pd.read_parquet(f'{ROOT}/work/split.parquet', columns=['sid', 'key', 'fold']).sort_values('sid')
    assert (sp.sid.values == np.arange(len(sp))).all()
    sm = sm[sp.fold.values[sm.sid.values] == 'train']
    u = sm.drop_duplicates(['sid', 'lib', 'mode', 'adduct'])
    cmap = {(a, m): adduct_class(a, m) for a, m in set(zip(u.adduct.values, u['mode'].values))}
    u = u.assign(cls=[cmap[(a, m)] for a, m in zip(u.adduct.values, u['mode'].values)])
    u = u.drop_duplicates(['sid', 'lib', 'cls']).reset_index(drop=True)
    print(f'training tuples {len(u)}, structures {u.sid.nunique()}, libs {sorted(u.lib.unique())}', flush=True)
    print(pd.Series(np.bincount(u.cls.values, minlength=len(CLASSES)), index=CLASSES).to_string(), flush=True)
    return u, sp.key.values


def step_fit(a):
    import lightgbm as lgb
    from fams.ionize import (K_FOLD, CLASSES, N_CLS, FEAT_COLS, ION_FIELDS, MARG_LIBS, key_fold, predict_lp)
    t0 = time.time()
    u, skey = training_rows()
    MD = os.path.join(HERE, 'res', a.out); os.makedirs(MD, exist_ok=True)
    trec = np.load(f'{OUT}/train_ionrec.npy', mmap_mode='r')
    sids = u.sid.values
    X = np.concatenate([np.asarray(trec[sids], np.float32), u.lib.values.astype(np.float32)[:, None]], 1)
    y = u.cls.values.astype(np.int32)
    ukeys = pd.unique(skey[sids])
    kf_of = {k: key_fold(k, K_FOLD) for k in ukeys}
    kf = np.array([kf_of[k] for k in skey[sids]])
    inner = np.array([key_fold(k, 20) == 0 for k in skey[sids]])        # early-stopping holdout (by structure key)
    lib_ix = FEAT_COLS.index('lib')
    params = dict(PARAMS, learning_rate=a.lr, num_leaves=a.leaves)
    p = dict(params, num_class=N_CLS, num_threads=a.procs)
    boosters, diag = [], {}
    oof = np.zeros((len(y), N_CLS))
    for k in range(K_FOLD):
        tr = (kf != k) & ~inner; va = (kf != k) & inner
        dtr = lgb.Dataset(X[tr], y[tr], feature_name=FEAT_COLS, categorical_feature=[lib_ix], free_raw_data=True)
        dva = lgb.Dataset(X[va], y[va], reference=dtr)
        b = lgb.train(dict(p, metric='multi_logloss'), dtr, 1500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(a.es, verbose=False), lgb.log_evaluation(100)])
        b.save_model(f'{MD}/model_k{k}.txt', num_iteration=b.best_iteration)
        b = lgb.Booster(model_file=f'{MD}/model_k{k}.txt')
        boosters.append(b)
        te = kf == k
        oof[te] = b.predict(X[te], num_threads=a.procs)
        print(f'fold {k}: best_iter {b.current_iteration()} ({time.time()-t0:.0f}s)', flush=True)
    # diagnostics: OOF log loss of chemistry+lib model vs the lib-only class prior
    ll = -np.log(np.clip(oof[np.arange(len(y)), y], 1e-9, 1))
    prior = np.zeros((int(X[:, lib_ix].max()) + 1, N_CLS))
    np.add.at(prior, (X[:, lib_ix].astype(int), y), 1.0); prior = (prior + 1) / (prior + 1).sum(1, keepdims=True)
    ll0 = -np.log(prior[X[:, lib_ix].astype(int), y])
    diag['oof_logloss'] = float(ll.mean()); diag['lib_prior_logloss'] = float(ll0.mean())
    per = {}
    for c in range(N_CLS):
        m = y == c
        if m.sum():
            per[CLASSES[c]] = dict(n=int(m.sum()), ll=float(ll[m].mean()), ll_prior=float(ll0[m].mean()))
    diag['per_class'] = per
    print(json.dumps(diag, indent=1), flush=True)
    meta = dict(classes=CLASSES, feat_cols=FEAT_COLS, k=K_FOLD, marg_libs=list(MARG_LIBS), params=params,
                n_rows=int(len(y)), best_iter=[int(b.current_iteration()) for b in boosters], diag=diag)
    json.dump(meta, open(f'{MD}/meta.json', 'w'), indent=1)
    # pool table: library-marginalised log P by pid (cross-fit fold of the pool entry's score key)
    pm = pd.read_parquet(f'{ROOT}/work/pool_meta.parquet', columns=['key'])
    prec = np.load(f'{OUT}/pool_ionrec.npy', mmap_mode='r')
    pk = np.array([key_fold(k, K_FOLD) for k in pm.key.values])
    lp = np.zeros((len(pm), N_CLS), np.float32)
    B = 50000
    for s in range(0, len(pm), B):
        lp[s:s + B] = predict_lp(np.asarray(prec[s:s + B]), pk[s:s + B], boosters, threads=a.procs)
        if (s // B) % 4 == 0:
            print(f'  pool lp {s + B}/{len(pm)} ({time.time()-t0:.0f}s)', flush=True)
    assert np.isfinite(lp).all()
    np.save(f'{MD}/pool_lp.npy', lp)
    print(f'fit done {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--step', required=True); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--out', default='ionize'); ap.add_argument('--lr', type=float, default=0.08)
    ap.add_argument('--leaves', type=int, default=31); ap.add_argument('--es', type=int, default=40)
    a = ap.parse_args()
    if a.step == 'rec':
        step_rec(a)
    elif a.step == 'fit':
        step_fit(a)
