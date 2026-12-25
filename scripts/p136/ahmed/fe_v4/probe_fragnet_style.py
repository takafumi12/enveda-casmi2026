"""Style-leak probe for fams/fragnet (diagnostic): the SAME molecule written in train style (InChI-derived SMILES) and in
COCONUT style (keys whose two SMILES differ), scored against one of its own library spectra inside a group of
same-formula pool decoys. A family that encodes provenance through SMILES style scores the train-style version higher.
Structures used in the fragnet training sets are excluded.

  python work/analysis/fe_v4/probe_fragnet_style.py [--n 1500]
"""
import os, sys, argparse, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'fams'))
import numpy as np, pandas as pd
import ctxlib
import fragnet as F
import res_fragnet as RF


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1500); a = ap.parse_args()
    W = RF._winit()
    import lightgbm as lgb
    A = F.StageA(os.path.join(F.RES, 'stageA.npz')); B = lgb.Booster(model_file=os.path.join(F.RES, 'stageB.txt'))
    L = W['L']
    t = pd.read_parquet(f'{RF.WORK}/train_structs.parquet', columns=['sid', 'key', 'smiles'])
    c = pd.read_parquet(f'{RF.WORK}/coconut_structs.parquet', columns=['key', 'smiles']).drop_duplicates('key')
    m = t.merge(c, on='key', suffixes=('_t', '_c'))
    m = m[m.smiles_t != m.smiles_c]
    used = {s['sid'] for s in pickle.load(open(f'{RF.OUT}/sets.pkl', 'rb'))}
    m = m[~m.sid.isin(used)]
    pm = pd.read_parquet(f'{RF.WORK}/pool_meta.parquet', columns=['key', 'formula'])
    sp = pd.read_parquet(f'{RF.WORK}/split.parquet')
    hold = set(sp.key[sp.fold != 'train'])
    okp = ~pm.key.isin(hold).values
    byf = pm[okp].groupby('formula').groups
    key2f = dict(zip(pm.key.values, pm.formula.values))
    rng = np.random.default_rng(0)
    so = np.argsort(L.sid, kind='mergesort'); sst = np.searchsorted(L.sid[so], np.arange(L.sid.max() + 2))
    rows = []
    for sid, key, st_, sc_ in m.sample(frac=1.0, random_state=0).itertuples(index=False):
        if len(rows) >= a.n:
            break
        specs = so[sst[sid]:sst[sid + 1]]
        f = key2f.get(key)
        if len(specs) == 0 or f is None:
            continue
        dec = [int(p) for p in byf.get(f, []) if pm.key.values[p] != key]
        if len(dec) < 3:
            continue
        dec = sorted(rng.permutation(dec)[:20].tolist())
        spec = RF.load_spec(L, int(rng.choice(specs)))
        pk = F.peaks_of([spec])
        if pk is None:
            continue
        rt = F.mol_record(st_); rc = F.mol_record(sc_)
        if rt is None or rc is None:
            continue
        same = all(np.array_equal(np.sort(rt[k]), np.sort(rc[k])) for k in ('amass', 'kind')) and \
            np.array_equal(np.sort(rt['bring']), np.sort(rc['bring']))
        recs = [rt, rc] + [W['R'].get(p) for p in dec]
        # score each version against the decoys WITHOUT the other version in the group (two groups)
        out = []
        for drop in (1, 0):
            rr = [r for i, r in enumerate(recs) if i != drop]
            pc = F.prep_cands(rr, pk); ag = F.agg_cands(A, pc, pk)[:, 0, :]
            s = B.predict(F.stageB_features(ag).astype(np.float32), num_threads=1)
            out.append((s[0], float((s[1:] < s[0]).mean() + 0.5 * (s[1:] == s[0]).mean())))
        rows.append(dict(sid=sid, rec_equal=same, s_train=out[0][0], s_coco=out[1][0], win_train=out[0][1], win_coco=out[1][1]))
    R = pd.DataFrame(rows)
    R['d'] = R.s_train - R.s_coco
    print(f'{len(R)} molecules (train vs COCONUT SMILES differ; not in the fragnet training sets); records identical for '
          f'{R.rec_equal.mean():.3f}')
    for nm, g in (('all', R), ('records differ', R[~R.rec_equal])):
        print(f'  {nm:15s} n={len(g):5d}  mean score train-style {g.s_train.mean():+.4f} COCONUT-style {g.s_coco.mean():+.4f} '
              f'diff {g.d.mean():+.4f} (sd {g.d.std():.4f}; share train>coco {(g.d > 0).mean():.3f}, < {(g.d < 0).mean():.3f}); '
              f'share of decoys below: train-style {g.win_train.mean():.4f} COCONUT-style {g.win_coco.mean():.4f}')


if __name__ == '__main__':
    main()
