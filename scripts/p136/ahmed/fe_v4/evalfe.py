"""Honest OOF evaluation of fe_v4 feature families on sim10_s2 (engine v6.3, A+B, moderate generation).

  python work/analysis/fe_v4/evalfe.py --fams model_views --tag mv            # base(89) vs base + family
  python work/analysis/fe_v4/evalfe.py --fams model_views,isomer --drop fz_top --tag x

Protocol (fixed across variants, so deltas are paired):
  * groups = sim10_s2 queries that have a replayed context for EVERY requested family, with >= 1 truth row;
  * 5-fold structure-grouped CV (fold = seeded permutation of unique sids), LightGBM lambdarank (ranker_ab params,
    lr 0.05, 300 rounds unless changed), identical seeds;
  * metric: per-group reciprocal rank of the truth with AVERAGE ties, 0 beyond rank 25 (== the LB metric);
  * report MRR by fold (np / nplib) x regime, aggregates (c1 / c2fam = c2 + c2L* / c3fam = c3 + c3L0.85 / all),
    c2fam tempered-weighted toward COCONUT-like chemistry (w = exp(0.5 g), diag_fpnet density ratio), and a paired
    Poisson bootstrap over structures (90% CI) for every delta;
  * provenance diagnostic (c2fam): share of train-derived (src 1/3) vs COCONUT-only (src 2) decoys ranked below the
    truth, base vs variant -- a family that lifts the truth mostly over COCONUT decoys is suspected of provenance use.
"""
import os, sys, time, glob, json, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import ctxlib

FE = os.environ.get('FE_FEATS') or os.path.join(HERE, 'feats'); EV = os.environ.get('FE_EVAL') or os.path.join(HERE, 'eval')
PARAMS = {'objective': 'lambdarank', 'metric': 'None', 'learning_rate': 0.05, 'num_leaves': 63, 'min_data_in_leaf': 40,
          'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0, 'max_depth': -1,
          'lambdarank_truncation_level': 30, 'label_gain': [0, 1], 'verbose': -1}
C2FAM = ('c2', 'c2L0.85', 'c2L0.70', 'c2L0.55'); C3FAM = ('c3', 'c3L0.85')


def load_family(name):
    d = {}; names = None
    for f in sorted(glob.glob(f'{FE}/{name}/*.npz')):
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z['names']]
        if names is None:
            names = nm
        assert nm == names, (name, f)
        off = np.r_[0, np.cumsum(z['n'])]
        F = z['F']
        for i, u in enumerate(z['ug']):
            d[int(u)] = F[off[i]:off[i + 1]]
    return d, names or []


def rr_groups(score, y, starts, ends):
    out = np.zeros(len(starts))
    for i, (a, b) in enumerate(zip(starts, ends)):
        ys = y[a:b]
        if ys.max() <= 0:
            continue
        ss = score[a:b]; ts = ss[ys > 0].max()
        r = 1 + (ss > ts).sum() + 0.5 * ((ss == ts).sum() - 1)
        out[i] = 1.0 / r if r <= 25 else 0.0
    return out


def oof(X, y, gsz, gfold, names, rounds, threads, seed=0, gw=None):
    """gw: optional per-GROUP training weight (applied to every row of the group; lambdarank multiplies each row's
    gradient by its weight)."""
    import lightgbm as lgb
    rowfold = np.repeat(gfold, gsz)
    roww = None if gw is None else np.repeat(gw, gsz).astype(np.float32)
    pred = np.zeros(len(y))
    for k in range(5):
        tr = rowfold != k; te = ~tr
        p = dict(PARAMS, num_threads=threads, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        ds = lgb.Dataset(X[tr], label=y[tr], group=gsz[gfold != k], feature_name=names, free_raw_data=True,
                         weight=None if roww is None else roww[tr])
        b = lgb.train(p, ds, rounds)
        pred[te] = b.predict(X[te], num_threads=threads)
    return pred


def boot(delta, sid, mask, w=None, B=1000, seed=0):
    """Paired Poisson bootstrap over structures: mean delta and 90% CI on the masked groups."""
    d = delta[mask]; s = sid[mask]; ww = np.ones(len(d)) if w is None else w[mask]
    if len(d) == 0:
        return (np.nan, np.nan, np.nan, 0)
    us, inv = np.unique(s, return_inverse=True)
    sd = np.bincount(inv, weights=d * ww, minlength=len(us)); sw = np.bincount(inv, weights=ww, minlength=len(us))
    r = np.random.default_rng(seed).poisson(1.0, (B, len(us)))
    bm = (r @ sd) / np.maximum(r @ sw, 1e-12)
    return (float(sd.sum() / sw.sum()), float(np.quantile(bm, 0.05)), float(np.quantile(bm, 0.95)), int(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', default=''); ap.add_argument('--drop', default=''); ap.add_argument('--tag', required=True)
    ap.add_argument('--rounds', type=int, default=300); ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--only', default='')   # keep only these new feats
    ap.add_argument('--base_drop', default='')   # drop from the BASE too (ablation of base features)
    ap.add_argument('--bag', type=int, default=1)   # average OOF predictions over seeds seed..seed+bag-1 (both arms)
    ap.add_argument('--train_w', default='')   # variant arm only: '' | 'wtemp' (chem density-ratio toward COCONUT) | 'regime:c2L0.55=2,...'
    ap.add_argument('--train_w_both', action='store_true')   # apply train_w to the base arm too
    a = ap.parse_args()
    os.makedirs(EV, exist_ok=True)
    t0 = time.time()
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    fams = [f for f in a.fams.split(',') if f]
    FD = {}; fnames = []
    for f in fams:
        d, nm = load_family(f); FD[f] = d; fnames += [f'{f}:{x}' for x in nm]
    ids, _ = load_family('ids')
    cov = set(ids)
    for f in fams:
        cov &= set(FD[f])
    m = meta[meta.ug.isin(cov) & (meta.has_truth > 0)].sort_values('ug').reset_index(drop=True)
    ugs = m.ug.values
    only = set(x for x in a.only.split(',') if x)
    drop = set(x for x in a.drop.split(',') if x)
    bdrop = set(x for x in a.base_drop.split(',') if x)
    BF = base.features
    bcols = [i for i, f in enumerate(BF) if f not in bdrop]
    newcols = [j for j, f in enumerate(fnames) if f not in drop and f.split(':')[1] not in drop and (not only or f in only or f.split(':')[1] in only)]
    Xb, Xn, Y, PID, gsz = [], [], [], [], []
    for u in ugs:
        X, y = base.get(u)
        Xb.append(X[:, bcols]); Y.append(y); gsz.append(len(y)); PID.append(ids[u][:, 0])
        Xn.append(np.concatenate([FD[f][u] for f in fams], 1)[:, newcols] if fams else np.zeros((len(y), 0), np.float32))
    Xb = np.concatenate(Xb).astype(np.float32); Xn = np.concatenate(Xn).astype(np.float32); Y = np.concatenate(Y)
    PID = np.concatenate(PID).astype(np.int64); gsz = np.array(gsz)
    usid = np.unique(m.sid.values); perm = np.random.default_rng(0).permutation(len(usid))
    fos = dict(zip(usid, perm % 5)); gfold = np.array([fos[s] for s in m.sid.values])
    starts = np.r_[0, np.cumsum(gsz)[:-1]]; ends = np.cumsum(gsz)
    bnames = [BF[i] for i in bcols]; nnames = [fnames[j].replace(':', '__') for j in newcols]
    print(f'groups {len(m)} rows {len(Y)} new feats {len(nnames)} ({time.time()-t0:.0f}s)', flush=True)
    # base OOF cached by (group set, base cols, rounds, seed)
    h = hashlib.md5((','.join(map(str, ugs)) + '|' + ','.join(bnames) + f'|{a.rounds}|{a.seed}' + (f'|bag{a.bag}' if a.bag > 1 else '')).encode()).hexdigest()[:12]
    bf = f'{EV}/base_{h}.npy'
    if os.path.exists(bf):
        pb = np.load(bf)
    else:
        pb = np.mean([oof(Xb, Y, gsz, gfold, bnames, a.rounds, a.threads, a.seed + k) for k in range(a.bag)], 0); np.save(bf, pb)
    print(f'  base OOF done ({time.time()-t0:.0f}s)', flush=True)
    gw = None
    if a.train_w:
        if a.train_w == 'wtemp':
            gq0 = pd.read_csv(os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv')).groupby('sid').g.mean()
            g0 = m.sid.map(gq0).values; cap0 = np.nanquantile(g0, 0.98)
            gw = np.where(np.isfinite(g0), np.exp(0.5 * np.clip(g0, None, cap0)), 1.0)
            gw = gw / gw.mean()
        elif a.train_w.startswith('regime:'):
            rw = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in a.train_w[7:].split(',')}
            gw = np.array([rw.get(r, 1.0) for r in m.regime.values])
        else:
            raise SystemExit(f'unknown --train_w {a.train_w}')
        if a.train_w_both:
            pb = np.mean([oof(Xb, Y, gsz, gfold, bnames, a.rounds, a.threads, a.seed + k, gw) for k in range(a.bag)], 0)
    XX = np.concatenate([Xb, Xn], 1)
    if len(nnames) or gw is not None:
        pv = np.mean([oof(XX, Y, gsz, gfold, bnames + nnames, a.rounds, a.threads, a.seed + k, gw) for k in range(a.bag)], 0)
    else:
        pv = pb
    print(f'  variant OOF done ({time.time()-t0:.0f}s)', flush=True)
    rb = rr_groups(pb, Y, starts, ends); rv = rr_groups(pv, Y, starts, ends)
    m['rr_base'] = rb; m['rr_new'] = rv; m['d'] = rv - rb
    _gp = os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv')
    _no_g = not os.path.exists(_gp) and bool(os.environ.get('P136_NO_G'))   # P136: 包みに無い診断の表。無ければ C2FAM_wt は重みなし (= C2FAM)
    gq = pd.Series(dtype=float) if _no_g else pd.read_csv(_gp).groupby('sid').g.mean()
    g = m.sid.map(gq).values.astype(float); cap = np.nanquantile(g, 0.98) if np.isfinite(g).any() else np.inf
    m['w_temp'] = np.where(np.isfinite(g), np.exp(0.5 * np.clip(g, None, cap)), 1.0)
    sid = m.sid.values; d = m.d.values
    rows = []
    for fold in ('np', 'nplib', 'all'):
        fm = np.ones(len(m), bool) if fold == 'all' else (m.fold.values == fold)
        for reg in ['c1', 'c2', 'c2L0.85', 'c2L0.70', 'c2L0.55', 'c3', 'c3L0.85', 'C2FAM', 'C3FAM', 'ALL', 'C2FAM_wt']:
            if reg == 'C2FAM' or reg == 'C2FAM_wt':
                rm = m.regime.isin(C2FAM).values
            elif reg == 'C3FAM':
                rm = m.regime.isin(C3FAM).values
            elif reg == 'ALL':
                rm = np.ones(len(m), bool)
            else:
                rm = m.regime.values == reg
            mk = fm & rm
            w = m.w_temp.values if reg == 'C2FAM_wt' else None
            est, lo, hi, n = boot(d, sid, mk, w)
            ww = np.ones(mk.sum()) if w is None else w[mk]
            rows.append(dict(fold=fold, regime=reg, n=n, base=float(np.average(rb[mk], weights=ww)) if n else np.nan,
                             new=float(np.average(rv[mk], weights=ww)) if n else np.nan, d=est, lo90=lo, hi90=hi))
    R = pd.DataFrame(rows)
    # provenance diagnostic on c2fam groups
    src = ctxlib.Resources.__new__(ctxlib.Resources)
    psrc = pd.read_parquet(os.path.join(ctxlib.ROOT, 'work/pool_meta.parquet'), columns=['src']).src.values
    prov = {}
    for nm_, p in (('base', pb), ('new', pv)):
        below_tr = n_tr = below_co = n_co = 0.0
        for i in np.flatnonzero(m.regime.isin(C2FAM).values):
            a_, b_ = starts[i], ends[i]; ys = Y[a_:b_]; ss = p[a_:b_]; pid = PID[a_:b_]
            ts = ss[ys > 0].max(); dec = (ys == 0) & (pid >= 0)
            s_ = np.where(dec, psrc[np.maximum(pid, 0)], 0)
            tr = dec & ((s_ == 1) | (s_ == 3)); co = dec & (s_ == 2)
            below_tr += (ss[tr] < ts).sum() + 0.5 * (ss[tr] == ts).sum(); n_tr += tr.sum()
            below_co += (ss[co] < ts).sum() + 0.5 * (ss[co] == ts).sum(); n_co += co.sum()
        prov[nm_] = dict(win_vs_train=below_tr / max(n_tr, 1), win_vs_coconut=below_co / max(n_co, 1))
    out = dict(tag=a.tag, fams=fams, drop=sorted(drop), base_drop=sorted(bdrop), n_groups=int(len(m)), new_feats=nnames,
               rounds=a.rounds, seed=a.seed, bag=a.bag, train_w=a.train_w, train_w_both=a.train_w_both, prov=prov, table=R.to_dict('records'), time_s=time.time() - t0)
    out['p136_no_g'] = _no_g   # P136
    json.dump(out, open(f'{EV}/{a.tag}.json', 'w'), indent=1)
    m[['ug', 'sid', 'fold', 'regime', 'rr_base', 'rr_new', 'w_temp']].to_parquet(f'{EV}/{a.tag}_rr.parquet', index=False)
    pd.set_option('display.width', 200)
    print(R[R.fold.isin(['np', 'nplib', 'all'])].round(4).to_string(index=False))
    print('provenance (c2fam, share of decoys below truth):', json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in prov.items()}))
    print(f'done {time.time()-t0:.0f}s -> {EV}/{a.tag}.json')


if __name__ == '__main__':
    with ctxlib.FileLock():
        main()
