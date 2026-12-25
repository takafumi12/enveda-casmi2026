"""fragnet precompute + training (see fams/fragnet.py for the model and the decision log).

  --step rec     style-invariant fragmentation records of every pool structure (intrinsic to the SMILES; the same
                 function runs on the fly for generated candidates)   -> res/fragnet/rec_{ok,aoff,atom,boff,bond}.npy
  --step sets    training spectra + candidate sets (train-fold structures only; decoys never holdout structures;
                 same-formula decoys balanced train-derived / COCONUT-only, a few +-10 ppm other-formula decoys);
                 structure split A (stage-A counts) / B (stage-B ranker) / V (validation)   -> res/fragnet/sets.pkl
  --step countA  stage A: fragment match-class counts per key chain, truth vs decoys (decoys weighted so that train-
                 derived and COCONUT-only decoys carry equal total weight)   -> res/fragnet/stageA.npz
  --step featB   stage-B candidate features (B and V sets) with the stage-A model   -> res/fragnet/featB.npz
  --step fitB    LightGBM lambdarank on the stage-B features (early stopping on V)   -> res/fragnet/stageB.txt

Full rebuild (order matters; ~10 min with 4 procs): rec (200 s) -> sets (60 s) -> countA (60 s) -> featB (110 s) ->
fitA (1 s) -> fitB (60 s). Deployed files: res/fragnet/rec_{ok,aoff,atom,boff,bond}.npy (pool records, 150 MB),
stageA.npz (fragment LLR tables, 0.3 MB), stageB.txt (LightGBM, 0.5 MB). Training intermediates: sets.pkl, countsA.npz,
featB.npz (can be deleted; rebuilt by the steps above).

  python work/analysis/fe_v4/res_fragnet.py --step rec --procs 3
"""
import os, sys, time, argparse, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'fams'))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'work', 'analysis', 'engine_v6', 'code'))
import numpy as np, pandas as pd

OUT = os.path.join(HERE, 'res', 'fragnet')
WORK = os.path.join(ROOT, 'work')


def rec_chunk(smis):
    import fragnet as F
    oks, As, Bs = [], [], []
    for s in smis:
        ok, A, B = F.pack_record(F.mol_record(s))
        oks.append(ok); As.append(A); Bs.append(B)
    return (np.array(oks, np.uint8), np.array([len(a) for a in As], np.int64), np.concatenate(As),
            np.array([len(b) for b in Bs], np.int64), np.concatenate(Bs))


def step_rec(a):
    import multiprocessing as mp
    pm = pd.read_parquet(f'{WORK}/pool_meta.parquet', columns=['smiles'])
    smis = list(pm.smiles.values)
    chunks = [smis[i:i + 4000] for i in range(0, len(smis), 4000)]
    t0 = time.time()
    parts = []
    with mp.get_context('spawn').Pool(min(a.procs, 4)) as pool:
        for i, p in enumerate(pool.imap(rec_chunk, chunks, chunksize=1)):
            parts.append(p)
            if i % 20 == 0:
                print(f'  rec: {i+1}/{len(chunks)} chunks {time.time()-t0:.0f}s', flush=True)
    ok = np.concatenate([p[0] for p in parts])
    na = np.concatenate([p[1] for p in parts]); nb = np.concatenate([p[3] for p in parts])
    aoff = np.zeros(len(na) + 1, np.int64); aoff[1:] = np.cumsum(na)
    boff = np.zeros(len(nb) + 1, np.int64); boff[1:] = np.cumsum(nb)
    atom = np.concatenate([p[2] for p in parts]).astype(np.uint8); bond = np.concatenate([p[4] for p in parts]).astype(np.uint8)
    assert len(ok) == len(smis) and aoff[-1] == len(atom) and boff[-1] == len(bond)
    os.makedirs(OUT, exist_ok=True)
    for nm, x in (('ok', ok), ('aoff', aoff), ('atom', atom), ('boff', boff), ('bond', bond)):
        np.save(f'{OUT}/rec_{nm}.npy', x)
    print(f'pool records: {len(ok):,} structures, ok {np.mean(ok == 1):.4f}, on-demand {np.mean(ok == 2):.4f}, '
          f'failed {np.mean(ok == 0):.4f}; atoms {len(atom):,} bonds {len(bond):,}; {time.time()-t0:.0f}s', flush=True)


NP_LIBS = [2, 3, 4, 5, 6, 7, 10]
N_SAME, N_OTHER = 15, 3          # per src side (train-derived / COCONUT-only): same-formula and other-formula decoys


def step_sets(a):
    """Training spectra and candidate sets. Uses pool src ONLY to balance the decoy sampling (training data
    construction); the family never sees it."""
    from casmi.library import Library
    rng = np.random.default_rng(a.seed)
    L = Library(WORK, verbose=False, mmap=True, lean=True)
    rx = np.load(os.environ['P136_ROW_EXCL']) if os.environ.get('P136_ROW_EXCL') else None   # P136: 行の mask
    if rx is not None:
        assert len(rx) == len(L.sid), (len(rx), len(L.sid))
        print(f'[P136] row_excl {int(rx.sum()):,} rows', flush=True)
    pm = pd.read_parquet(f'{WORK}/pool_meta.parquet', columns=['key', 'formula', 'mass', 'src'])
    sp = pd.read_parquet(f'{WORK}/split.parquet')
    hold = set(sp.key[sp.fold != 'train'])
    ok_pool = ~pm.key.isin(hold).values
    key2pid = dict(zip(pm.key.values, range(len(pm))))
    tr = sp[sp.fold == 'train']
    tr_pid = np.array([key2pid.get(k, -1) for k in tr.key.values])
    formula = pm.formula.values; src = pm.src.values; mass = pm.mass.values
    fcodes, finv = np.unique(formula, return_inverse=True)
    order = np.argsort(finv, kind='mergesort'); fstart = np.searchsorted(finv[order], np.arange(len(fcodes) + 1))
    # spectra per sid, weights (NP libraries x2, timsTOF x2)
    lsid = L.sid; w = np.ones(len(lsid)); w[np.isin(L.lib, NP_LIBS)] *= 2; w[L.instr == 0] *= 2
    so = np.argsort(lsid, kind='mergesort'); sst = np.searchsorted(lsid[so], np.arange(lsid.max() + 2))
    cand_sids = tr.sid.values[tr_pid >= 0]; cand_pid = tr_pid[tr_pid >= 0]
    perm = rng.permutation(len(cand_sids))
    sets = []; nskip = 0
    for ix in perm:
        if len(sets) >= a.nspec:
            break
        sid = int(cand_sids[ix]); pid = int(cand_pid[ix])
        g = order[fstart[finv[pid]]:fstart[finv[pid] + 1]]
        g = g[(g != pid) & ok_pool[g]]
        if len(g) < 2:
            nskip += 1; continue
        st = src[g]
        ta = rng.permutation(g[(st == 1) | (st == 3)])[:N_SAME]; co = rng.permutation(g[st == 2])[:N_SAME]
        tol = mass[pid] * 10e-6
        lo, hi = np.searchsorted(mass, mass[pid] - tol), np.searchsorted(mass, mass[pid] + tol, 'right')
        o = np.arange(lo, hi); o = o[(finv[o] != finv[pid]) & ok_pool[o]]
        ot = rng.permutation(o[(src[o] == 1) | (src[o] == 3)])[:N_OTHER]; oc = rng.permutation(o[src[o] == 2])[:N_OTHER]
        specs = so[sst[sid]:sst[sid + 1]]
        if rx is not None:                       # P136: R_m は up1 の外す行を学習の spectrum に使わない
            specs = specs[~rx[specs]]
        if len(specs) == 0:
            nskip += 1; continue
        ww = w[specs]
        spec = int(rng.choice(specs, p=ww / ww.sum()))
        dec = np.sort(np.r_[ta, co, ot, oc]).astype(np.int64)
        sets.append(dict(sid=sid, spec=spec, pid=pid, dec=dec, dsrc=src[dec].astype(np.int8)))
    # structure split: A 50% / B 40% / V 10% (sids are unique per set)
    u = rng.random(len(sets))
    for s, x in zip(sets, u):
        s['part'] = 'A' if x < 0.5 else ('B' if x < 0.9 else 'V')
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(sets, open(f'{OUT}/sets.pkl', 'wb'))
    nd = np.array([len(s['dec']) for s in sets]); ds = np.concatenate([s['dsrc'] for s in sets])
    print(f'sets {len(sets)} (skipped {nskip}); parts', pd.Series([s["part"] for s in sets]).value_counts().to_dict(),
          f'decoys/set mean {nd.mean():.1f}; decoy src train-derived {np.isin(ds, [1, 3]).mean():.3f} COCONUT {np.mean(ds == 2):.3f}',
          'libs', pd.Series(L.lib[[s['spec'] for s in sets]]).value_counts().to_dict(), flush=True)


def load_spec(L, i):
    """Library spectrum i as the engine's prepared query spectrum (pipeline.spectra_from_library + Resources.prepare)."""
    from casmi.pipeline import adduct_str
    from casmi.spectra import clean_peaks
    from casmi import engine as eng
    mz = np.asarray(L.mz[L.off[i]:L.off[i + 1]], np.float64); it = np.asarray(L.it[L.off[i]:L.off[i + 1]], np.float64)
    m, v = clean_peaks(mz, it, float(L.prec[i]), eng.CLEAN_FLOOR, eng.CLEAN_TOPK, eng.CLEAN_OVER)
    return dict(mz=m, it=v, mode=int(L.mode[i]), adduct=adduct_str(int(L.adduct_ix[i])), prec=float(L.prec[i]),
                ce=float(L.meta.ce_mean.values[i]))


_W = {}


def _winit():
    if not _W:
        import fragnet as F
        from casmi.library import Library
        pm = pd.read_parquet(f'{WORK}/pool_meta.parquet', columns=['smiles', 'formula'])
        _W['F'] = F; _W['L'] = Library(WORK, verbose=False, mmap=True, lean=True)
        _W['R'] = F.PoolRecords(pm.smiles.values); _W['formula'] = pm.formula.values
    return _W


def count_chunk(args):
    """Stage-A counts of one chunk of A sets: per chain and level (keys, weighted class counts T, D)."""
    sets, wsrc = args
    W = _winit(); F = W['F']
    acc = {c: [([], [], []) for _ in F.CHAINS[c]] for c in F.CHAINS}      # keys, cls, weight (+ group via sign)
    for st in sets:
        pk = F.peaks_of([load_spec(W['L'], st['spec'])])
        if pk is None:
            continue
        fml = W['formula'][st['pid']]
        cands = [st['pid']] + [int(d) for d, s_ in zip(st['dec'], st['dsrc']) if W['formula'][d] == fml]
        wts = [1.0] + [wsrc[int(s_)] for d, s_ in zip(st['dec'], st['dsrc']) if W['formula'][d] == fml]
        for j, (pid, wt) in enumerate(zip(cands, wts)):
            r = W['R'].get(pid)
            if r is None:
                continue
            fr = F.frags_of(r)
            if len(fr[0]) == 0:
                continue
            cls = F.match_frags(fr[0], pk['pk_mz'], pk['pk_w'], pk['pk_off'], pk['sp_del'], pk['sp_nd'], pk['lo'],
                                   pk['hi'], F.H_MASS, F.TOL_DA, F.TOL_PPM)[0]
            ok = cls[:, 0] >= 0
            if not ok.any():
                continue
            fd = F.frag_fields(fr, r['mass'], pk['mode'][0], pk['ce'][0])
            fd = {k: v[ok] for k, v in fd.items()}
            c = cls[ok, 0].astype(np.int64)
            g = 1.0 if j == 0 else -1.0
            for cn, chain in F.CHAINS.items():
                for li, k in enumerate(F.chain_keys(fd, chain)):
                    acc[cn][li][0].append(k); acc[cn][li][1].append(c); acc[cn][li][2].append(np.full(len(k), g * wt))
    out = {}
    for cn in acc:
        out[cn] = []
        for ks, cs, ws in acc[cn]:
            k = np.concatenate(ks); c = np.concatenate(cs); w = np.concatenate(ws)
            res = []
            for sel in (w > 0, w < 0):
                u, inv = np.unique(k[sel], return_inverse=True)
                C = np.zeros((len(u), F.NC)); np.add.at(C, (inv, c[sel]), np.abs(w[sel]))
                res.append((u, C))
            out[cn].append(res)
    return out


def merge_counts(parts):
    u = np.unique(np.concatenate([p[0] for p in parts]))
    C = np.zeros((len(u), parts[0][1].shape[1]))
    for k, c in parts:
        np.add.at(C, np.searchsorted(u, k), c)
    return u, C


def step_countA(a):
    import multiprocessing as mp
    import fragnet as F
    sets = [s for s in pickle.load(open(f'{OUT}/sets.pkl', 'rb')) if s['part'] == 'A']
    pm = pd.read_parquet(f'{WORK}/pool_meta.parquet', columns=['formula'])
    fml = pm.formula.values
    same = [(s_, fml[d] == fml[st['pid']]) for st in sets for d, s_ in zip(st['dec'], st['dsrc'])]
    ntr = sum(1 for s_, sm in same if sm and s_ in (1, 3)); nco = sum(1 for s_, sm in same if sm and s_ == 2)
    wsrc = {1: 0.5 * (ntr + nco) / ntr, 3: 0.5 * (ntr + nco) / ntr, 2: 0.5 * (ntr + nco) / nco}
    print(f'A sets {len(sets)}; same-formula decoys train-derived {ntr} COCONUT {nco}; weights {wsrc}', flush=True)
    chunks = [(sets[i:i + 150], wsrc) for i in range(0, len(sets), 150)]
    t0 = time.time(); parts = []
    with mp.get_context('spawn').Pool(min(a.procs, 4)) as pool:
        for i, p in enumerate(pool.imap_unordered(count_chunk, chunks, chunksize=1)):
            parts.append(p)
            if i % 10 == 0:
                print(f'  countA {i+1}/{len(chunks)} {time.time()-t0:.0f}s', flush=True)
    z = {}
    for cn, chain in F.CHAINS.items():
        for li in range(len(chain)):
            for gi, g in enumerate('TD'):
                u, C = merge_counts([p[cn][li][gi] for p in parts])
                z[f'{cn}_{li}_{g}_k'] = u; z[f'{cn}_{li}_{g}_c'] = C.astype(np.float64)
    np.savez_compressed(f'{OUT}/countsA.npz', **z)
    tT = z['A_0_T_c'].sum(); tD = z['A_0_D_c'].sum()
    print(f'countsA saved: truth frag rows {tT:,.0f} decoy (weighted) {tD:,.0f}; match-class shares T',
          np.round(z['A_0_T_c'].sum(0) / tT, 4), 'D', np.round(z['A_0_D_c'].sum(0) / tD, 4), f'{time.time()-t0:.0f}s', flush=True)


CONFIGS = {'A80': (['A'], 80.0), 'A300': (['A'], 300.0), 'A1_80': (['A1'], 80.0), 'E80': (['E'], 80.0),
           'AG80': (['A', 'G'], 80.0), 'AH80': (['A', 'H'], 80.0), 'B80': (['B'], 80.0)}


def _binit():
    W = _winit()
    if 'models' not in W:
        F = W['F']
        cnt = dict(np.load(f'{OUT}/countsA.npz'))
        W['models'] = {k: F.model_from_counts(cnt, ch, al) for k, (ch, al) in CONFIGS.items()}
        W['f1_off'] = np.load(os.path.join(HERE, 'res', 'frag2', 'pool_f1_off.npy'), mmap_mode='r')
        W['f1_mass'] = np.load(os.path.join(HERE, 'res', 'frag2', 'pool_f1_mass.npy'), mmap_mode='r')
        W['f2_off'] = np.load(f'{WORK}/pool_frag_off.npy', mmap_mode='r')
        W['f2_mass'] = np.load(f'{WORK}/pool_frag_mass.npy', mmap_mode='r')
    return W


def ref_scores(W, pids, spec, pk):
    """Reference scores within the group: engine fr_int (frag.frag_features[0], depth-2 pool fragments) and frag2's
    mix_disc (depth-1 = 1 / depth-2-only = 0.5 explanation x (1 - df over the group))."""
    from casmi import frag as fragmod
    import frag2
    m = pk['pk_mz']; w = pk['pk_w']
    f2 = [np.asarray(W['f2_mass'][W['f2_off'][p]:W['f2_off'][p + 1]], np.float64) for p in pids]
    f1 = [np.asarray(W['f1_mass'][W['f1_off'][p]:W['f1_off'][p + 1]], np.float64) for p in pids]
    peaks = [(m, w ** 2, spec['adduct'])]
    fr_int = np.array([fragmod.frag_features(f, peaks)[0] for f in f2])
    sp_del = pk['sp_del']; sp_nd = pk['sp_nd']; spec_ix = np.zeros(len(m), np.int64)
    o2, m2 = frag2._flat(f2); o1, m1 = frag2._flat(f1)
    M2 = frag2._explain(o2, m2, m, spec_ix, sp_del, sp_nd, 2, 0.01, 15.0, fragmod.H_MASS)
    M1 = frag2._explain(o1, m1, m, spec_ix, sp_del, sp_nd, 2, 0.01, 15.0, fragmod.H_MASS)
    Em = np.maximum((M1 <= 2).astype(float), 0.5 * (M2 <= 2).astype(float))
    dfm = Em.sum(0) / len(pids)
    mix = (Em * (w * (1 - dfm))[None, :]).sum(1) / w.sum()
    return fr_int, mix


def featB_chunk(sets):
    W = _binit(); F = W['F']
    rows = dict(set=[], part=[], y=[], same=[], dsrc=[], mode=[], lib=[], fr_int=[], mix=[])
    aggs = {k: [] for k in CONFIGS}
    for st in sets:
        spec = load_spec(W['L'], st['spec'])
        pk = F.peaks_of([spec])
        if pk is None:
            continue
        pids = [st['pid']] + [int(d) for d in st['dec']]
        recs = [W['R'].get(p) for p in pids]
        pc = F.prep_cands(recs, pk)
        for k, mdl in W['models'].items():
            aggs[k].append(F.agg_cands(mdl, pc, pk)[:, 0, :].astype(np.float32))
        n = len(pids)
        fml = W['formula']
        rows['set'].append(np.full(n, st['i'])); rows['part'].append(np.full(n, st['part']))
        rows['y'].append(np.r_[1, np.zeros(n - 1)]); rows['same'].append(np.array([fml[p] == fml[st['pid']] for p in pids]))
        rows['dsrc'].append(np.r_[0, st['dsrc']]); rows['mode'].append(np.full(n, spec['mode']))
        rows['lib'].append(np.full(n, int(W['L'].lib[st['spec']])))
        if st['part'] == 'V':
            fi, mx = ref_scores(W, pids, spec, pk)
        else:
            fi = mx = np.zeros(n)
        rows['fr_int'].append(fi); rows['mix'].append(mx)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    for k, v in aggs.items():
        out['agg_' + k] = np.concatenate(v)
    return out


def step_featB(a):
    import multiprocessing as mp
    sets = pickle.load(open(f'{OUT}/sets.pkl', 'rb'))
    for i, s in enumerate(sets):
        s['i'] = i
    sets = [s for s in sets if s['part'] in ('B', 'V')]
    if a.limit:
        sets = sets[:a.limit]
    chunks = [sets[i:i + 100] for i in range(0, len(sets), 100)]
    t0 = time.time(); parts = []
    with mp.get_context('spawn').Pool(min(a.procs, 4)) as pool:
        for i, p in enumerate(pool.imap(featB_chunk, chunks, chunksize=1)):
            parts.append(p)
            if i % 10 == 0:
                print(f'  featB {i+1}/{len(chunks)} {time.time()-t0:.0f}s', flush=True)
    z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(f'{OUT}/featB.npz', **z)
    print(f'featB rows {len(z["y"]):,} sets {len(np.unique(z["set"]))} {time.time()-t0:.0f}s', flush=True)


def step_fitA(a):
    import fragnet as F
    cnt = dict(np.load(f'{OUT}/countsA.npz'))
    F.save_stageA(f'{OUT}/stageA.npz', cnt)
    m = F.StageA(f'{OUT}/stageA.npz'); m2 = F.model_from_counts(cnt, F.STAGEA_CHAINS, F.STAGEA_ALPHA)
    rng = np.random.default_rng(0)
    fd = {k: rng.integers(0, F.CARD[k], 5000) for k in F.CARD}
    fd['c2'][:2500] = 0
    d = np.abs(m.llr(fd) - m2.llr(fd)).max()
    print(f'stageA.npz saved (chains {F.STAGEA_CHAINS}, alpha {F.STAGEA_ALPHA}); reload max |diff| {d:.2e}; sizes',
          {k: len(v) for k, v in np.load(f'{OUT}/stageA.npz', allow_pickle=True).items() if k.startswith('k_')}, flush=True)


STAGEB_PARAMS = {'objective': 'lambdarank', 'metric': 'None', 'learning_rate': 0.03, 'num_leaves': 15,
                 'min_data_in_leaf': 200, 'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1,
                 'lambda_l2': 1.0, 'verbose': -1, 'lambdarank_truncation_level': 30, 'label_gain': [0, 1], 'seed': 0,
                 'deterministic': True, 'force_row_wise': True}
STAGEB_ROUNDS = 300
STAGEB_CFG = 'AH80'


def _groups(sets):
    ch = np.r_[True, sets[1:] != sets[:-1]]
    st = np.flatnonzero(ch); return st, np.r_[st[1:], len(sets)]


def _mrr(score, y, same, st, en, mask):
    r = []
    for a_, b_ in zip(st, en):
        if not mask[a_]:
            continue
        m = same[a_:b_]; sc = score[a_:b_][m]; yy = y[a_:b_][m]
        t = sc[yy > 0][0]; o = sc[yy == 0]
        r.append(1.0 / (1 + (o > t).sum() + 0.5 * (o == t).sum()))
    return float(np.mean(r))


def _prov(score, y, same, dsrc, st, en, mask):
    tr, co = [], []
    for a_, b_ in zip(st, en):
        if not mask[a_]:
            continue
        sc = score[a_:b_]; yy = y[a_:b_]; ds = dsrc[a_:b_]; sm = same[a_:b_]; t = sc[yy > 0][0]
        for lst, sel in ((tr, ((ds == 1) | (ds == 3)) & sm & (yy == 0)), (co, (ds == 2) & sm & (yy == 0))):
            if sel.any():
                lst.append(((sc[sel] < t).sum() + 0.5 * (sc[sel] == t).sum()) / sel.sum())
    return float(np.mean(tr)), float(np.mean(co))


def step_fitB(a):
    import lightgbm as lgb
    import fragnet as F
    z = dict(np.load(f'{OUT}/featB.npz', allow_pickle=True))
    sets = z['set']; y = z['y']; same = z['same'].astype(bool); part = z['part']; dsrc = z['dsrc']
    st, en = _groups(sets)
    agg = z['agg_' + STAGEB_CFG].astype(np.float64)
    X = np.zeros((len(y), len(F.BNAMES)), np.float32)
    for a_, b_ in zip(st, en):
        X[a_:b_] = F.stageB_features(agg[a_:b_])
    B = part == 'B'; V = part == 'V'
    gsz = lambda m: np.array([b_ - a_ for a_, b_ in zip(st, en) if m[a_]])
    bst = lgb.train(dict(STAGEB_PARAMS, num_threads=a.procs), lgb.Dataset(X[B], y[B], group=gsz(B), feature_name=F.BNAMES),
                    STAGEB_ROUNDS)
    bst.save_model(f'{OUT}/stageB.txt')
    p = bst.predict(X, num_threads=a.procs)
    raw = agg[:, F.AGG.index('pk')] + 0.02 * agg[:, F.AGG.index('fc_u')]
    rep = {'fr_int': z['fr_int'], 'frag2_mix': z['mix'], 'stageA_pk_fcu': raw, 'fragnet': p}
    md = z['mode']
    for nm, sc in rep.items():
        tr, co = _prov(sc, y, same, dsrc, st, en, V)
        print(f'  V ({V[st].sum()} sets) within-formula MRR {nm:14s} {_mrr(sc, y, same, st, en, V):.4f}  pos {_mrr(sc, y, same, st, en, V & (md > 0)):.4f}'
              f' neg {_mrr(sc, y, same, st, en, V & (md < 0)):.4f} | win vs train-derived decoys {tr:.4f} vs COCONUT {co:.4f}', flush=True)
    imp = bst.feature_importance('gain'); o = np.argsort(-imp)
    print('  gain:', [(F.BNAMES[i], round(float(imp[i] / imp.sum()), 3)) for i in o[:12]], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=3); ap.add_argument('--step', required=True)
    ap.add_argument('--nspec', type=int, default=30000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'rec': step_rec, 'sets': step_sets, 'countA': step_countA, 'featB': step_featB, 'fitA': step_fitA,
     'fitB': step_fitB}[a.step](a)
