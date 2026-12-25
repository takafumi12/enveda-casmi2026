"""Simulate test-like queries from held-out structures and write ranker rows.

Regimes: c1 (query library hidden, other libraries visible), c2 (all spectra of the structure
hidden; structure stays in the pool), c3 (also removed from the pool; needs generated candidates).

python scripts/07_simulate.py --models work/fpnet_a.pt --out work/sim/rows --shard 0 --nshard 4
"""
import os, sys, time, argparse, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.library import Library, SearchCfg
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES, N_FEAT
from casmi import fpnet, chem

NQ_DIST = {1: 0.15, 2: 0.22, 3: 0.25, 4: 0.15, 5: 0.08, 6: 0.06, 8: 0.05, 12: 0.03, 16: 0.01}


def pick_spectra(rng, idx, L, n):
    """Choose n spectra of one (structure, library) preferring distinct (adduct, ce) combos."""
    if len(idx) <= n:
        return idx
    keys = [(int(L.adduct_ix[i]), round(float(L.meta.ce_mean.values[i]) if not np.isnan(L.meta.ce_mean.values[i]) else -1, 0)) for i in idx]
    order = rng.permutation(len(idx))
    seen = set(); chosen = []
    for o in order:
        if keys[o] not in seen:
            seen.add(keys[o]); chosen.append(idx[o])
        if len(chosen) == n:
            break
    if len(chosen) < n:
        rest = [idx[o] for o in order if idx[o] not in set(chosen)]
        chosen += rest[:n - len(chosen)]
    return np.array(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=[])
    ap.add_argument('--out', default='work/sim/rows')
    ap.add_argument('--folds', default='np,nplib,syn,plusk')
    ap.add_argument('--regimes', default='c1,c2')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--max_structs', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_frag', action='store_true'); ap.add_argument('--no_sf', action='store_true')
    ap.add_argument('--generate', action='store_true')
    ap.add_argument('--xenc', default='')
    ap.add_argument('--pooldir', default='work')
    ap.add_argument('--pubchem', default='')   # path to work/pubchem to enable the PubChem tier
    ap.add_argument('--qlibs', type=int, default=2); ap.add_argument('--pc_max_window', type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rng = np.random.default_rng(a.seed + 1000 * a.shard)
    L = Library()
    P = Pool(a.pooldir)
    tfp = np.load('work/train_fp_sel.npy')
    bank = fpnet.ModelBank(a.models) if a.models else None
    cfg = EngineCfg(use_frag=not a.no_frag, use_subformula=not a.no_sf, generate=a.generate, pubchem=bool(a.pubchem), pc_keys=True, gen_keys=True, pc_max_window=a.pc_max_window)
    xs = gs = None
    if a.xenc:
        from casmi import xenc, graphs
        xs = xenc.XScorer(a.models[0], a.xenc); gs = graphs.GraphStore('work/pool_graph')
    E = Engine(L, P, tfp, cfg, bank, xscorer=xs, gstore=gs)
    if a.pubchem:
        from casmi.pubchem import PubChemStore
        E.pc = PubChemStore(a.pubchem)
    split = pd.read_parquet('work/split.parquet')
    st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key', 'mass'])
    skey = st.key.values; smass = st.mass.values
    hold = split[split.fold.isin(a.folds.split(','))]
    sids = hold.sid.values
    sids = sids[a.shard::a.nshard]
    if a.max_structs:
        sids = sids[:a.max_structs]
    fold_of = dict(zip(split.sid.values, split.fold.values))
    # empirical timsTOF precursor error (np-examples), clipped
    ppm_pool = L.meta.precursor_error_ppm.values[L.lib == 9]
    ppm_pool = ppm_pool[np.abs(ppm_pool) < 8]
    nq_vals = np.array(list(NQ_DIST.keys())); nq_p = np.array(list(NQ_DIST.values())); nq_p /= nq_p.sum()
    regimes = a.regimes.split(',')
    rows_X, rows_y, rows_g, meta = [], [], [], []
    gid = 0; t0 = time.time(); n_done = 0
    for si, sid in enumerate(sids):
        spec_idx = np.where(L.sid == sid)[0]
        libs = np.unique(L.lib[spec_idx])
        truth_key = skey[sid]
        truth_pid = P.key2pid.get(truth_key, -1)
        if truth_pid < 0:
            continue
        # query libraries: prefer np-examples, then NP libs, then others (cap 3)
        pref = sorted(libs, key=lambda l: (0 if l == 9 else 1 if l in (2, 3, 4, 5, 6, 7, 10) else 2, rng.random()))
        for regime in regimes:
            qlibs = pref[:a.qlibs] if regime in ('c1', 'c2') else pref[:1]
            for l in qlibs:
                if regime == 'c1' and len(libs) < 2:
                    continue
                if regime == 'c2x' and not P.in_pcl[truth_pid]:
                    continue
                qidx = spec_idx[L.lib[spec_idx] == l]
                n = int(rng.choice(nq_vals, p=nq_p))
                qidx = pick_spectra(rng, qidx, L, n)
                spectra = []
                for i in qidx:
                    spectra.append(dict(mz=L.mz[L.off[i]:L.off[i + 1]], it=L.it[L.off[i]:L.off[i + 1]], mode=int(L.mode[i]),
                                        adduct=chem.ADDUCT_LIST[L.adduct_ix[i]] if L.adduct_ix[i] < len(chem.ADDUCT_LIST) else '<unk>',
                                        prec=float(L.prec[i]), ce=float(L.meta.ce_mean.values[i]), ce_n=int(L.meta.ce_n.values[i])))
                if any(s['adduct'] == '<unk>' for s in spectra):
                    continue
                target = float(smass[sid]) * (1 + rng.choice(ppm_pool) * 1e-6)
                if regime == 'c1':
                    exclude = (L.sid == sid) & (L.lib == l); ex_sid, ex_lib = sid, int(l)
                else:
                    exclude = (L.sid == sid); ex_sid, ex_lib = sid, -1
                drop = truth_pid if regime in ('c3', 'c2p') else -1
                retier = truth_pid if regime == 'c2x' else -1
                C, X, info = E.run(spectra, target, exclude=exclude, exclude_sid=ex_sid, exclude_lib=ex_lib, drop_pid=drop,
                                   retier_pid=retier)
                nc = len(C.pid)
                if nc == 0:
                    continue
                y = np.array([k == truth_key for k in C.key], np.int8)
                rows_X.append(X); rows_y.append(y); rows_g.append(np.full(nc, gid, np.int32))
                meta.append(dict(gid=gid, sid=int(sid), fold=fold_of[sid], qlib=int(l), regime=regime, n_query=len(spectra),
                                 n_cand=nc, has_truth=int(y.sum() > 0), lib_max=info.get('lib_max', 0.0),
                                 top_sim=info.get('top_sim', 0.0), fzmax=info.get('fzmax', 0.0), target=target,
                                 n_gen=info.get('n_gen', 0), truth_gen=int(bool((y * C.is_gen).sum() > 0))))
                gid += 1
        n_done += 1
        if n_done % 25 == 0:
            el = time.time() - t0
            print(f'  shard {a.shard}: {n_done}/{len(sids)} structs, {gid} queries, {el:.0f}s ({el/max(gid,1):.2f}s/query)', flush=True)
    X = np.concatenate(rows_X) if rows_X else np.zeros((0, N_FEAT), np.float32)
    y = np.concatenate(rows_y) if rows_y else np.zeros(0, np.int8)
    g = np.concatenate(rows_g) if rows_g else np.zeros(0, np.int32)
    np.savez_compressed(f'{a.out}_{a.shard}.npz', X=X, y=y, g=g, features=np.array(FEATURES))
    pd.DataFrame(meta).to_parquet(f'{a.out}_{a.shard}_meta.parquet', index=False)
    print(f'done shard {a.shard}: {gid} queries, {len(y)} rows, {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
