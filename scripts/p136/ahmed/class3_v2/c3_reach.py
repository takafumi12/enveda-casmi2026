"""Lonely-c3 reach of the current generator (track C item 3).

For 300 held-out structures (150 np + 150 nplib; truth removed from the pool; truth spectra AND the spectra of every
structure with 10,226-bit Tanimoto >= 0.85 to the truth hidden from the library / analog channel):
  run src/casmi/engine.py generate (+ generate_from_parents for heavy) under two presets
    moderate: 6 analog parents, sim >= 0.3, 60 / parent, 150 total, no pool parents   (= sim2-era defaults, S1 on Kaggle)
    heavy   : 16, sim >= 0.2, 80 / parent, 500 total, + 10 f.z-guided pool parents (150 max)  (= current src defaults)
  and record every generated product with f.z (A+B), its parent, the transform combo and the class3_v2 prior features.

python work/analysis/class3_v2/c3_reach.py prep                      # queries + A+B logits (1 process, GPU inference)
python work/analysis/class3_v2/c3_reach.py run --shard i --nshard 4  # generation (CPU, mmap'd arrays)
"""
import os, sys, time, argparse, pickle
R = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(R)
sys.path.insert(0, f'{R}/src'); sys.path.insert(0, f'{R}/scripts'); sys.path.insert(0, f'{R}/work/analysis/class3_v2')
import numpy as np, pandas as pd

OUT = 'work/analysis/class3_v2'
T_HIDE = float(os.environ.get('C3_T_HIDE', '0.85'))
SUFFIX = '' if T_HIDE == 0.85 else f'_T{int(round(T_HIDE*100))}'
SEED = 20260923
NQ_DIST = {1: 0.15, 2: 0.22, 3: 0.25, 4: 0.15, 5: 0.08, 6: 0.06, 8: 0.05, 12: 0.03, 16: 0.01}
PRESETS = {
    'moderate': dict(gen_n_analog=6, gen_min_sim=0.3, gen_max_per_parent=60, gen_max_total=150, gen_pool=False),
    'heavy': dict(gen_n_analog=16, gen_min_sim=0.2, gen_max_per_parent=80, gen_max_total=500, gen_pool=True,
                  gen_pool_parents=10, gen_pool_max=150),
}


def _mmap_numpy():
    """Make every np.load of a .npy file memory-mapped (read-only) so worker processes share pages."""
    orig = np.load

    def load(path, *a, **k):
        if isinstance(path, str) and path.endswith('.npy') and 'mmap_mode' not in k and not a:
            k['mmap_mode'] = 'r'
        return orig(path, *a, **k)
    np.load = load


def prep(n_np=150, n_nplib=150):
    import torch, importlib.util
    from casmi.library import Library
    from casmi import fpnet, chem
    spec = importlib.util.spec_from_file_location('sim07', f'{R}/scripts/07_simulate.py')
    # pick_spectra only (07_simulate imports heavy modules at top level but has no side effects)
    sim07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim07)
    sys.path.insert(0, f'{R}/work/analysis/pubchem_probe_nb')
    import probe_core as pcs
    _mmap_numpy()
    L = Library()
    split = pd.read_parquet('work/split.parquet')
    pm = pd.read_parquet('work/pool_meta.parquet', columns=['key'])
    key2pid = dict(zip(pm.key.values, range(len(pm))))
    st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key', 'mass'])
    S = pd.read_parquet(f'{OUT}/lonely_structs.parquet')
    has_spec = set(np.unique(L.sid))
    rng = np.random.default_rng(SEED)
    pick = []
    for fold, n in (('np', n_np), ('nplib', n_nplib)):
        c = S[(S.fold == fold)].sid.values
        c = np.array([s for s in c if s in has_spec and st.key.values[s] in key2pid])
        pick.append(np.sort(rng.choice(c, min(n, len(c)), replace=False)))
    sids = np.concatenate(pick)
    ppm_pool = L.meta.precursor_error_ppm.values[L.lib == 9]; ppm_pool = ppm_pool[np.abs(ppm_pool) < 8]
    nq_vals = np.array(list(NQ_DIST.keys())); nq_p = np.array(list(NQ_DIST.values())); nq_p /= nq_p.sum()
    bank = fpnet.ModelBank(['work/fpnet_a.pt', 'work/fpnet_b.pt'], device='cuda')
    Q = []
    for sid in sids:
        sid = int(sid)
        r = np.random.default_rng(SEED + sid)              # per-structure seed (logged)
        spec_idx = np.where(L.sid == sid)[0]
        libs = np.unique(L.lib[spec_idx])
        pref = sorted(libs, key=lambda l: (0 if l == 9 else 1 if l in (2, 3, 4, 5, 6, 7, 10) else 2, r.random()))
        l = pref[0]
        qidx = spec_idx[L.lib[spec_idx] == l]
        qidx = sim07.pick_spectra(r, qidx, L, int(r.choice(nq_vals, p=nq_p)))
        spectra = [dict(mz=np.array(L.mz[L.off[i]:L.off[i + 1]]), it=np.array(L.it[L.off[i]:L.off[i + 1]]), mode=int(L.mode[i]),
                        adduct=chem.ADDUCT_LIST[L.adduct_ix[i]] if L.adduct_ix[i] < len(chem.ADDUCT_LIST) else '<unk>',
                        prec=float(L.prec[i]), ce=float(L.meta.ce_mean.values[i]), ce_n=int(L.meta.ce_n.values[i])) for i in qidx]
        if any(s['adduct'] == '<unk>' for s in spectra):
            continue
        target = float(st.mass.values[sid]) * (1 + r.choice(ppm_pool) * 1e-6)
        z = pcs.molecule_logits(bank, spectra)
        Q.append(dict(sid=sid, fold=split.fold.values[sid], qlib=int(l), spectra=spectra, target=target, z=z,
                      truth_key=st.key.values[sid], truth_pid=key2pid[st.key.values[sid]], seed=SEED + sid))
    with open(f'{OUT}/c3_queries.pkl', 'wb') as f:
        pickle.dump(Q, f)
    print(f'{len(Q)} queries ({pd.Series([q["fold"] for q in Q]).value_counts().to_dict()})')


# ------------------------------------------------------------------------------------------------------------ run
REC = {}


def _patch_derive():
    """Wrap derive.derive so every returned product records (parent smiles, transform combo) by standardized SMILES."""
    from casmi import derive, chem
    orig = derive.derive

    def rec_derive(smiles, delta, tol=0.003, max_steps=2, max_per_analog=300, allow_isomerisation=True):
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        combos = derive.matching_transforms(delta, tol, max_steps)
        if abs(delta) < tol and not allow_isomerisation:
            combos = []
        out = {}
        budget = 800
        for combo in combos:
            mols = [mol]
            for depth, name in enumerate(combo):
                nxt = []
                for m in mols[:24]:
                    nxt.extend(derive.apply_transform(m, name, max_products=32 if depth == 0 else 16))
                    budget -= 1
                    if budget <= 0:
                        break
                mols = nxt
                if not mols or budget <= 0:
                    break
            for m in mols:
                s = Chem.MolToSmiles(m)
                if s != smiles and s not in out:
                    out[s] = combo
            if len(out) >= max_per_analog or budget <= 0:
                break
        res = list(out.keys())[:max_per_analog]
        for s in res:
            std = chem.standardize_smiles(s)
            if std is not None and std not in REC:
                REC[std] = (smiles, out[s])
        return res
    derive.derive = rec_derive
    derive._orig_derive = orig


def run(shard, nshard, limit=0):
    _mmap_numpy()
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi.engine import Engine, EngineCfg
    from casmi import chem
    import priors as prmod
    _patch_derive()
    pr = prmod.Priors()
    with open(f'{OUT}/c3_queries.pkl', 'rb') as f:
        Q = pickle.load(f)[shard::nshard]
    if limit:
        Q = Q[:limit]
    NB = pd.read_parquet(f'{OUT}/lonely_neighbours.parquet', columns=['sid', 'nb_sid', 'tan'])
    NB = NB[NB.tan >= T_HIDE]
    nbmap = {s: g.nb_sid.values for s, g in NB.groupby('sid')}
    L = Library(verbose=False); P = Pool('work', load_frag=False, verbose=False)
    tfp = np.load('work/train_fp_sel.npy')
    E = Engine(L, P, tfp, EngineCfg(generate=True, gen_keys=True), None, verbose=False)
    nstruct = len(L.struct_mass)
    out = []
    t0 = time.time()
    for qi, q in enumerate(Q):
        sid, target, z = q['sid'], q['target'], q['z']
        bad = np.zeros(nstruct, bool); bad[sid] = True
        hid = nbmap.get(sid, np.zeros(0, np.int64)); bad[hid] = True
        exclude = bad[L.sid]
        tq = time.time()
        analogs = E.analogs(q['spectra'], target, exclude, sid, -1)
        t_an = time.time() - tq
        win = P.window(target, E.cfg.ppm_win); win = win[win != q['truth_pid']]
        fz_win = (P.fps(win).astype(np.float32) @ z) if len(win) else np.zeros(0, np.float32)
        fz_truth = float(P.fps([q['truth_pid']])[0].astype(np.float32) @ z)
        rec = dict(sid=sid, fold=q['fold'], target=target, n_hidden=int(len(hid)), n_analogs=len(analogs),
                   top_sim=float(analogs[0][1]) if analogs else 0.0, fz_win=fz_win.astype(np.float32), fz_truth=fz_truth,
                   t_analogs=t_an)
        for pname, pcfg in PRESETS.items():
            cfg = EngineCfg(generate=True, gen_keys=True, **pcfg); E.cfg = cfg
            REC.clear()
            tg = time.time()
            ex = set(P.smiles[c] for c in win)
            gen = E.generate(analogs, target, ex) if analogs else []
            if cfg.gen_pool:
                ex_keys = ex | set(x['smiles'] for x in gen)
                parents = E.pool_parents(target, z, cfg.gen_pool_parents, q['truth_pid'], sid)
                gen = gen + E.generate_from_parents(parents, target, ex_keys, cfg.gen_pool_max)
            t_gen = time.time() - tg
            tp = time.time()
            rows = []
            for g in gen:
                psmi, combo = REC.get(g['smiles'], (None, None))
                f = pr.group(psmi, combo).get(g['smiles']) if psmi is not None else None
                rows.append((float(g['fp'] @ z), g['key'] == q['truth_key'], g['steps'], g['tan'], g['sim'],
                             '+'.join(combo) if combo else '', len(combo) if combo else 0,
                             f['gen_tf_logfr'] if f else np.nan, f['gen_site_logfr'] if f else np.nan,
                             f['gen_sib_rank'] if f else np.nan, f['gen_n_sib'] if f else np.nan, g['smiles'], psmi or ''))
            G = pd.DataFrame(rows, columns=['fz', 'is_truth', 'src_steps', 'tan', 'psim', 'combo', 'n_tf', 'gen_tf_logfr',
                                            'gen_site_logfr', 'gen_sib_rank', 'gen_n_sib', 'smiles', 'parent'])
            rec[pname] = dict(gen=G, t_gen=t_gen, t_prior=time.time() - tp, n_gen=len(G), truth_gen=bool(G.is_truth.any()))
        out.append(rec)
        if (qi + 1) % 5 == 0 or qi + 1 == len(Q):
            el = time.time() - t0
            print(f'  shard {shard}: {qi+1}/{len(Q)} {el:.0f}s ({el/(qi+1):.1f}s/q)  truth_gen mod {sum(r["moderate"]["truth_gen"] for r in out)}'
                  f' heavy {sum(r["heavy"]["truth_gen"] for r in out)}', flush=True)
    with open(f'{OUT}/c3_gen{SUFFIX}_{shard}.pkl', 'wb') as f:
        pickle.dump(out, f)
    print(f'done shard {shard}: {len(out)} queries {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep()
    else:
        run(a.shard, a.nshard, a.limit)
