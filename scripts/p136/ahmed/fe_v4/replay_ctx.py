"""fe_v4 step 1: replay every sim10_s2 query through engine v6.3 (exact, fp16 autocast = Kaggle precision) and dump the
per-query CONTEXT that offline feature engineering needs and the stored rows lack:

  candidate identities   pid (pool id, -1 = generated), chan; generated: smiles, key, formula, mass, n_heavy, packed fp,
                         parent sid, gen_sim/steps/tan, transform combo (derive.derive's first matching combo)
  analogs                (sid, sim, shift, is_np) exactly as Engine.analogs returned them inside run()
  model outputs          per-model, per-item logits and element heads (float32) for FPNet A, FPNet B (the engine bank)
                         and DreamsFP D (pilot_d1_step20k_ema, holdout-clean; NOT used by the engine): single-spectrum
                         items (n_s) and merged per-polarity items (n_m, modes)
  verification           replayed X / y against the stored rows (label equality, max relative diff model / non-model)

Every new feature is later computed by fe_v4 feature code from exactly these inputs, which are all available at
inference time, so the same function runs inside the v4 engine (parity test) -> train/deploy match by construction.

  python work/analysis/fe_v4/replay_ctx.py --worker 0 --nworker 6
Resumable: chunks ctx_w{w}_c{NNN}.pkl; queries already dumped are skipped.
"""
import os, sys, time, glob, pickle, argparse, re
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.abspath(os.path.join(HERE, '..', 'engine_v6'))
sys.path.insert(0, V6)
import simulate as S                         # chdir(repo root); engine_v6/code on sys.path
import numpy as np, pandas as pd, torch
from casmi import fpnet, pipeline, chem, derive
from casmi import engine as eng

ROWS = f'{V6}/sim10_s2/rows'
DREAMS = 'work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt'
MODEL_COLS = None

# ---- fp16 autocast forced on CUDA exactly like sim10_s2/simulate_s2.py
_orig_autocast_dtype = fpnet.autocast_dtype
def _forced(device='cuda'):
    d = _orig_autocast_dtype(device)
    return d if d == torch.float32 else torch.float16
fpnet.autocast_dtype = _forced

# ---- capture the transform combo of each derived product (verbatim copy of derive.derive + record)
_COMBO = {}
def derive_rec(smiles, delta, tol=0.003, max_steps=2, max_per_analog=300, allow_isomerisation=True):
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
        _COMBO[(smiles, s)] = out[s]
    return res


def install_hooks(E):
    derive.derive = derive_rec
    orig_analogs = E.analogs
    def analogs_cap(*a, **k):
        r = orig_analogs(*a, **k); E._last_an = r; return r
    E.analogs = analogs_cap
    # _accept: verbatim copy + raw product smiles and combo in the record
    def accept_rec(prods, target, tol, pfp, bits, seen_smi, seen_key, meta, out, max_total):
        psmi = E._cur_parent_smiles
        psid, psim = meta['parent_sid'], meta['sim']
        for s in prods:
            std = chem.standardize_smiles(s)
            if std is None:
                continue
            if std in seen_smi:          # derivation log: pool candidate (window smiles) or an earlier product
                E._derlog.append((psid, psim, _COMBO.get((psmi, s)), 'pool' if std in E._win_smi else 'gen', 'smi', std))
                continue
            seen_smi.add(std)
            p = chem.mol_props(std)
            if p is None or abs(p[1] - target) > tol:
                continue
            k = chem.score_key(std)
            if k is None:
                continue
            if k in seen_key:
                E._derlog.append((psid, psim, _COMBO.get((psmi, s)), 'pool' if k in E._win_key else 'gen', 'key', k))
                continue
            fp = chem.raw_fingerprint(std)
            if fp is None:
                continue
            fp = fp[bits].astype(np.float32)
            inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
            seen_key.add(k)
            out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp, frags=None, tan=tan,
                            raw=s, combo=_COMBO.get((psmi, s)), **meta))
            if len(out) >= max_total:
                return True
        return False
    E._accept = accept_rec
    # generate(): set the current parent smiles before each derive call (verbatim copy otherwise)
    def generate_rec(analogs, target, seen_smi, seen_key):
        cfg = E.cfg; L = E.L
        out = []
        E._win_smi = set(seen_smi); E._win_key = set(seen_key)        # == the pool window at entry (Engine.run)
        parents = [a for a in analogs if a[1] >= cfg.gen_min_sim][:cfg.gen_n_analog]
        tol = max(cfg.gen_tol_da, target * cfg.ppm_win * 1e-6)
        for sid, sim, shift, _ in parents:
            pfp = np.unpackbits(np.asarray(E.train_fp[sid]))[:E.pool.nbits].astype(np.float32)
            delta = target - float(L.struct_mass[sid])
            E._cur_parent_smiles = L.struct_smiles[sid]
            try:
                prods = derive.derive(L.struct_smiles[sid], delta, tol=tol, max_steps=2, max_per_analog=cfg.gen_max_per_parent)
            except Exception:
                prods = []
            if E._accept(prods, target, tol, pfp, E.pool.bits, seen_smi, seen_key,
                         dict(sim=sim, steps=1, parent_sid=int(sid)), out, cfg.gen_max_total):
                break
        E._last_gen = out
        return out
    E.generate = generate_rec
    assert not E.cfg.gen_pool, 'moderate preset expected (no pool parents)'


def load_meta(allow_parts=False, ROWS=ROWS):
    ms = []
    for s in range(4):
        f = f'{ROWS}_{s}_meta.parquet'
        if os.path.exists(f):
            m = pd.read_parquet(f); m['part'] = -1
        elif allow_parts:
            ps = sorted(glob.glob(f'{ROWS}_{s}_p[0-9][0-9][0-9]_meta.parquet'))
            m = pd.concat([pd.read_parquet(p).assign(part=int(p[-16:-13])) for p in ps], ignore_index=True)
        else:
            raise SystemExit(f'shard {s} not merged yet ({f})')
        m['shard'] = s; ms.append(m)
    return pd.concat(ms, ignore_index=True).sort_values(['shard', 'gid']).reset_index(drop=True)


class RowStore:
    """Stored X/y of one shard, sliced by gid (loaded lazily, one shard at a time)."""
    def __init__(self, rows):
        self.sh = None; self.rows = rows
    def get(self, shard, gid, part=-1):
        if self.sh != (shard, part):
            R = self.rows
            with np.load(f'{R}_{shard}.npz' if part < 0 else f'{R}_{shard}_p{part:03d}.npz', allow_pickle=True) as z:
                self.X = z['X']; self.y = z['y']; g = z['g']; feats = z['features']
            u, st, cnt = np.unique(g, return_index=True, return_counts=True)
            self.span = {int(a): (int(b), int(c)) for a, b, c in zip(u, st, cnt)}
            self.sh = (shard, part); self.feats = [str(x) for x in feats]
        s0, n = self.span[int(gid)]
        return self.X[s0:s0 + n], self.y[s0:s0 + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworker', type=int, default=1)
    ap.add_argument('--out', default=f'{HERE}/ctx'); ap.add_argument('--chunk', type=int, default=150)
    ap.add_argument('--max_q', type=int, default=0); ap.add_argument('--allow_parts', action='store_true'); ap.add_argument('--dreams', default=DREAMS); ap.add_argument('--rows', default=ROWS); ap.add_argument('--split_todo', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '2'))))
    meta = load_meta(a.allow_parts, a.rows)
    n = len(meta); lo, hi = a.worker * n // a.nworker, (a.worker + 1) * n // a.nworker
    todo = meta.iloc[lo:hi]
    if a.split_todo:                      # partition only the not-yet-dumped queries (rebalancing a slow tail)
        todo = meta
    done = set()
    for f in sorted(glob.glob(f'{a.out}/ctx_*.pkl')):          # every worker's chunks (re-partitioning is safe)
        with open(f, 'rb') as fh:
            for r in pickle.load(fh):
                done.add((r['shard'], r['gid']))
    part = 0; tag = time.strftime('%d%H%M%S')
    todo = todo[[(s, g) not in done for s, g in zip(todo['shard'], todo.gid)]]
    if a.split_todo:
        todo = todo.iloc[a.worker::a.nworker]
    if a.max_q:
        todo = todo.iloc[:a.max_q]
    E = pipeline.build_engine('work', S.MODELS_AB, 'moderate', 'cuda', mmap=True)
    assert E.bank.autocast and E.bank.dtype == torch.float16
    install_hooks(E)
    Dbank = fpnet.ModelBank([a.dreams], device='cuda') if a.dreams else None
    ctx = S.Ctx(E)
    from casmi.pipeline import spectra_from_library
    col_model = np.array([f in MODEL_FEATS for f in eng.FEATURES])
    rs = RowStore(a.rows)
    print(f'[w{a.worker}] queries {lo}..{hi} of {n}; done {len(done)}; todo {len(todo)}', flush=True)
    buf = []; t0 = time.time(); k = 0
    for row in todo.itertuples():
        tq = time.time()
        q = dict(sid=int(row.sid), regime=row.regime, T=float(row.T), qlib=int(row.qlib),
                 qidx=np.asarray(list(row.qidx), np.int64), ppm=float(row.ppm), target=float(row.target),
                 truth_pid=int(ctx.P.key2pid[ctx.skey[int(row.sid)]]), seed=int(row.seed))
        spectra = spectra_from_library(ctx.L, q['qidx'])
        prep = E.prepare(spectra)
        ml = E.model_logits(prep)
        E._last_an = None; E._last_gen = []; E._derlog = []
        C, Xr, info, yr, aux = S.run_query(ctx, q, spectra=spectra, logits=ml)
        X0, y0 = rs.get(int(row.shard), int(row.gid), int(row.part))
        same_n = len(yr) == len(y0)
        if same_n:
            rel = (np.abs(Xr.astype(np.float64) - X0) / np.maximum(np.abs(X0.astype(np.float64)), 1.0)).max(0)
            nm = float(rel[~col_model].max()); mm = float(rel[col_model].max())
        else:
            nm = mm = float('inf')
        items_s, items_m = ml[3], ml[4]
        zs, es = E.bank.logits_el_each(items_s); zm, em = E.bank.logits_el_each(items_m)
        if Dbank is not None:
            zsd, esd = Dbank.logits_el_each(items_s); zmd, emd = Dbank.logits_el_each(items_m)
            zs = np.concatenate([zs, zsd]); es = np.concatenate([es, esd]); zm = np.concatenate([zm, zmd]); em = np.concatenate([em, emd])
        gi = np.flatnonzero(C.pid < 0)
        gen = {g['key']: g for g in (E._last_gen or [])}
        an = E._last_an or []
        rec = dict(shard=int(row.shard), gid=int(row.gid), n_cand=len(C.pid), pid=C.pid.astype(np.int32), chan=C.chan.astype(np.int8),
                   key_gen=[C.key[i] for i in gi], smiles_gen=[C.smiles[i] for i in gi], formula_gen=[C.formula[i] for i in gi],
                   mass_gen=C.mass[gi], n_heavy_gen=C.n_heavy[gi], fp_gen=np.packbits(C.fp[gi].astype(np.uint8), axis=1),
                   parent_gen=C.parent_sid[gi], gen_sim=C.gen_sim[gi], gen_steps=C.gen_steps[gi], gen_tan=C.gen_tan[gi],
                   combo_gen=[gen[C.key[i]].get('combo') if C.key[i] in gen else None for i in gi],
                   raw_gen=[gen[C.key[i]].get('raw') if C.key[i] in gen else None for i in gi],
                   an_sid=np.array([x[0] for x in an], np.int64), an_sim=np.array([x[1] for x in an], np.float32),
                   an_shift=np.array([x[2] for x in an], np.float64), an_np=np.array([x[3] for x in an], bool),
                   z_s=zs.astype(np.float32), el_s=es.astype(np.float32), z_m=zm.astype(np.float32), el_m=em.astype(np.float32),
                   m_modes=np.array([it['mode'] for it in items_m], np.float32), derlog=list(E._derlog),
                   gen_order=[g['key'] for g in (E._last_gen or [])],
                   models=list(S.MODELS_AB) + ([a.dreams] if Dbank is not None else []),
                   n_gen=int(info['n_gen']), labels_equal=bool(same_n and (yr == y0).all()), max_rel_nonmodel=nm,
                   max_rel_model=mm, t=time.time() - tq)
        buf.append(rec); k += 1
        if len(buf) >= a.chunk:
            with open(f'{a.out}/ctx_w{a.worker}_{tag}_c{part:03d}.pkl', 'wb') as fh:
                pickle.dump(buf, fh, protocol=5)
            part += 1; buf = []
        if k % 50 == 0:
            el = time.time() - t0; ok = sum(1 for r in buf if r['labels_equal'] and r['max_rel_nonmodel'] <= 1e-3)
            print(f'  [w{a.worker}] {k}/{len(todo)} {el:.0f}s ({el/k:.2f}s/q, ETA {(len(todo)-k)*el/k/3600:.2f}h) '
                  f'last-chunk exact {ok}/{len(buf)} mem {S.mem_gb()[1]:.2f} GB', flush=True)
    if buf:
        with open(f'{a.out}/ctx_w{a.worker}_{tag}_c{part:03d}.pkl', 'wb') as fh:
            pickle.dump(buf, fh, protocol=5)
    print(f'[w{a.worker}] done {k} queries {time.time()-t0:.0f}s', flush=True)


MODEL_FEATS = set(['fz', 'fz_z', 'fz_rank', 'fz_gap', 'fz_norm', 'fz_top', 'fz_softmax', 'fz_grp_ent', 'fz_grp_gap',
                   'fz_single', 'fz_single_gap', 'fz_merged', 'fz_merged_gap', 'fp_cos', 'fp_tan', 'fp_ll', 'fp_ll_gap',
                   'el_c', 'el_n', 'el_o', 'el_sum', 'el_rank', 'lib_x_fz', 'ap_x_fz', 'agree_lib', 'agree_ap', 'fr_x_fz',
                   'gen_rank_fz', 'fr_int', 'fr_int_mean', 'fr_cnt', 'fr_top10', 'fr_strict', 'fr_rank', 'fr_gap', 'fr_z', 'fr_n'])

if __name__ == '__main__':
    main()
