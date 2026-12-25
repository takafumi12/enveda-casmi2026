"""Engine hooks shared by the offline replay (replay_ctx.py) and the v4 inference path (v4engine.py): verbatim copies of
Engine.generate / Engine._accept / derive.derive (engine v6.3) that additionally record
  E._last_an   the analog list of the last run          E._last_gen  accepted generated products (with raw smiles, combo)
  E._derlog    derived products that were NOT accepted: (parent_sid, parent_sim, combo, 'pool'|'gen', 'smi'|'key', ident)
The candidate list / features of Engine.run are unchanged (verified bit-exact on replayed simulation queries)."""
import numpy as np
from casmi import chem, derive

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




def reset(E):
    """Per-query state (call before Engine.run)."""
    _COMBO.clear()
    E._last_an = None; E._last_gen = []; E._derlog = []
