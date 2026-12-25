"""v4k = v4i (v4h + PubChem pass-1 N1 5000) with the ICE+GLACIER evidence gate E2 for the PubChem-only channel
(pre-registered in work/analysis/fwd/pcgate/evgate/PREREG_EVGATE.txt, selected by evgate_sim.py; deploy-fidelity check
work/analysis/fwd/pcgate/evgate/deploy/sim_deploy_u.py; tests in the same deploy/ folder).

  cell 0 : E2 constants.
  cell 1 : RUNNER also writes pool_fz = {pool key: f.z} for the pool-window candidates it already scores (F @ z, the
           same z and the same float64 product whose max is best_pool_fz). Everything else in cell 1 is byte-identical.
  cell 5 : (a) PC_FZ0 = original PubChem f.z / f.z rank by key (the v4h re-ordering rewrites pc_fz positions);
           (b) BASE60 = ranked base top-60 (after the ICE/GL re-rank, before the truncation to 25) with formulas;
           (c) E2_SINGLETONS: the formula-F singletons of the base top 60 and of the PubChem list are added to the
               ICE/GL input (rerank never reads singletons, so every v4i re-ordering is unchanged; E2 needs their scores).
  cell 6 : E2 gate (see the cell's header); every molecule without the inputs, or on any exception -> the v4i gate.

  python work/analysis/fe_v4/build_v4k.py [--kernel casmi26-v4k-inference] [--pool window|base60]
"""
import os, json, argparse, difflib, ast
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))


def put(nb, i, src):
    lines = src.split('\n'); nb['cells'][i]['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def rep1(s, old, new, what):
    assert s.count(old) == 1, f'{what}: expected exactly one match, found {s.count(old)}'
    return s.replace(old, new)


# ------------------------------------------------------------------------------------------------ cell 1 RUNNER -----
RUN_OLD1 = ("    pmass = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['mass']).mass.values.astype(np.float64)\n")
RUN_NEW1 = RUN_OLD1 + ("    pkeys = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key']).key.values.tolist()"
                       "   # v4k: pool_fz keys\n")
RUN_OLD2 = """        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
            best = float((F @ z.astype(np.float64)).max())
        else:
            best = float('nan')
        extra[mid] = dict(best_pool_fz=best, target=target)
"""
RUN_NEW2 = """        pool_fz = {}
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
            fzw = F @ z.astype(np.float64)
            best = float(fzw.max())
            pool_fz = dict(zip(pkeys[a:b], fzw.tolist()))     # v4k: f.z of every pool-window candidate (same z, same product)
        else:
            best = float('nan')
        extra[mid] = dict(best_pool_fz=best, target=target, pool_fz=pool_fz)
"""
RUN_OLD3 = "Writes a json {molecule_id: {pc, pc_fz, pc_keys, best_pool_fz, target}}.\n"
RUN_NEW3 = ("Writes a json {molecule_id: {pc, pc_fz, pc_keys, best_pool_fz, target, pool_fz}}  (v4k: pool_fz = {pool key: f.z}\n"
            "over the same pool window, for the E2 evidence gate).\n")


def patch_runner(runner):
    r = rep1(runner, RUN_OLD1, RUN_NEW1, 'runner pmass')
    r = rep1(r, RUN_OLD2, RUN_NEW2, 'runner best_pool_fz')
    return rep1(r, RUN_OLD3, RUN_NEW3, 'runner docstring')


def string_assign(src, name):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == name:
            return node.value.value
    raise KeyError(name)


def patch_cell1(c1):
    old = string_assign(c1, 'RUNNER')
    new = patch_runner(old)
    c1 = rep1(c1, 'RUNNER = ' + repr(old), 'RUNNER = ' + repr(new), 'cell 1 RUNNER literal')
    assert string_assign(c1, 'RUNNER') == new
    return c1


# ------------------------------------------------------------------------------------------------ cell 0 -----------
C0_OLD = 'SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]'


def patch_cell0(c0, pool_mode):
    c0 = rep1(c0, C0_OLD, C0_OLD + f"""
# v4k: ICE+GLACIER evidence gate E2 (work/analysis/fwd/pcgate/evgate/PREREG_EVGATE.txt) for lib_max < LIB_TAU molecules
E2_T1, E2_T2, E2_K, SLOTS_TOP = 0.5, -0.5, 25, [1, 3, 5, 7, 9]
REL_TOP, REL_AGG = 300.0, 0.0        # fallback gate = G2b (v4j) tiers (PREREG_V4K.txt)
E2_POOL = {pool_mode!r}          # pool members of U: 'window' = every pool structure of formula F in the runner's window (+ base top-60 members of F); 'base60' = base top-60 members of F only
E2_UNCOVERED = 'e2'          # molecule with no ICE/GLACIER-scorable spectrum: 'e2' = E2 on f.z alone (as the simulation) | 'v4i'
E2_SINGLETONS = True         # also ICE/GL-score the formula-F singletons of the base top 60 and of the PubChem list""", 'cell 0 slots')
    return ('# CASMI26 v4k = v4i + ICE+GLACIER evidence gate E2 for the PubChem-only channel (g = max_PC s - max_pool s in '
            'U: g > 0.5 -> slots 1,3,5,7,9; g > -0.5 -> 2,4,6,8,10; else 4,8,12,16,20; PubChem formula-F members re-sorted by s)\n') + c0


# ------------------------------------------------------------------------------------------------ cell 5 -----------
C5_OLD1 = "ICE_SCORES, ice_stats = {}, dict(molecules=0, changed_top25=0, changed_top1=0)\n"
C5_NEW1 = C5_OLD1 + """PC_FZ0, BASE60 = {}, {}     # v4k (E2): original PubChem f.z / f.z rank by key (the re-ordering below rewrites pc_fz) and
for _m, _p in (PC.items() if isinstance(PC, dict) else []):   # the ranked base top 60 + formulas before the truncation to 25
    try:
        if isinstance(_p, dict) and _p.get('pc'):
            PC_FZ0[_m] = (dict(zip(_p['pc_keys'], _p['pc_fz'])), {k: i for i, k in enumerate(_p['pc_keys'])})
    except Exception as e:                            # -> that molecule falls back to the v4i gate in cell 6
        print('PC_FZ0 failed', _m, repr(e))
"""
C5_OLD2 = """                extra = ice_fuse.ice_candidates(p['pc'], p['pc_form'], 25)
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
"""
C5_NEW2 = C5_OLD2 + """                if E2_SINGLETONS:       # v4k: every formula-F member of U gets ICE/GL (F = formula of the PubChem top 1)
                    try:
                        _F = p['pc_form'][0]
                        cands[m] = list(dict.fromkeys(cands[m] + [s for s, f in zip(BASE[m][0][:TOPN], BASE[m][4][:TOPN]) if f == _F]
                                                      + [s for s, f in zip(p['pc'], p['pc_form']) if f == _F]))
                    except Exception as e:
                        print('E2 singletons failed', m, repr(e))
"""
C5_OLD3 = """    smis, keys, lib_max, scs, forms = BASE[m]
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
"""
C5_NEW3 = """    smis, keys, lib_max, scs, forms = BASE[m]
    _f0 = dict(zip(keys, forms))                      # v4k: formula by key (keys are unique in a base list)
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
"""
C5_OLD4 = "    BASE[m] = (smis[:25], keys[:25], lib_max)\n"
C5_NEW4 = "    BASE60[m] = (list(smis), list(keys), [_f0.get(k) for k in keys])   # v4k (E2)\n" + C5_OLD4


def patch_cell5(c5):
    for o, n, w in ((C5_OLD1, C5_NEW1, 'ICE_SCORES init'), (C5_OLD2, C5_NEW2, 'ICE_PC extra'), (C5_OLD3, C5_NEW3, 'loop head'),
                    (C5_OLD4, C5_NEW4, 'BASE truncation')):
        c5 = rep1(c5, o, n, 'cell 5 ' + w)
    return c5


# ------------------------------------------------------------------------------------------------ cell 6 -----------
C6_HEAD_OLD = '# gated PubChem merge (v3.6, unchanged) -> submission.csv\n'
C6_LOOP_OLD = """rows, stats = [], dict(untouched=0, gentle=0, aggressive=0, no_pc=0)
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    if p is None or not p['pc']:
        stats['no_pc'] += 1; final = smis
    elif lib_max >= LIB_TAU:
        stats['untouched'] += 1; final = smis
    else:
        rel = p['pc_fz'][0] - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
        stats['aggressive' if rel > REL_TH else 'gentle'] += 1
        final = merge(smis, keys, p['pc'], p['pc_keys'], slots)
"""
C6_HEAD_NEW = """# v4k: PubChem merge with the ICE+GLACIER evidence gate E2 (work/analysis/fwd/pcgate/evgate/PREREG_EVGATE.txt) -> submission.csv
# lib_max < LIB_TAU molecules with a PubChem list: F = formula of the PubChem top 1; U = pool members of formula F (E2_POOL)
# U the PubChem top-E2_K members of formula F (a PubChem structure already in the base top 60 counts as a pool member);
# s = z_U(f.z) + 0.5 z_U(ice) + 0.5 z_U(gl) (z over the finite members, ddof 1; missing / std 0 / < 2 values -> 0);
# g = max_PC s - max_pool s (no pool member of F -> E2 undefined -> fallback; no PubChem member -> -inf); g > E2_T1 -> SLOTS_TOP,
# E2_T2 < g <= E2_T1 -> SLOTS_AGG, else SLOTS_GENTLE; the PubChem formula-F members are re-sorted by s inside their own
# positions (ties -> original f.z order). f.z: pool = runner pool_fz, PubChem = runner pc_fz (same z); ice / gl =
# ICE_SCORES / GL_SCORES. Fallback = the G2b gate of v4j (rel = pc_fz[0] - best_pool_fz > REL_TOP -> SLOTS_TOP, > REL_AGG ->
# SLOTS_AGG, else SLOTS_GENTLE; cell-5 list order) when: F has no pool member, no pool_fz, no base list, the PubChem top 1 has
# no formula, no finite ice / gl in U although the molecule has an ICE/GL-scorable spectrum (runner failure / budget),
# E2_UNCOVERED == 'v4i' for unscorable molecules, the E2 setup failed, or any exception.
"""
C6_FUNCS = """class E2Fallback(Exception):
    pass


def e2_z(x):
    # = evgate_sim.zf = fuse._z: (x - mean) / std(ddof 1) over the finite values; < 2 values / std 0 -> 0; missing -> 0
    x = np.asarray(x, float)
    ok = np.isfinite(x); n = int(ok.sum())
    if n < 2:
        return np.zeros(len(x))
    mu = x[ok].mean(); sd = x[ok].std(ddof=1)
    if not sd > 0:
        return np.zeros(len(x))
    return np.where(ok, (x - mu) / sd, 0.0)


def e2_core(fz, ice, gl, is_pc):
    # s over U (pool and PubChem members together); g = max_PC s - max_pool s
    s = e2_z(fz) + 0.5 * e2_z(ice) + 0.5 * e2_z(gl)
    is_pc = np.asarray(is_pc, bool)
    g = (float(s[is_pc].max()) if is_pc.any() else float('-inf')) - (float(s[~is_pc].max()) if (~is_pc).any() else float('-inf'))
    return g, s


def e2_slots(g):
    if g > E2_T1:
        return SLOTS_TOP, 'top'
    if g > E2_T2:
        return SLOTS_AGG, 'aggressive'
    return SLOTS_GENTLE, 'gentle'                      # also g = nan (empty U)


def e2_reorder(is_f, s_pos, rank0):
    # slot-preserving: the positions of the formula-F members receive those members sorted by (-s, original f.z rank)
    pos = [i for i, f in enumerate(is_f) if f]
    new = list(range(len(is_f)))
    for slot, src in zip(pos, sorted(pos, key=lambda i: (-s_pos[i], rank0[i]))):
        new[slot] = src
    return new


def e2_val(d, smi, key):
    v = d.get(smi) if (smi is not None and isinstance(d, dict)) else None
    if v is None and isinstance(d, dict):
        v = d.get(key)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


_E2_FORMS = {}
def e2_form(smi):
    if smi not in _E2_FORMS:
        try:
            from rdkit import Chem as _E2Chem
            from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _E2CMF
            _E2_FORMS[smi] = _E2CMF(_E2Chem.MolFromSmiles(smi))
        except Exception:
            _E2_FORMS[smi] = None
    return _E2_FORMS[smi]


def e2_molecule(m, p):
    # -> dict(slots, tier, pc, pc_keys, g, ...) ; raises E2Fallback(reason) / any exception -> caller uses the v4i gate
    pfz = p.get('pool_fz')
    if not isinstance(pfz, dict):
        raise E2Fallback('no_pool_fz')
    if m not in BASE60:
        raise E2Fallback('no_base60')
    fz0, rank0 = PC_FZ0[m]
    pc_all, pk_all = list(p['pc']), list(p['pc_keys'])
    pcl, pck = pc_all[:E2_K], pk_all[:E2_K]
    pform = [e2_form(s) for s in pcl]
    F = pform[0]
    if F is None:
        raise E2Fallback('no_formula')
    bs, bk, bf = BASE60[m]
    ice = ICE_SCORES.get(str(m), {}) if isinstance(ICE_SCORES, dict) else {}
    gl = GL_SCORES.get(str(m), {}) if isinstance(GL_SCORES, dict) else {}
    mem = {}                                           # key -> [f.z, smiles | None, is_pc]
    if E2_POOL == 'window':
        for k, v in pfz.items():
            if POOL_FORM.get(k) == F:
                mem[k] = [v, None, False]
    for s, k, f in zip(bs, bk, bf):
        if f == F:
            v = pfz.get(k)
            mem[k] = [fz0.get(k, np.nan) if v is None else v, s, False]   # generated base candidate: f.z only if listed
    n_dup = 0
    for s, k, f in zip(pcl, pck, pform):
        if f == F:
            if k in mem:
                n_dup += 1; continue
            mem[k] = [fz0.get(k, np.nan), s, True]
    ks = list(mem)
    fz = np.array([np.nan if mem[k][0] is None else mem[k][0] for k in ks], float)
    ic = np.array([e2_val(ice, mem[k][1], k) for k in ks], float)
    gg = np.array([e2_val(gl, mem[k][1], k) for k in ks], float)
    isp = np.array([mem[k][2] for k in ks], bool)
    flags = []
    if not (~isp).any():
        raise E2Fallback('no_pool_member')           # PREREG_V4K.txt: no evidence comparison possible -> G2b gate
    if not (np.isfinite(ic).any() or np.isfinite(gg).any()):
        if E2_COV.get(m, True) or E2_UNCOVERED != 'e2':
            raise E2Fallback('no_scores')
        flags.append('e2_uncovered')
    g, s = e2_core(fz, ic, gg, isp)
    slots, tier = e2_slots(g)
    sk = dict(zip(ks, s.tolist()))
    new = e2_reorder([f == F for f in pform], [sk.get(k, 0.0) for k in pck], [rank0.get(k, 10 ** 6 + i) for i, k in enumerate(pck)])
    if new[0] != 0:
        flags.append('e2_pc_top1_changed')
    return dict(slots=slots, tier=tier, g=g, pc=[pcl[i] for i in new] + pc_all[E2_K:], pc_keys=[pck[i] for i in new] + pk_all[E2_K:],
                n_pool=int((~isp).sum()), n_pc=int(isp.sum()), n_dup=n_dup, n_ice=int(np.isfinite(ic).sum()),
                n_gl=int(np.isfinite(gg).sum()), flags=flags)


def v4i_gate(p):                                       # v4k: the fallback is the G2b gate of v4j (name kept)
    rel = p['pc_fz'][0] - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
    if rel > REL_TOP:
        return SLOTS_TOP, 'top'
    return (SLOTS_AGG, 'aggressive') if rel > REL_AGG else (SLOTS_GENTLE, 'gentle')


# == v4k main ==
E2_OK, POOL_FORM, E2_COV = True, {}, {}
try:
    if E2_POOL == 'window':
        _need = set()
        for _p in (PC.values() if isinstance(PC, dict) else []):
            if isinstance(_p, dict) and isinstance(_p.get('pool_fz'), dict):
                _need.update(_p['pool_fz'].keys())
        if _need:
            _pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key', 'formula'])
            _pm = _pm[_pm.key.isin(_need)]
            POOL_FORM = dict(zip(_pm.key.values.tolist(), _pm.formula.values.tolist()))
    _pos = te.ionization_mode.map(lambda v: isinstance(v, str) and v.lower() in ('positive', 'pos', '+', '1'))
    _cov = _pos & te.adduct.isin(['[M+H]+', '[M+Na]+'])          # = ice_runner / gl_runner is_covered
    E2_COV = _cov.groupby(te.molecule_id.values).any().to_dict()
except Exception as e:
    E2_OK = False
    print('E2 setup failed -> v4i gate for every molecule:', repr(e))
rows, stats, E2_LOG = [], dict(untouched=0, no_pc=0, e2_top=0, e2_aggressive=0, e2_gentle=0), {}
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    if p is None or not p['pc']:
        stats['no_pc'] += 1; final = smis
    elif lib_max >= LIB_TAU:
        stats['untouched'] += 1; final = smis
    else:
        r = None
        try:
            if not E2_OK:
                raise E2Fallback('setup')
            r = e2_molecule(mid, p)
        except E2Fallback as e:
            stats['fb_' + str(e)] = stats.get('fb_' + str(e), 0) + 1
        except Exception as e:
            stats['fb_exception'] = stats.get('fb_exception', 0) + 1
            if stats['fb_exception'] <= 5:
                print('E2 failed', mid, repr(e))
        if r is not None:
            slots, pcl, pck = r['slots'], r['pc'], r['pc_keys']
            stats['e2_' + r['tier']] += 1
            for f in r['flags']:
                stats[f] = stats.get(f, 0) + 1
            E2_LOG[str(mid)] = {k: r[k] for k in ('tier', 'g', 'n_pool', 'n_pc', 'n_dup', 'n_ice', 'n_gl', 'flags')}
        else:
            slots, tier = v4i_gate(p)
            stats['g2b_' + tier] = stats.get('g2b_' + tier, 0) + 1
            pcl, pck = p['pc'], p['pc_keys']
        final = merge(smis, keys, pcl, pck, slots)
"""
C6_TAIL_OLD = "print('merge stats', stats)\n"
C6_TAIL_NEW = C6_TAIL_OLD + """try:
    json.dump(E2_LOG, open('e2_log.json', 'w'))
except Exception as e:
    print('e2_log.json not written', repr(e))
"""


def patch_cell6(c6):
    c6 = rep1(c6, C6_HEAD_OLD, C6_HEAD_NEW, 'cell 6 header')
    c6 = rep1(c6, C6_LOOP_OLD, C6_FUNCS, 'cell 6 loop')
    return rep1(c6, C6_TAIL_OLD, C6_TAIL_NEW, 'cell 6 tail')


def build(base_nb, pool_mode='window'):
    nb = json.loads(json.dumps(base_nb))
    src = lambda i: ''.join(nb['cells'][i]['source'])
    put(nb, 0, patch_cell0(src(0), pool_mode))
    put(nb, 1, patch_cell1(src(1)))
    put(nb, 5, patch_cell5(src(5)))
    put(nb, 6, patch_cell6(src(6)))
    for c in nb['cells']:
        compile(''.join(c['source']), 'cell', 'exec')
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kernel', default='casmi26-v4k-inference'); ap.add_argument('--base', default='nb_v4i/casmi26-v4i-inference')
    ap.add_argument('--pool', default='window', choices=['window', 'base60'])
    a = ap.parse_args()
    K = os.path.join(R, 'kaggle')
    ref = json.load(open(os.path.join(K, a.base + '.ipynb'), encoding='utf-8'))
    nb = build(ref, a.pool)
    out = os.path.join(K, 'nb_' + a.kernel.replace('casmi26-', '').replace('-inference', ''))
    os.makedirs(out, exist_ok=True)
    json.dump(nb, open(os.path.join(out, f'{a.kernel}.ipynb'), 'w', encoding='utf-8'), indent=1)
    km = json.load(open(os.path.join(K, os.path.dirname(a.base), 'kernel-metadata.json')))
    km.update(id=f'ahmedberatozer/{a.kernel}', title=a.kernel, code_file=f'{a.kernel}.ipynb')
    json.dump(km, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
    for i, (x, y) in enumerate(zip(ref['cells'], nb['cells'])):
        sx, sy = ''.join(x['source']), ''.join(y['source'])
        if sx != sy:
            if i == 1:                                  # show the RUNNER string diff, not the one-line literal
                sx, sy = string_assign(sx, 'RUNNER'), string_assign(sy, 'RUNNER')
                assert string_assign(''.join(x['source']), 'CORE') == string_assign(''.join(y['source']), 'CORE')
                print('--- cell 1 (RUNNER string; CORE and the rest of the cell byte-identical)')
            else:
                print(f'--- cell {i}')
            for l in difflib.unified_diff(sx.split('\n'), sy.split('\n'), lineterm='', n=0):
                if l[:1] in '+-' and l[:3] not in ('+++', '---'):
                    print('  ' + l[:170])
    print('[build_v4k]', out, km['id'], 'dataset_sources', km['dataset_sources'])


if __name__ == '__main__':
    main()
