"""a121.feat: A の窓の候補の特徴の素 (p117_feat.probe の isJ = False・own なし・readd なし・**正解なし**の経路を移植)。

p117_feat との違い (NB では正解が無いので):
  - 正解の骨格の PC の entry に cap の後でも key を付ける処理が無い (p117_score.load_lane はその行 = cap の外の正解の骨格の entry を
    外し、cap の後の rank_fz は KEY_CAP + 1 に丸めるので、残りの行の特徴は同じ)
  - 順位の診断 (r_R0 等) を作らない
  - PC の key ごとに S の最大の entry (SMILES・S・知名度) を表の deep_smi・deep_S・deep_pop に持つ (α_d の深い PC の list =
    集合 ∩ pass 2 ∖ pool の材料、p119_probe の deep と同じ定義: key を計算した pass 2 の entry の中の S の最大)

使い方: init(paths) を親プロセスで 1 回 → fork した worker で probe(task)。task = (molecule_id, 中性質量の中央値, z (float32), queries)
queries = [(mz, intensity, mode ±1)] (分子の spectrum の先頭 16 行)。返り値 = (summary dict, table dict or None)
"""
import importlib, os, sys, time

import numpy as np

KEY_CAP = 1000
K_U = 50
NREF_CAP = 10
POP_LAM, POP_UNION, PC_N1, PPM = 0.25, 200, 5000, 10.0
_W = {}


def _need(paths, k):
    v = paths.get(k)
    assert v and os.path.exists(v), f'a121.feat.init: {k} が無い ({v})'   # 既定値に落ちない (lane ごとの WORK を必須に、B1)
    return v


def init(paths, verbose=False):
    """paths: probe_dir (probe_core2.py の dir)・code (v5 の casmi package の dir)・pcdir・pool (fp_bits.npy・pool_meta.parquet)・
    pop (知名度の dir)・work (library の WORK)・e2 (e2 の DB の train 以外の表 parquet: part・smiles・key・mass、質量順)"""
    import pandas as pd
    t0 = time.time()
    for k in ('probe_dir', 'code', 'pcdir', 'pool', 'pop', 'work', 'e2'):
        _need(paths, k)
    os.environ['CASMI_POP_DIR'] = paths['pop']; os.environ['CASMI_POP_LAM'] = str(POP_LAM); os.environ['CASMI_POP_UNION'] = str(POP_UNION)
    for d in (paths['code'], paths['probe_dir']):
        if d not in sys.path:
            sys.path.insert(0, d)
    pc = importlib.import_module('probe_core2')
    assert (pc._POP_LAM, pc._POP_UNION, pc.PC_N1, pc.PPM) == (POP_LAM, POP_UNION, PC_N1, PPM), \
        ('probe_core2 の定数が v17 と違う', pc._POP_LAM, pc._POP_UNION, pc.PC_N1, pc.PPM)
    if 'ls' not in pc._W:
        pc.init_worker(paths['pcdir'], os.path.join(paths['pool'], 'fp_bits.npy'), os.path.join(paths['pool'], 'pool_meta.parquet'), paths['code'])
    assert len(pc._W['ls']) == len(pc._W['mass']) > 0
    _W['pc'] = pc
    from casmi import chem, spectra as spmod
    from casmi.library import Library, SearchCfg
    _W['chem'] = chem; _W['spmod'] = spmod; _W['cfg'] = SearchCfg()
    pm = pd.read_parquet(os.path.join(paths['pool'], 'pool_meta.parquet'), columns=['key', 'smiles', 'mass', 'src'])
    km = {}
    for k, s in zip(pm.key.values, pm.src.values):
        b = (1 if s in (1, 3) else 0) | (2 if s in (2, 3) else 0) | (4 if s == 4 else 0)
        km[k] = km.get(k, 0) | b
    _W['pool_mask'] = km
    pm = pm.sort_values('mass', kind='mergesort').reset_index(drop=True)
    _W['pool_mass'] = pm.mass.values.astype(np.float64); _W['pool_smi'] = pm.smiles.values.astype(object)
    _W['pool_key'] = pm.key.values.astype(object)
    # e2 の DB = train 以外 (Dataset の表) + WORK の train 構造 (p116_r0.e2_table と同じ並び: concat → 質量の mergesort)
    E = pd.read_parquet(paths['e2'], columns=['part', 'smiles', 'key', 'mass'])
    assert len(E) and not (E.part == 'train').any(), 'e2 の表に train の行がある'
    st = pd.read_parquet(os.path.join(paths['work'], 'train_structs.parquet'), columns=['smiles', 'key', 'mass'])
    assert len(st) > 1000, len(st)
    E = pd.concat([E, st.assign(part='train')[['part', 'smiles', 'key', 'mass']]], ignore_index=True)
    E = E.dropna(subset=['key', 'mass']).sort_values('mass', kind='mergesort').reset_index(drop=True)
    _W['e2_mass'] = E.mass.values.astype(np.float64); _W['e2_smi'] = E.smiles.values.astype(object)
    _W['e2_key'] = E.key.values.astype(object)
    _W['e2_nontrain'] = set(E.key.values[E.part.values != 'train'].tolist())
    _W['n_e2'] = len(E)
    L = Library(paths['work'], verbose=verbose)
    _W['L'] = L
    _W['lib_key'] = L.struct_key[L.sid]
    _W['struct_smi'] = dict(zip(L.struct_key, L.struct_smiles))
    _W['n_lib'] = int(len(L.sid))
    _W['init_secs'] = time.time() - t0
    return dict(n_pc=int(len(pc._W['mass'])), n_pool=int(len(pm)), n_e2=_W['n_e2'], n_lib=_W['n_lib'], secs=round(_W['init_secs'], 1))


def _win(mass, target):
    tol = target * 10e-6
    return int(np.searchsorted(mass, target - tol, 'left')), int(np.searchsorted(mass, target + tol, 'right'))


def probe(task):
    """1 分子。返り値 (summary, table)。窓に候補が無ければ table = None (A を作れない分子 (iii))"""
    mid, target, z, queries = task
    T = {}; t0 = time.time()
    pc = _W['pc']; W = pc._W
    chem = _W['chem']; Chem = W['Chem']; gen = W['ecfp4']; bits = W['bits']
    res = dict(molecule_id=mid, target=float(target))
    smis = pc._window(float(target)); n = len(smis)
    a0 = int(np.searchsorted(W['mass'], float(target) - float(target) * pc.PPM * 1e-6, 'left'))
    res['n_pc_window'] = n
    idx = np.zeros(0, int); pop = np.zeros(0, np.float32)
    if n:
        raw_e = W['raw_e']; z_e = z[W['sel_e']].astype(np.float32)
        ok = np.zeros(n, bool); sc1 = np.full(n, -np.inf, np.float32); CH = 4096
        for c0 in range(0, n, CH):
            c1 = min(n, c0 + CH)
            E = np.zeros((c1 - c0, len(raw_e)), np.float32)
            for i in range(c0, c1):
                m = Chem.MolFromSmiles(smis[i])
                if m is None:
                    continue
                E[i - c0] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
            sc1[c0:c1] = E @ z_e
        sc1[~ok] = -np.inf
        pop = (np.asarray(W['ls'][a0:a0 + n], np.float32) + np.asarray(W['lp'][a0:a0 + n], np.float32))
        n1 = min(pc.PC_N1, int(ok.sum()))
        if n1:
            top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
            pp = np.where(ok, pop, -np.inf); ku = min(pc._POP_UNION, int(ok.sum()))
            idx = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    T['pc_pass1'] = time.time() - t0
    cand_smi, cand_key, cand_src = [], [], []
    for i in idx:
        cand_smi.append(smis[int(i)]); cand_key.append(None); cand_src.append(0)
    a, b = _win(_W['pool_mass'], float(target))
    for j in range(a, b):
        cand_smi.append(_W['pool_smi'][j]); cand_key.append(_W['pool_key'][j]); cand_src.append(1)
    npool = b - a
    a, b = _win(_W['e2_mass'], float(target))
    for j in range(a, b):
        cand_smi.append(_W['e2_smi'][j]); cand_key.append(_W['e2_key'][j]); cand_src.append(2)
    res.update(n_pass2=int(len(idx)), n_pool_win=int(npool), n_e2_win=int(b - a))
    # ---- library (key ごとの最大・当たった query の数・参照の本数)
    t1 = time.time()
    L = _W['L']; c = _W['cfg']; spmod = _W['spmod']
    lib, libref, nq03, nq07, refs = {}, set(), {}, {}, {}
    nq = 0
    for (mz, it, mode) in queries:
        qm, qp = L.prep(mz, it, c)
        if len(qm) == 0:
            continue
        nq += 1
        lc = L.window(float(target), c.ppm_win, None, mode)
        if len(lc) == 0:
            continue
        sc = spmod.search(qm, qp, lc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
        ks = _W['lib_key'][lc]
        qbest = {}
        for k, v, s_ in zip(ks, sc, lc):
            libref.add(k)
            refs.setdefault(k, set()).add(int(s_))
            if v > lib.get(k, 0.0):
                lib[k] = float(v)
            if v > qbest.get(k, -1.0):
                qbest[k] = float(v)
        for k, v in qbest.items():
            if v >= 0.3:
                nq03[k] = nq03.get(k, 0) + 1
            if v >= 0.7:
                nq07[k] = nq07.get(k, 0) + 1
    res['n_query_used'] = nq
    known = set(k for k in cand_key if k is not None)
    for k in libref:
        if k not in known:
            cand_smi.append(_W['struct_smi'][k]); cand_key.append(k); cand_src.append(3)
    T['lib'] = time.time() - t1
    t1 = time.time()
    nc = len(cand_smi)
    fz = np.full(nc, -np.inf)
    for i, s in enumerate(cand_smi):
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        fz[i] = float(fp[bits].astype(np.float32) @ z)
    T['fp'] = time.time() - t1
    t1 = time.time()
    keyc = {}

    def key(i):
        if cand_key[i] is not None:
            return cand_key[i]
        if i not in keyc:
            keyc[i] = chem.score_key(cand_smi[i])
        return keyc[i]
    hasfp = np.isfinite(fz)
    res['n_cand_entries'] = int(hasfp.sum())
    pmask = _W['pool_mask']

    def in_pool(k):
        return bool(pmask.get(k, 0) & 7)          # p117_feat.in_pool の own なし (b & 6 または b & 1)
    npc = len(idx)
    pc_keys, pc_smi, pc_S = [], [], []
    S = None
    if npc:
        fzp = fz[:npc]
        okp = np.isfinite(fzp)
        if okp.any():
            mu, sd = float(fzp[okp].mean()), float(fzp[okp].std())
            S = np.where(okp, (fzp - mu) / (sd + 1e-9) + 0.25 * pop[idx], -np.inf)
            seen = set()
            for j in np.argsort(-S, kind='stable'):
                if not okp[j]:
                    break
                k = key(int(j))
                if k is None or k in seen:
                    continue
                seen.add(k)
                if in_pool(k):
                    continue
                pc_keys.append(k); pc_smi.append(cand_smi[j]); pc_S.append(float(S[j]))
                if len(pc_keys) >= K_U:
                    break
    res.update(pc_keys=pc_keys, pc_smi=pc_smi, pc_S=pc_S)
    order = np.argsort(-fz, kind='stable')
    kbest, korder, kpc, kpop, ksmi = {}, [], {}, {}, {}
    for j in order:
        if not hasfp[j]:
            break
        if len(korder) >= KEY_CAP and cand_key[j] is None:
            continue
        k = key(int(j))
        if k is None:
            continue
        if cand_src[j] == 0:
            kpc[k] = True
            pv = float(pop[idx[j]]) if j < npc else np.nan
            if not (k in kpop and kpop[k] >= pv):
                kpop[k] = pv
        if k in kbest:
            continue
        kbest[k] = float(fz[j]); korder.append(k); ksmi[k] = cand_smi[j]
    T['keys'] = time.time() - t1
    res['n_keys'] = len(korder); res['n_score_key'] = len(keyc)
    res['lib_max'] = float(max(lib.values())) if lib else 0.0
    # PC の key ごとの S の最大の entry (key を計算した PC の entry の中、同点は先の entry)
    deep = {}
    if S is not None:
        for j, k in keyc.items():
            if j >= npc or k is None or not np.isfinite(S[j]):
                continue
            s_ = float(S[j])
            if k not in deep or s_ > deep[k][1]:
                deep[k] = (cand_smi[j], s_, float(pop[idx[j]]))
    if not korder:
        res['cannot'] = 'no_cand'
        res['secs'] = time.time() - t0; res['T'] = T
        return res, None
    tab = dict(key=korder, fz=np.array([kbest[k] for k in korder], np.float32),
               pop=np.array([kpop.get(k, np.nan) for k in korder], np.float32),
               from_pc=np.array([kpc.get(k, False) for k in korder], bool),
               lib=np.array([lib.get(k, 0.0) for k in korder], np.float32),
               nq03=np.array([nq03.get(k, 0) for k in korder], np.int8),
               nq07=np.array([nq07.get(k, 0) for k in korder], np.int8),
               nref=np.array([min(NREF_CAP, len(refs.get(k, ()))) for k in korder], np.int8),
               f_coco=np.array([bool(pmask.get(k, 0) & 2) for k in korder], bool),
               f_train=np.array([bool(pmask.get(k, 0) & 1) for k in korder], bool),
               f_lib=np.array([k in libref for k in korder], bool),
               f_e2=np.array([k in _W['e2_nontrain'] for k in korder], bool),
               f_pool=np.array([in_pool(k) for k in korder], bool),
               smiles=[ksmi[k] for k in korder],
               deep_smi=[deep[k][0] if k in deep else None for k in korder],
               deep_S=np.array([deep[k][1] if k in deep else np.nan for k in korder], np.float64),
               deep_pop=np.array([deep[k][2] if k in deep else np.nan for k in korder], np.float64))
    tab['rank_fz'] = np.arange(1, len(korder) + 1, dtype=np.int32)
    res['secs'] = time.time() - t0; res['T'] = T
    return res, tab
