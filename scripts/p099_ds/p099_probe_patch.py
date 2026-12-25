
# ---- PROP-099 patch: PubChem 枠の 2 段目に w·msa_z (msa = 自前 head の DreaMS 埋め込み ↔ Morgan r2 2048 の cos) ----
# probe_core2 (b421 v17) の後に足す。S は msa を含めない zf + λ·pop (昇格の閾値を動かさない)。worker は fork なので torch を使わず numpy で。
_P099_QZ = os.environ.get('P099_QZ'); _P099_HEAD = os.environ.get('P099_HEAD'); _P099_W = float(os.environ.get('P099_W', '0'))
_init_worker_v17 = init_worker


def init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):
    _init_worker_v17(pc_dir, bits_path, pool_meta_path, code_dir)
    if _P099_QZ and _P099_W > 0:
        from rdkit.Chem import rdFingerprintGenerator as _RFG
        _W['p099_mh'] = []       # head の版ごと (平均 = cos の平均、PROP-099 p099-ens-rule)
        for hp in _P099_HEAD.split(','):
            d = np.load(hp)
            _W['p099_mh'].append({k: d[k].astype(np.float32) for k in d.files})
        q = np.load(_P099_QZ)
        _W['p099_qz'] = dict(zip([str(x) for x in q['molecule_id']], q['z'].astype(np.float64)))
        assert all(v.shape[0] == len(_W['p099_mh']) for v in _W['p099_qz'].values()), 'p099: qz と head の数が違う'
        _W['p099_gen'] = _RFG.GetMorganGenerator(radius=2, fpSize=2048)


def _p099_msa(mols, qz):
    """qz: (head, 512)。msa = head ごとの cos の平均"""
    gen = _W['p099_gen']
    out = np.zeros(len(mols))
    for a in range(0, len(mols), 4096):
        ch = mols[a:a + 4096]
        x0 = np.zeros((len(ch), 2048), np.float32)
        for i, m in enumerate(ch):
            if m is not None:
                x0[i] = gen.GetFingerprintAsNumPy(m)
        acc = np.zeros(len(ch))
        for MH, q in zip(_W['p099_mh'], qz):
            acc += _p099_cos(x0, MH, q)
        out[a:a + len(ch)] = acc / len(_W['p099_mh'])
    return out


def _p099_cos(x, MH, qz):
    from scipy.special import erf
    if True:
        mu = x.mean(1, keepdims=True); var = x.var(1, keepdims=True)
        x = (x - mu) / np.sqrt(var + 1e-5) * MH['net.0.weight'] + MH['net.0.bias']
        x = x @ MH['net.1.weight'].T + MH['net.1.bias']; x = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
        x = x @ MH['net.4.weight'].T + MH['net.4.bias']; x = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
        x = x @ MH['net.6.weight'].T + MH['net.6.bias']
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        return x @ qz


def probe_one(task):
    mid, target, z = task
    t0 = time.time()
    chem = _W['chem']; Chem = _W['Chem']; gen = _W['ecfp4']
    tol = float(target) * PPM * 1e-6
    a0 = int(np.searchsorted(_W['mass'], float(target) - tol, 'left'))
    smis = _window(float(target))
    n = len(smis)
    diag = dict(molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0, fz_top=None, msa_used=False)
    if n == 0:
        diag['secs'] = time.time() - t0
        return mid, [], [], [], diag
    raw_e = _W['raw_e']; z_e = z[_W['sel_e']].astype(np.float32)
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    mols = [None] * n
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mols[i] = m
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(PC_N1, int(ok.sum()))
    diag['n_pass1'] = n1
    if n1 == 0:
        diag['secs'] = time.time() - t0
        return mid, [], [], [], diag
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    use_pop = ('ls' in _W) and _POP_LAM > 0
    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) if use_pop else np.zeros(n, np.float32)
    if use_pop and _POP_UNION > 0:
        pp = np.where(ok, pop, -np.inf); ku = min(_POP_UNION, int(ok.sum()))
        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    bits = _W['bits']
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
    diag['n_pass2'] = len(idx)
    if not idx:
        diag['secs'] = time.time() - t0
        return mid, [], [], [], diag
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)
    keyc = {}
    def key(j):
        if j not in keyc:
            keyc[j] = chem.score_key(smis[idx[j]]); diag['n_keyed'] += 1
        return keyc[j]
    for j in np.argsort(-fz, kind='stable'):
        k = key(j)
        if k is not None and k not in _W['pool_keys']:
            diag['fz_top'] = float(fz[j]); break
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    base = zf + _POP_LAM * pop[idx]
    sc = base
    qz = _W.get('p099_qz', {}).get(str(mid))
    if qz is not None and _P099_W > 0:
        m2 = _p099_msa([mols[i] for i in idx], qz)
        sc = base + _P099_W * (m2 - m2.mean()) / (m2.std() + 1e-9)
        diag['msa_used'] = True
    order = np.argsort(-sc, kind='stable')
    out, out_s, out_k, out_p, out_b, seen = [], [], [], [], [], set()
    for j in order:
        k = key(j)
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in _W['pool_keys']:
            diag['n_in_pool'] += 1
            continue
        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]])); out_b.append(float(base[j]))
        if len(out) >= K:
            break
    diag['n_listed'] = len(out)
    diag['S'] = float(out_b[0]) if out_b else 0.0
    diag['top_pop'] = float(out_p[0]) if out_p else 0.0
    diag['secs'] = time.time() - t0
    return mid, out, out_s, out_k, diag
