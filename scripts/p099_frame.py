"""PROP-099 縮めた判定 (i): engine 3 の試作の点 msa を PubChem 枠の 2 段目の点に w·msa_z で足した枠と iso 順位 (規則 ledger `p099-s1-rule`)。

main の scripts/p096_rmeter.py (R、PROP-096) の枠の作り方を腕 AB だけで再現し (identity: w = 0 の枠が保存物 p097/inputs の PC と全分子一致)、
2 段目の点 sc = zf + 0.25·pop + w·msa_z (w の格子 W)。msa = 自前 head の cos (query の埋め込みは scripts/p099_g0.py --stage qz)。
msa_z は 2 段目の候補の平均・SD で z 化 (iso の候補と正解も同じ平均・SD)。iso の点 = zf + w·msa_z (pop なし、096 と同じ)。
昇格の量 S は msa を含めない zf + 0.25·pop で取り直す (rel の閾値を動かさない)。msa の無い分子 (正イオン ≤ 1000 の spectrum なし) は全 w で AB と同じ。
出力: data/processed/p099/frame/<panel>.json  {mol: {mid: {iso: {w: rank}, arms: {w: {pc, pc_keys, pc_fz, S, fz_top, top_pop, best_pool_fz}}}}}
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
         .venv_fwd/bin/python scripts/p099_frame.py --panel e180_400
"""
import argparse, json, os, sys, time, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
MAIN_ROOT = os.path.dirname(MAIN)
sys.path.insert(0, os.path.join(MAIN_ROOT, 'scripts'))       # main に取り込まれた PROP-096 の R
import p096_rmeter as R96  # noqa: E402

pc = R96.pc
_W = R96._W
W = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
OUT = os.path.join(MAIN, 'processed/p099/frame')
NB = 2048
MH = {}


def _gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def mol_emb(F):
    """F: (n, 2048) float32 の Morgan bit → 正規化した 512 次元 (scripts/p099_g0.py の Head と同じ式)"""
    x = F
    mu = x.mean(1, keepdims=True); var = x.var(1, keepdims=True)
    x = (x - mu) / np.sqrt(var + 1e-5) * MH['net.0.weight'] + MH['net.0.bias']
    x = _gelu(x @ MH['net.1.weight'].T + MH['net.1.bias'])
    x = _gelu(x @ MH['net.4.weight'].T + MH['net.4.bias'])
    x = x @ MH['net.6.weight'].T + MH['net.6.bias']
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def morgan(mols):
    from rdkit.Chem import rdFingerprintGenerator
    gen = _W.setdefault('_m2048', rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NB))
    F = np.zeros((len(mols), NB), np.float32)
    for i, m in enumerate(mols):
        if m is not None:
            F[i] = gen.GetFingerprintAsNumPy(m)
    return F


def init(pc_dir, bits_path, pool_meta_path, code_dir, head_path):
    R96.init_worker2(pc_dir, bits_path, pool_meta_path, code_dir, [])
    if isinstance(head_path, dict):      # 平均の head (p099-ens-rule): 版ごとに読み、probe で cos を平均
        for t, hp in head_path.items():
            d = np.load(hp)
            MHS[t] = {k: d[k].astype(np.float32) for k in d.files}
        return
    d = np.load(head_path)
    MH.update({k: d[k].astype(np.float32) for k in d.files})


def probe(task):
    mid, target, z, truth_smi, qz = task
    t0 = time.time()
    chem = _W['chem']; Chem = _W['Chem']; gen = _W['ecfp4']
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    PC_N1, K, POP_LAM, POP_UNION = pc.PC_N1, pc.K, pc._POP_LAM, pc._POP_UNION
    bits = _W['bits']
    tm = Chem.MolFromSmiles(truth_smi)
    assert tm is not None, mid
    tsk = R96._skel(tm); tform = CalcMolFormula(tm)
    tfp = chem.raw_fingerprint(truth_smi)
    assert tfp is not None, mid
    tfp = tfp[bits].astype(np.float32)
    tol = float(target) * pc.PPM * 1e-6
    a0 = int(np.searchsorted(_W['mass'], float(target) - tol, 'left'))
    smis = pc._window(float(target))
    n = len(smis)
    res = dict(n_window=n, has_msa=qz is not None, iso={}, arms={})
    if n == 0:
        return mid, res
    raw_e = _W['raw_e']
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    mols, iso_rows = [None] * n, []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mols[i] = m
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
        if R96._skel(m) != tsk and CalcMolFormula(m) == tform:
            iso_rows.append(i)
    use_pop = ('ls' in _W) and POP_LAM > 0
    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) if use_pop else np.zeros(n, np.float32)
    popi = None
    if use_pop and POP_UNION > 0 and ok.any():
        pp = np.where(ok, pop, -np.inf); ku = min(POP_UNION, int(ok.sum()))
        popi = np.argpartition(-pp, ku - 1)[:ku]
    fpc, keyc = {}, {}

    def getfp(i):
        if i not in fpc:
            fp = chem.raw_fingerprint(smis[i])
            fpc[i] = None if fp is None else fp[bits]
        return fpc[i]

    def key(i):
        if i not in keyc:
            keyc[i] = chem.score_key(smis[i])
        return keyc[i]
    z_e = z[_W['sel_e']].astype(np.float32)
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(PC_N1, int(ok.sum()))
    if n1 == 0:
        return mid, res
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    if popi is not None:
        top1 = np.union1d(top1, popi)
    fz, idx = [], []
    for i in top1:
        fp = getfp(int(i))
        if fp is None:
            continue
        fz.append(float(fp.astype(np.float32) @ z)); idx.append(int(i))
    if not idx:
        return mid, res
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)
    fz_top = None
    for j in np.argsort(-fz, kind='stable'):
        k = key(int(idx[j]))
        if k is not None and k not in _W['pool_keys']:
            fz_top = float(fz[j]); break
    mu, sd = fz.mean(), fz.std() + 1e-9
    zf = (fz - mu) / sd
    # msa: 2 段目の候補・iso の候補 (抽出)・正解
    rng = np.random.default_rng(zlib.crc32(mid.encode()))
    iso_sub = iso_rows if len(iso_rows) <= R96.ISO_CAP else sorted(rng.choice(iso_rows, R96.ISO_CAP, replace=False).tolist())
    iso_scale = len(iso_rows) / max(1, len(iso_sub))
    iso_fz = []
    iso_ok = []
    for i in iso_sub:
        fp = getfp(i) if i in fpc else chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        if i not in fpc:
            fp = fp[bits]
        iso_fz.append(float(fp.astype(np.float32) @ z)); iso_ok.append(i)
    iso_fz = (np.asarray(iso_fz, np.float64) - mu) / sd
    tzf = (float(tfp @ z) - mu) / sd
    if qz is not None:
        def msa_of(rows, extra=None):
            ms = [mols[r] for r in rows] + ([extra] if extra is not None else [])
            out = np.zeros(len(ms))
            for a in range(0, len(ms), 4096):
                Fm = morgan(ms[a:a + 4096])
                if isinstance(qz, dict):        # cos の平均 (p099-ens-rule)
                    acc = []
                    for t, q in qz.items():
                        MH.clear(); MH.update(MHS[t]); acc.append(mol_emb(Fm) @ q)
                    out[a:a + 4096] = np.mean(acc, 0)
                else:
                    out[a:a + 4096] = mol_emb(Fm) @ qz
            return out
        m2 = msa_of(list(idx))
        mm, ms_ = m2.mean(), m2.std() + 1e-9
        msa2 = (m2 - mm) / ms_
        mi = msa_of(iso_ok, tm)
        msa_iso, msa_t = (mi[:-1] - mm) / ms_, (mi[-1] - mm) / ms_
    else:
        msa2 = np.zeros(len(idx)); msa_iso = np.zeros(len(iso_ok)); msa_t = 0.0
    fzr = None
    for w in W:
        # iso 順位
        ti = tzf + w * msa_t
        fi = iso_fz + w * msa_iso
        res['iso'][str(w)] = 1.0 + float((fi > ti).sum()) * iso_scale
        sc = zf + POP_LAM * pop[idx] + w * msa2
        base = zf + POP_LAM * pop[idx]
        order = np.argsort(-sc, kind='stable')
        out, out_k, out_p, out_sc, out_b, seen = [], [], [], [], [], set()
        for j in order:
            k = key(int(idx[j]))
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in _W['pool_keys']:
                continue
            out.append(smis[idx[j]]); out_k.append(k); out_p.append(float(pop[idx[j]])); out_sc.append(float(sc[j])); out_b.append(float(base[j]))
            if len(out) >= K:
                break
        res['arms'][str(w)] = dict(pc=out, pc_keys=out_k, pc_fz=out_sc, fz_top=fz_top, S=float(out_b[0]) if out_b else 0.0,
                                   top_pop=float(out_p[0]) if out_p else 0.0)
    res.update(n_iso=len(iso_rows), n_pass2=len(idx), secs=time.time() - t0)
    return mid, res


MHS = {}
GROUPS = {}


def init_iso(pc_dir, bits_path, pool_meta_path, code_dir, heads, groups):
    R96.init_worker2(pc_dir, bits_path, pool_meta_path, code_dir, [])
    GROUPS.update(groups)
    for t, path in heads.items():
        d = np.load(path)
        MHS[t] = {k: d[k].astype(np.float32) for k in d.files}


def probe_iso(task):
    """U4 の seed の床: 枠の 2 段目と iso の候補・正解だけを作り、head ごとに w 0 / 0.3 の iso 順位 (probe と同じ定義)"""
    mid, target, z, truth_smi, qzs = task
    t0 = time.time()
    chem = _W['chem']; Chem = _W['Chem']; gen = _W['ecfp4']
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    PC_N1, POP_LAM, POP_UNION = pc.PC_N1, pc._POP_LAM, pc._POP_UNION
    bits = _W['bits']
    tm = Chem.MolFromSmiles(truth_smi)
    tsk = R96._skel(tm); tform = CalcMolFormula(tm)
    tfp = chem.raw_fingerprint(truth_smi)[bits].astype(np.float32)
    tol = float(target) * pc.PPM * 1e-6
    a0 = int(np.searchsorted(_W['mass'], float(target) - tol, 'left'))
    smis = pc._window(float(target))
    n = len(smis)
    res = dict(iso={})
    if n == 0:
        return mid, res
    raw_e = _W['raw_e']
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    mols, iso_rows = [None] * n, []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mols[i] = m
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
        if R96._skel(m) != tsk and CalcMolFormula(m) == tform:
            iso_rows.append(i)
    use_pop = ('ls' in _W) and POP_LAM > 0
    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) if use_pop else np.zeros(n, np.float32)
    z_e = z[_W['sel_e']].astype(np.float32)
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(PC_N1, int(ok.sum()))
    if n1 == 0:
        return mid, res
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    if use_pop and POP_UNION > 0:
        pp = np.where(ok, pop, -np.inf); ku = min(POP_UNION, int(ok.sum()))
        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[int(i)])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
    fz = np.asarray(fz, np.float64)
    mu, sd = fz.mean(), fz.std() + 1e-9
    rng = np.random.default_rng(zlib.crc32(mid.encode()))
    iso_sub = iso_rows if len(iso_rows) <= R96.ISO_CAP else sorted(rng.choice(iso_rows, R96.ISO_CAP, replace=False).tolist())
    iso_scale = len(iso_rows) / max(1, len(iso_sub))
    iso_fz, iso_ok = [], []
    for i in iso_sub:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        iso_fz.append(float(fp[bits].astype(np.float32) @ z)); iso_ok.append(i)
    iso_fz = (np.asarray(iso_fz, np.float64) - mu) / sd
    tzf = (float(tfp @ z) - mu) / sd
    F2 = morgan([mols[r] for r in idx]); FI = morgan([mols[r] for r in iso_ok] + [tm])
    cos2, cosi = {}, {}
    for t, qz in qzs.items():
        if qz is None:
            continue
        MH.clear(); MH.update(MHS[t])
        cos2[t] = np.concatenate([mol_emb(F2[a:a + 4096]) @ qz for a in range(0, len(F2), 4096)])
        cosi[t] = np.concatenate([mol_emb(FI[a:a + 4096]) @ qz for a in range(0, len(FI), 4096)])
    for g, tags in GROUPS.items():         # 平均 = cos の平均 (p099-ens-rule)
        if not all(t in cos2 for t in tags):
            continue
        m2 = np.mean([cos2[t] for t in tags], 0); mi = np.mean([cosi[t] for t in tags], 0)
        mm, ms_ = m2.mean(), m2.std() + 1e-9
        msa_iso, msa_t = (mi[:-1] - mm) / ms_, (mi[-1] - mm) / ms_
        res['iso'][g] = {str(w): 1.0 + float(((iso_fz + w * msa_iso) > (tzf + w * msa_t)).sum()) * iso_scale for w in (0.0, 0.3)}
    res['secs'] = time.time() - t0
    return mid, res


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--tag', default='', help='head の版 (例 _c1 = np-examples の行を除いて学習した head)')
    ap.add_argument('--out-tag', default='', help='出力の名前の追加 (例 _ens)')
    ap.add_argument('--ens', default='', help='枠を head の群の cos の平均で (例 _s1,_s2,_s3,_s4,_s5、p099-ens-rule)')
    ap.add_argument('--iso-heads', default='', help='U4: iso だけを head の版ごとに (例 ,_s1,_s2,_c1)。E180 の奇 (crc32 % 2 == 1) だけ')
    a = ap.parse_args()
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import torch
    from casmi import fpnet, chem
    assert torch.cuda.is_available(), 'GPU が見えない'
    T0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    pA, pB = os.path.join(R96.V3MOD, 'fpnet_0.pt'), os.path.join(R96.V3MOD, 'fpnet_1.pt')
    bank = fpnet.ModelBank([pA, pB], device='cuda')
    bits = np.load(os.path.join(R96.POOL, 'fp_bits.npy')); nbits = len(bits)
    pm = pd.read_parquet(os.path.join(R96.POOL, 'pool_meta.parquet'), columns=['mass', 'key'])
    pmass = pm.mass.values.astype(np.float64)
    pfp = np.load(os.path.join(R96.POOL, 'pool_fp.npy'), mmap_mode='r')
    if a.panel == 'jnp_c1':     # class 1 の模擬: comp (p093_diag) の test・truth、枠の照合は本線の none の run (p096/c1/none) の pc_lists
        C1 = os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')
        te = pd.read_parquet(os.path.join(C1, 'test.parquet'))
        truth = pd.read_parquet(os.path.join(C1, 'truth.parquet'))
        ref = json.load(open(os.path.join(MAIN, 'processed/p096/c1/none/kroot/kaggle/working/pc_lists.json')))
    else:
        te = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', a.panel, 'test.parquet'))
        tdir = 'mb116' if a.panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', tdir, 'truth.parquet'))
        ref = json.load(open(os.path.join(MAIN_ROOT, R96.PANELS[a.panel], 'kroot/kaggle/working/pc_lists.json')))
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    truth = dict(zip(truth.molecule_id.astype(str), truth.smiles))
    hgroups = {}
    if a.iso_heads:      # 'g=t1+t2;h=t3' (t は head の版。'' は gate 0) または旧形式 ',_s1,_s2' (版ごとに 1 群)
        if '=' in a.iso_heads:
            for part in a.iso_heads.split(';'):
                g, ts = part.split('=', 1)
                hgroups[g] = ts.split('+') if ts else ['']
        else:
            hgroups = {t: [t] for t in a.iso_heads.split(',')}
    iso_tags = sorted({t for ts in hgroups.values() for t in ts}) if hgroups else None
    if iso_tags:
        QZS = {}
        for t in iso_tags:
            d = np.load(os.path.join(MAIN, 'processed/p099/qz', f'{a.panel}{t}.npz'))
            QZS[t] = dict(zip(d['molecule_id'].astype(str), d['z'].astype(np.float64)))
        QZ = QZS[iso_tags[0]]
    elif a.ens:
        ens = a.ens.split(',')
        QE = {}
        for t in ens:
            d = np.load(os.path.join(MAIN, 'processed/p099/qz', f'{a.panel}{t}.npz'))
            QE[t] = dict(zip(d['molecule_id'].astype(str), d['z'].astype(np.float64)))
        ids = set.intersection(*[set(v) for v in QE.values()])
        assert all(len(v) == len(ids) for v in QE.values()), '版で qz のある分子が違う'
        QZ = {m: {t: QE[t][m] for t in ens} for m in ids}
    else:
        d = np.load(os.path.join(MAIN, 'processed/p099/qz', f'{a.panel}{a.tag}.npz'))
        QZ = dict(zip(d['molecule_id'].astype(str), d['z'].astype(np.float64)))
    groups = list(te.groupby('molecule_id', sort=False))
    if a.max:
        groups = groups[:a.max]
    tasks, extra = [], {}
    if iso_tags:
        groups = [(m, g) for m, g in groups if zlib.crc32(str(m).encode()) % 2 == 1]
    for mid, sub in groups:          # p096_rmeter と同じ spectrum の作り方・target
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        z = pc.molecule_logits(bank, spectra[:16])
        if z is None:
            continue
        z = np.asarray(z, np.float32)
        tol = target * 10e-6
        lo = np.searchsorted(pmass, target - tol, 'left'); hi = np.searchsorted(pmass, target + tol, 'right')
        if hi <= lo:
            tol = target * 30e-6
            lo = np.searchsorted(pmass, target - tol, 'left'); hi = np.searchsorted(pmass, target + tol, 'right')
        F = np.unpackbits(np.asarray(pfp[lo:hi]), axis=1)[:, :nbits].astype(np.float64) if hi > lo else None
        extra[str(mid)] = dict(target=target, best_pool_fz=float((F @ z.astype(np.float64)).max()) if F is not None else float('nan'))
        if iso_tags:
            tasks.append((str(mid), target, z, truth[str(mid)], {t: QZS[t].get(str(mid)) for t in iso_tags}))
        else:
            tasks.append((str(mid), target, z, truth[str(mid)], QZ.get(str(mid))))
    del bank
    torch.cuda.empty_cache()
    assert tasks, '分子 0'
    print(f'[p099 frame] {a.panel} logits {len(tasks)} 分子 / msa あり {sum(t[4] is not None for t in tasks)} {time.time()-T0:.0f}s', flush=True)
    import multiprocessing as mp
    res = {}
    if iso_tags:
        heads = {t: os.path.join(MAIN, f'processed/p099/qz/mol_head{t}.npz') for t in iso_tags}
        with mp.get_context('fork').Pool(nw, initializer=init_iso, initargs=(R96.PCDIR, os.path.join(R96.POOL, 'fp_bits.npy'),
                                                                             os.path.join(R96.POOL, 'pool_meta.parquet'), R96.V3CODE, heads, hgroups)) as P:
            for k, (mid, r) in enumerate(P.imap_unordered(probe_iso, tasks, chunksize=1)):
                res[mid] = r
                if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                    print(f'  iso {k+1}/{len(tasks)} {time.time()-T0:.0f}s', flush=True)
        os.makedirs(OUT, exist_ok=True)
        assert any(r.get('iso') for r in res.values()), 'iso が 1 分子も無い'
        json.dump(dict(tags=iso_tags, groups=hgroups, mol=res), open(os.path.join(OUT, f'iso_{a.panel}{a.out_tag}.json'), 'w'))
        print('[p099 iso] done', len(res), flush=True)
        return
    with mp.get_context('fork').Pool(nw, initializer=init, initargs=(R96.PCDIR, os.path.join(R96.POOL, 'fp_bits.npy'),
                                                                     os.path.join(R96.POOL, 'pool_meta.parquet'), R96.V3CODE,
                                                                     {t: os.path.join(MAIN, f'processed/p099/qz/mol_head{t}.npz') for t in a.ens.split(',')}
                                                                     if a.ens else os.path.join(MAIN, f'processed/p099/qz/mol_head{a.tag}.npz'))) as P:
        for k, (mid, r) in enumerate(P.imap_unordered(probe, tasks, chunksize=1)):
            for w in r['arms']:
                r['arms'][w]['best_pool_fz'] = extra[mid]['best_pool_fz']
            r['target'] = extra[mid]['target']
            res[mid] = r
            if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                print(f'  frame {k+1}/{len(tasks)} {time.time()-T0:.0f}s', flush=True)
    # identity: w = 0 の枠 = 保存物 (p096_rmeter の AB と同じ照合)
    bad = [m for m in res if res[m]['arms'].get('0.0', {}).get('pc', []) != (ref.get(m) or {}).get('pc', [])]
    moved = {str(w): sum(res[m]['arms'].get(str(w), {}).get('pc') != res[m]['arms'].get('0.0', {}).get('pc') for m in res) for w in W}
    meta = dict(panel=a.panel, n=len(res), n_msa=sum(r['has_msa'] for r in res.values()), list_mismatch_w0=len(bad), examples=bad[:10],
                moved_vs_w0=moved, secs=round(time.time() - T0, 1), workers=nw, W=list(W), iso_cap=R96.ISO_CAP)
    os.makedirs(OUT, exist_ok=True)
    tag = a.panel + a.tag + a.out_tag + (f'_max{a.max}' if a.max else '')
    json.dump(dict(meta=meta, mol=res), open(os.path.join(OUT, f'{tag}.json'), 'w'))
    print('[p099 frame]', json.dumps(meta), flush=True)
    assert not bad, f'w = 0 の枠が保存物と {len(bad)} 分子で違う: {bad[:5]}'
    assert moved['0.5'] > 0, 'w 0.5 で枠が 1 分子も動かない (配線切れと区別できない)'


if __name__ == '__main__':
    main()
