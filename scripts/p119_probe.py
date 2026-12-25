"""PROP-119 段 1a: v5 の PC の probe (pc_runner → probe_core2.probe_one、v17 の知名度つき) を保存の z (p096_qz.npz) で再実行し、
pass 2 の深い候補 (A の集合の PubChem だけの候補) の SMILES・S (pc_fz の値)・知名度・生の f·z を得る (.venv_fwd、rdkit 2025.3.6 = v5 の run と同じ)。

lane ごとの入力 = その lane の run の kroot (p114_spec.spec の kw): probe_core2.py (v17 の patch つき、run が書いたもの)・p096_qz.npz・
  input/casmi26-p103-pctier (PubChem の索引)・casmi26-v2-pool (pool の key)・casmi26-pubchem-popularity-prior・casmi26-v3-models/code (chem)。
分子ごと (pc_runner と同じ target = 中性質量の中央値、spectrum の先頭 16 行):
  (1) v5 の list の再現: pass 2 を S = z(fz) + 0.25 pop の順に下り、key の重複と pool を飛ばして 50 本 (先頭 25 本 = v5 の pc_lists の
      pc・pc_fz・pc_keys、S・top_pop・fz_top も同じ式) → H3 (a)
  (2) 深い候補: 生の f·z の順に下り key を計算 (p116_r0 の KEY_CAP と同じ 1,000 個の異なる key まで)、A の集合 (`p118-aout` の
      A_a_inB ∩ from_pc ∩ ¬f_pool) の key の entry を集める。同じ key の entry が複数なら S の最大の entry
  key = 窓の外 (cap の外) で見つからない集合の key は missing に数える (止めない、H6 に記録)
出力: data/processed/p119/pc_deep/<lane>.json (git 外)
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p119_probe.py --lanes e180_400 [--max 10 --tag smoke]
"""
import argparse, importlib.util, json, os, sys, time

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402

OUT = os.path.join(SP.PR, 'p119/pc_deep')
KEY_CAP = 1000   # p116_r0 と同じ (A の窓の PC の候補は fz の順の 1,000 個の異なる key の中)
K_U = 50
POP_LAM, POP_UNION = 0.25, 200   # NB cell 1 (v17) と同じ
pc = None


def lane_paths(name):
    sp = SP.spec(name)
    kw = sp['kw']
    kr = os.path.dirname(kw)
    a = os.path.join(kr, 'input/casmi26-p103-assets')
    P = dict(kw=kw, comp=sp['comp'], core=os.path.join(kw, 'probe_core2.py'), qz=os.path.join(kw, 'p096_qz.npz'),
             pcdir=os.path.join(kr, 'input/casmi26-p103-pctier'), pool=os.path.join(a, 'casmi26-v2-pool'),
             pop=os.path.join(a, 'casmi26-pubchem-popularity-prior'), v3code=os.path.join(a, 'casmi26-v3-models/code'))
    for k, p in P.items():
        assert os.path.exists(p), (name, k, p)
    return P


def load_core(P):
    global pc
    os.environ['CASMI_POP_DIR'] = P['pop']; os.environ['CASMI_POP_LAM'] = str(POP_LAM); os.environ['CASMI_POP_UNION'] = str(POP_UNION)
    sys.path.insert(0, P['v3code'])
    spec = importlib.util.spec_from_file_location('probe_core2_p119', P['core'])
    pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
    assert 'v17 patch' in open(P['core']).read() and pc.PC_N1 == 5000 and pc.PPM == 10.0
    return pc


def probe_deep(task):
    """task = (mid, target, z, target_keys)。v17 の probe_one と同じ pass 2・S を作り、(1) S の順の 50 本 (2) 深い候補 を返す"""
    mid, target, z, tkeys = task
    W = pc._W
    t0 = time.time()
    chem = W['chem']; Chem = W['Chem']; gen = W['ecfp4']
    tol = float(target) * pc.PPM * 1e-6
    a0 = int(np.searchsorted(W['mass'], float(target) - tol, 'left'))
    smis = pc._window(float(target))
    n = len(smis)
    res = dict(molecule_id=mid, n_window=n, n_pass2=0, n_keyed=0, n_target=len(tkeys))
    if n == 0:
        res.update(v5=dict(pc=[], pc_fz=[], pc_keys=[], pc_pop=[], S=0.0, top_pop=0.0, fz_top=None), pc50_keys=[], deep={}, missing=sorted(tkeys))
        return res
    raw_e = W['raw_e']; z_e = z[W['sel_e']].astype(np.float32)
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(pc.PC_N1, int(ok.sum()))
    if n1 == 0:
        res.update(v5=dict(pc=[], pc_fz=[], pc_keys=[], pc_pop=[], S=0.0, top_pop=0.0, fz_top=None), pc50_keys=[], deep={}, missing=sorted(tkeys))
        return res
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    pop = np.asarray(W['ls'][a0:a0 + n], np.float32) + np.asarray(W['lp'][a0:a0 + n], np.float32)
    pp = np.where(ok, pop, -np.inf); ku = min(POP_UNION, int(ok.sum()))
    top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    bits = W['bits']
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))
    res['n_pass2'] = len(idx)
    if not idx:
        res.update(v5=dict(pc=[], pc_fz=[], pc_keys=[], pc_pop=[], S=0.0, top_pop=0.0, fz_top=None), pc50_keys=[], deep={}, missing=sorted(tkeys))
        return res
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)
    keyc = {}

    def key(j):
        if j not in keyc:
            keyc[j] = chem.score_key(smis[idx[j]])
        return keyc[j]
    pool = W['pool_keys']
    fz_top = None
    for j in np.argsort(-fz, kind='stable'):
        k = key(j)
        if k is not None and k not in pool:
            fz_top = float(fz[j]); break
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    sc = zf + POP_LAM * pop[idx]
    # (1) S の順の 50 本 (v17 probe_one と同じ歩き方、K だけ 50)
    out, out_s, out_k, out_p, seen = [], [], [], [], set()
    for j in np.argsort(-sc, kind='stable'):
        k = key(j)
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in pool:
            continue
        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]]))
        if len(out) >= K_U:
            break
    v5 = dict(pc=out[:25], pc_fz=out_s[:25], pc_keys=out_k[:25], pc_pop=out_p[:25], S=float(out_s[0]) if out_s else 0.0,
              top_pop=float(out_p[0]) if out_p else 0.0, fz_top=fz_top)
    # (2) 深い候補: 生の f·z の順に KEY_CAP 個の異なる key まで
    best, kseen = {}, set()
    for j in np.argsort(-fz, kind='stable'):
        if len(kseen) >= KEY_CAP:
            break
        k = key(int(j))
        if k is None:
            continue
        kseen.add(k)
        if k in tkeys and k not in pool:
            if k not in best or sc[j] > best[k][1]:
                best[k] = (smis[idx[j]], float(sc[j]), float(pop[idx[j]]), float(fz[j]))
    for s_, v_, k_, p_ in zip(out, out_s, out_k, out_p):   # (1) で取った entry を優先 (v5 の list と同じ文字列)
        if k_ in tkeys:
            best[k_] = (s_, v_, p_, best[k_][3] if k_ in best else float('nan'))
    res['n_keyed'] = len(keyc)
    res.update(v5=v5, pc50_keys=out_k, deep={k: list(v) for k, v in best.items()}, missing=sorted(set(tkeys) - set(best)), secs=round(time.time() - t0, 2))
    return res


def run_lane(name, nw, maxm, tag):
    import multiprocessing as mp
    import pandas as pd
    P = lane_paths(name)
    load_core(P)
    from casmi import chem
    od = OUT
    os.makedirs(od, exist_ok=True)
    fo = os.path.join(od, f'{name}{"_" + tag if tag else ""}.json')
    assert not os.path.exists(fo), f'出力が既にある {fo}'
    te = pd.read_parquet(os.path.join(P['comp'], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    d = np.load(P['qz'])
    qz = dict(zip(d['molecule_id'].astype(str), d['z']))
    assert qz, f'{name}: qz が空'
    a = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{name}.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'from_pc', 'f_pool'])
    a['molecule_id'] = a.molecule_id.astype(str)
    T = a[a.A_a_inB & a.from_pc & ~a.f_pool].groupby('molecule_id').key.agg(lambda x: set(map(str, x))).to_dict()
    assert sum(map(len, T.values())) > 0, f'{name}: 集合の PC の key が 0 (配線)'
    tasks, n_noz = [], 0
    groups = list(te.groupby('molecule_id', sort=False))
    if maxm:
        groups = groups[:maxm]
    for mid, sub in groups:
        sub = sub.iloc[:16]   # pc_runner と同じ: target は全行の中央値、z は先頭 16 行 (保存の z)
        nms = te.loc[te.molecule_id == mid, 'nm'].values
        nms = nms[np.isfinite(nms)]
        if not len(nms):
            continue
        z = qz.get(mid)
        if z is None or not (np.isfinite(z).all() and np.abs(z).sum() > 0):
            n_noz += 1; continue
        tasks.append((mid, float(np.median(nms)), z.astype(np.float32), T.get(mid, set())))
    t0 = time.time()
    res = {}
    with mp.get_context('fork').Pool(nw, initializer=pc.init_worker, initargs=(P['pcdir'], os.path.join(P['pool'], 'fp_bits.npy'),
                                                                               os.path.join(P['pool'], 'pool_meta.parquet'), P['v3code'])) as pool:
        for k, r in enumerate(pool.imap_unordered(probe_deep, tasks, chunksize=1)):
            r['deep'] = r['deep']
            res[r['molecule_id']] = r
            if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                print(f'[p119 probe] {name} {k + 1}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    nt = sum(r['n_target'] for r in res.values()); nm = sum(len(r['missing']) for r in res.values())
    meta = dict(lane=name, n_tasks=len(tasks), n_noz=n_noz, n_target=nt, n_missing=nm, secs=round(time.time() - t0, 1),
                n_keyed=sum(r['n_keyed'] for r in res.values()))
    json.dump(dict(meta=meta, mol=res), open(fo, 'w'))
    print(f'[p119 probe] {name} DONE {json.dumps(meta)}', flush=True)


def main():
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    for name in a.lanes.split(','):
        run_lane(name, a.workers, a.max, a.tag)
    print('[p119 probe] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
