"""PROP-096 段 0-c: R (窓の順位と窓での検索の物差し)。scripts/p095_pcdiag.py を腕と panel について一般化したもの (式は同じ)。

腕 (z、分子ごと):
  A・B・AB・F1・F3 = Ahmed v3 の ModelBank (p095 と同じ。E180・MB116 では AB・F3・F1 が p095-g0 を再現することを identity に)
  Q_s7・Q_s17 = 自前 FPNet Q の seed ごと (scripts/p096_qlogits.py の npz)、Q = 2 seed の平均
  ABQ = 0.5·z_AB + 0.5·c·z_Q (c は E180 でラベルを見ずに固定した尺度の揃え、`p096-prereg0`、--c で渡す)
panel: E180 400・1,172・MB116 (data/processed/p033/panels) と J-np・J-e180・J-alt・H (data/processed/p096/panels、scripts/p096_panels.py)。
J・H の層の pool (設計レビュー 2 巡目 B5): v2-pool から、train だけに由来する J・H の正解の行 (drop_keys.parquet) を除いた pool で
「pool の key の除外」と best_pool_fz を計算する (COCONUT にもある行は残す = 自然被覆)。E180・MB116 は本線と同じ pool のまま。
窓ごとに式の数 (n_formulas、設計レビュー R3) も数える。key の照合と層の集計は scripts/p096_rmeter_score.py (.venv)。
出力: data/processed/p096/r0/<panel>.json (git 外)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
         .venv_fwd/bin/python scripts/p096_rmeter.py --panel e180_400 --c <c> [--max 8]
"""
import argparse, json, os, sys, time, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
V3MOD = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models')
FULL1 = os.path.join(A, 'casmi26-p071-assets/casmi26-fpnet-full1/fpnet_full1.pt')
POOL = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool')
# PROP-103 段 2 (P1): P096_POOL で窓の pool (fp_bits・pool_meta・pool_fp) を替える (自前の pool_v1)。替えたときは AB の保存物との identity を外し、
# J・H の drop は替えた pool の key との共通だけにする (E180・MB116 は drop 空)
POOL_OVERRIDE = os.environ.get('P096_POOL')
if POOL_OVERRIDE:
    POOL = os.path.realpath(POOL_OVERRIDE)
    assert all(os.path.exists(os.path.join(POOL, f)) for f in ('fp_bits.npy', 'pool_meta.parquet', 'pool_fp.npy')), POOL
PCDIR = os.path.join(A, 'casmi26-p026-pctier')
# PROP-103 段 1 (O1): P096_PCDIR で枠の PubChem の store を替える (自前の pubchem_idx)。替えたときは AB の保存物との identity を外す
PCDIR_OVERRIDE = os.environ.get('P096_PCDIR')
if PCDIR_OVERRIDE:
    PCDIR = os.path.realpath(PCDIR_OVERRIDE)
    assert all(os.path.exists(os.path.join(PCDIR, f)) for f in ('pc_mass.npy', 'pc_off.npy', 'pc_smiles.npy')), PCDIR
POPDIR = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior')
PROBE = os.path.join(ROOT, 'data/processed/p044/g0/k25')          # b421 の probe_core2 v17 (p076_pcdiag と同じ)
PANELS = {'mb116': 'data/processed/p042/local/mb116', 'e180_400': 'data/processed/p042/local/e180_400_ref',
          'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref', 'j_np': None, 'j_e180': None, 'j_alt': None, 'h': None}
PDIR = {p: ('data/processed/p033/panels/' + p if p in ('mb116', 'e180_400', 'e180_rest1172') else 'data/processed/p096/panels/' + p)
        for p in PANELS}
OUT = os.path.join(ROOT, 'data/processed/p096/r0')
QZ = os.path.join(ROOT, 'data/processed/p096/qz')
ARMS = ('A', 'B', 'AB', 'F1', 'F3', 'Q_s7', 'Q_s17', 'Q', 'ABQ')
ISO_CAP = 20000

os.environ.setdefault('CASMI_POP_DIR', POPDIR)
os.environ.setdefault('CASMI_POP_LAM', '0.25')
os.environ.setdefault('CASMI_POP_UNION', '200')
assert (os.environ['CASMI_POP_LAM'], os.environ['CASMI_POP_UNION']) == ('0.25', '200'), '本線と同じ知名度の設定で回す'
sys.path.insert(0, V3CODE); sys.path.insert(0, PROBE)
import probe_core2 as pc  # noqa: E402

_W = pc._W


def _skel(m):
    from rdkit import Chem
    from rdkit.Chem import rdMolHash
    try:
        m = Chem.Mol(m)
        Chem.RemoveStereochemistry(m)
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return None


def probe_multi(task):
    mid, target, zs, truth_smi = task
    t0 = time.time()
    chem = _W['chem']; Chem = _W['Chem']; gen = _W['ecfp4']
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    PC_N1, K = pc.PC_N1, pc.K
    _POP_LAM, _POP_UNION = pc._POP_LAM, pc._POP_UNION
    bits = _W['bits']
    tm = Chem.MolFromSmiles(truth_smi)
    assert tm is not None, mid
    tsk = _skel(tm); tform = CalcMolFormula(tm)
    tfp = chem.raw_fingerprint(truth_smi)
    assert tfp is not None, mid
    tfp = tfp[bits].astype(np.float32)
    tol = float(target) * pc.PPM * 1e-6
    a0 = int(np.searchsorted(_W['mass'], float(target) - tol, 'left'))
    smis = pc._window(float(target))
    n = len(smis)
    res = dict(n_window=n, truth_formula=tform, arms={})
    if n == 0:
        res['secs'] = time.time() - t0
        return mid, res
    raw_e = _W['raw_e']
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    rec, iso_rows, forms = {}, [], set()
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
        sk = _skel(m)
        fm = CalcMolFormula(m)
        forms.add(fm)
        if sk == tsk:
            rec[i] = s
        elif fm == tform:
            iso_rows.append(i)
    res['n_ok'] = int(ok.sum()); res['n_skel'] = len(rec); res['n_iso'] = len(iso_rows); res['n_formulas'] = len(forms)
    use_pop = ('ls' in _W) and _POP_LAM > 0
    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) if use_pop else np.zeros(n, np.float32)
    popi = None
    if use_pop and _POP_UNION > 0 and ok.any():
        pp = np.where(ok, pop, -np.inf); ku = min(_POP_UNION, int(ok.sum()))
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
    # iso 順位 (腕ごとの f·z を同じ行で)
    rng = np.random.default_rng(zlib.crc32(mid.encode()))
    iso_sub = iso_rows if len(iso_rows) <= ISO_CAP else sorted(rng.choice(iso_rows, ISO_CAP, replace=False).tolist())
    if os.environ.get('P096_NO_ISO'):   # 段 2 の枠の作り直しだけ (iso を数えない)
        iso_sub = []
    iso_scale = len(iso_rows) / max(1, len(iso_sub))
    iso_fz = {a: [] for a in zs}
    for i in iso_sub:
        fp = getfp(i) if i in fpc else chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        if i not in fpc:
            fp = fp[bits]
        v = fp.astype(np.float32)
        for a, z in zs.items():
            iso_fz[a].append(float(v @ z))
    for a, z in zs.items():
        out_a = {}
        tfz = float(tfp @ z)
        f = np.asarray(iso_fz[a])
        out_a.update(truth_fz=tfz, iso_rank=1.0 + float((f > tfz).sum()) * iso_scale, iso_ties=int((f == tfz).sum()),
                     iso_n=len(iso_rows), iso_sub=len(iso_sub) != len(iso_rows))
        # 段 1 (本線と同じ)
        z_e = z[_W['sel_e']].astype(np.float32)
        sc1 = E @ z_e
        sc1[~ok] = -np.inf
        n1 = min(PC_N1, int(ok.sum()))
        out_a['n_pass1'] = n1
        if n1 == 0:
            res['arms'][a] = out_a; continue
        top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
        in5000 = set(int(i) for i in top1)
        if popi is not None:
            top1 = np.union1d(top1, popi)
        fz, idx = [], []
        for i in top1:
            fp = getfp(int(i))
            if fp is None:
                continue
            fz.append(float(fp.astype(np.float32) @ z)); idx.append(int(i))
        out_a['n_pass2'] = len(idx)
        if not idx:
            res['arms'][a] = out_a; continue
        fz = np.asarray(fz, np.float64); idx = np.asarray(idx)
        fz_top = None
        for j in np.argsort(-fz, kind='stable'):
            k = key(int(idx[j]))
            if k is not None and k not in _W['pool_keys']:
                fz_top = float(fz[j]); break
        zf = (fz - fz.mean()) / (fz.std() + 1e-9)
        sc = zf + _POP_LAM * pop[idx]
        order = np.argsort(-sc, kind='stable')
        out, out_k, out_p, out_sc, seen = [], [], [], [], set()
        for j in order:
            k = key(int(idx[j]))
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in _W['pool_keys']:
                continue
            out.append(smis[idx[j]]); out_k.append(k); out_p.append(float(pop[idx[j]])); out_sc.append(float(sc[j]))
            if len(out) >= K:
                break
        fzr = {int(idx[j]): r for r, j in enumerate(np.argsort(-fz, kind='stable'), 1)}
        out_a.update(pc=out, pc_keys=out_k, pc_fz=out_sc, fz_top=fz_top, S=float(out_sc[0]) if out_sc else 0.0,   # pc_fz: 段 2 の全段の再生用
                     top_pop=float(out_p[0]) if out_p else 0.0,
                     skel={str(i): dict(in5000=i in in5000, in_pass2=i in fzr, fz_rank=fzr.get(i)) for i in rec})
        res['arms'][a] = out_a
    res['skel_smiles'] = {str(i): s for i, s in rec.items()}
    res['secs'] = time.time() - t0
    return mid, res


def init_worker2(pc_dir, bits_path, pool_meta_path, code_dir, drop):
    pc.init_worker(pc_dir, bits_path, pool_meta_path, code_dir)
    n0 = len(_W['pool_keys'])
    _W['pool_keys'] = _W['pool_keys'] - set(drop)
    assert n0 - len(_W['pool_keys']) == len(drop), (n0 - len(_W['pool_keys']), len(drop))  # drop は全部 v2-pool の key (p096_panels)


def _auc(y, s):
    y = y.astype(bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = np.empty(len(s)); r[np.argsort(s, kind='stable')] = np.arange(1, len(s) + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _tc_sp(y, z):
    p = 1.0 / (1.0 + np.exp(-np.clip(z.astype(np.float64), -30, 30)))
    k = int(round(p.sum()))
    if k == 0:
        return 0.0
    top = np.zeros(len(z), bool); top[np.argsort(-z, kind='stable')[:k]] = True
    yb = y.astype(bool); inter = int((top & yb).sum())
    return inter / (k + int(yb.sum()) - inter)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True, choices=list(PANELS))
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--c', type=float, required=True, help='ABQ の尺度の揃え (p096-prereg0 の固定値)')
    ap.add_argument('--qtags', default='q_s7,q_s17')
    ap.add_argument('--arms', default='', help='段 2: 腕を絞る (例 AB,ABQ)。空なら全部')
    ap.add_argument('--out', default='', help='段 2: 出力先 (data/processed/p096/<out>)。空なら r0')
    ap.add_argument('--c-only', action='store_true',
                    help='段 0-d: 窓の採点をせず、分子ごとの SD(z_AB)/SD(z_Q) だけを data/processed/p096/r0/c_<panel>.json に (ラベルを見ない)')
    a = ap.parse_args()
    assert np.isfinite(a.c) and a.c > 0, a.c
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import torch
    from casmi import fpnet, chem
    assert torch.cuda.is_available(), 'GPU が見えない (CUDA_VISIBLE_DEVICES=<空き>)'
    T0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    pA, pB = os.path.join(V3MOD, 'fpnet_0.pt'), os.path.join(V3MOD, 'fpnet_1.pt')
    banks = dict(A=fpnet.ModelBank([pA], device='cuda'), B=fpnet.ModelBank([pB], device='cuda'),
                 AB=fpnet.ModelBank([pA, pB], device='cuda'), F1=fpnet.ModelBank([FULL1], device='cuda'),
                 F3=fpnet.ModelBank([pA, pB, FULL1], device='cuda'))
    assert all(b.nbits == 10226 for b in banks.values())
    bits = np.load(os.path.join(POOL, 'fp_bits.npy')); nbits = len(bits)
    pm = pd.read_parquet(os.path.join(POOL, 'pool_meta.parquet'), columns=['mass', 'key'])
    pmass = pm.mass.values.astype(np.float64)
    pfp = np.load(os.path.join(POOL, 'pool_fp.npy'), mmap_mode='r')
    drop = []
    if PANELS[a.panel] is None:     # J・H の層 (B5): train だけに由来する正解の行を pool から除く
        dk = pd.read_parquet(os.path.join(ROOT, 'data/processed/p096/panels/drop_keys.parquet'))
        drop = sorted(set(dk.key[dk.panel == a.panel]))
        if POOL_OVERRIDE:
            drop = sorted(set(drop) & set(pm.key))
    dmask = pm.key.isin(set(drop)).values
    te = pd.read_parquet(os.path.join(ROOT, PDIR[a.panel], 'test.parquet'))
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tdir = {'mb116': 'data/processed/p033/panels/mb116', 'e180_400': 'data/processed/p033/panels/e180_all1572',
            'e180_rest1172': 'data/processed/p033/panels/e180_all1572'}.get(a.panel, PDIR[a.panel])
    truth = pd.read_parquet(os.path.join(ROOT, tdir, 'truth.parquet'))
    truth = dict(zip(truth.molecule_id.astype(str), truth.smiles))
    ref = json.load(open(os.path.join(ROOT, PANELS[a.panel], 'kroot/kaggle/working/pc_lists.json'))) if (PANELS[a.panel] and not PCDIR_OVERRIDE and not POOL_OVERRIDE) else {}
    qz = {}
    for t in a.qtags.split(','):
        d = np.load(os.path.join(QZ, f'{a.panel}_{t}.npz'))
        qz[t] = dict(zip(d['molecule_id'].astype(str), d['z']))
    print(f'[p096 r0] {a.panel} pool から除く key {len(drop)} (行 {int(dmask.sum())}) / Q の tag {list(qz)}', flush=True)
    groups = list(te.groupby('molecule_id', sort=False))
    if a.max:
        groups = groups[:a.max]
    tasks, extra, lin, skipped_q = [], {}, [], []
    for mid, sub in groups:          # pc_runner と同じ spectrum の作り方・target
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
        zs = {k: pc.molecule_logits(b, spectra[:16]) for k, b in banks.items()}
        if any(v is None for v in zs.values()):
            continue
        qq = [qz[t].get(str(mid)) for t in qz]
        if any(v is None or not np.abs(v).sum() > 0 for v in qq):
            skipped_q.append(str(mid)); continue
        zs['Q_s7'], zs['Q_s17'] = qq[0].astype(np.float32), qq[1].astype(np.float32)
        zs['Q'] = (0.5 * (zs['Q_s7'] + zs['Q_s17'])).astype(np.float32)
        zs['ABQ'] = (0.5 * zs['AB'] + 0.5 * a.c * zs['Q']).astype(np.float32)
        if a.arms:
            zs = {k: zs[k] for k in a.arms.split(',')}
        assert all(np.isfinite(v).all() and np.abs(v).sum() > 0 for v in zs.values()), mid
        lin.append(max(float(np.abs(zs['F3'] - (zs['A'] + zs['B'] + zs['F1']) / 3).max()),
                       float(np.abs(zs['AB'] - (zs['A'] + zs['B']) / 2).max())) if 'F3' in zs else 0.0)
        tol = target * 10e-6
        lo = np.searchsorted(pmass, target - tol, 'left'); hi = np.searchsorted(pmass, target + tol, 'right')
        if hi <= lo:
            tol = target * 30e-6
            lo = np.searchsorted(pmass, target - tol, 'left'); hi = np.searchsorted(pmass, target + tol, 'right')
        keep = ~dmask[lo:hi]
        F = np.unpackbits(np.asarray(pfp[lo:hi])[keep], axis=1)[:, :nbits].astype(np.float64) if (hi > lo and keep.any()) else None
        tsmi = truth[str(mid)]
        tfp = chem.raw_fingerprint(tsmi)
        assert tfp is not None, mid
        y = tfp[bits]
        ex = dict(target=target, has_mh=bool((sub.adduct == '[M+H]+').any()), arms={})
        for k, z in zs.items():
            ex['arms'][k] = dict(best_pool_fz=float((F @ z.astype(np.float64)).max()) if F is not None else float('nan'),
                                 auc=_auc(y, z), tc_sp=_tc_sp(y, z), z_sd=float(np.std(z)))
        extra[str(mid)] = ex
        tasks.append((str(mid), target, zs, tsmi))
    if a.c_only:   # 段 0-d: ラベルを見ない尺度の比 (auc・tc は extra にあるが、ここでは z の SD だけを書き出す)
        os.makedirs(OUT, exist_ok=True)
        rat = {m: float(np.std(z['AB']) / np.std(z['Q'])) for m, _, z, _ in tasks}
        sds = {k: float(np.median([float(np.std(z[k])) for _, _, z, _ in tasks])) for k in ('A', 'B', 'AB', 'F1', 'Q_s7', 'Q_s17', 'Q')}
        json.dump(dict(panel=a.panel, n=len(rat), ratio=rat, sd_median=sds), open(os.path.join(OUT, f'c_{a.panel}.json'), 'w'))
        print(f'[p096 c] {a.panel} n {len(rat)} SD(AB)/SD(Q) の中央値 {np.median(list(rat.values())):.4f} sd {sds}', flush=True)
        return
    del banks
    torch.cuda.empty_cache()
    assert tasks, '分子 0'
    print(f'[p096 r0] {a.panel} logits {len(tasks)} 分子 (Q の z が無い・全ゼロで除いた {len(skipped_q)}) {time.time()-T0:.0f}s lin_err_max {max(lin):.2e}', flush=True)
    assert len(skipped_q) <= max(3, 0.01 * len(groups)), skipped_q[:10]
    assert max(lin) <= 1e-4, max(lin)
    import multiprocessing as mp
    res = {}
    with mp.get_context('fork').Pool(nw, initializer=init_worker2, initargs=(PCDIR, os.path.join(POOL, 'fp_bits.npy'),
                                                                               os.path.join(POOL, 'pool_meta.parquet'), V3CODE, drop)) as P:
        for k, (mid, r) in enumerate(P.imap_unordered(probe_multi, tasks, chunksize=1)):
            for arm, v in extra[mid]['arms'].items():
                r['arms'].setdefault(arm, {}).update(v)
            r.update(target=extra[mid]['target'], has_mh=extra[mid]['has_mh'])
            res[mid] = r
            if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                print(f'  r0 {k+1}/{len(tasks)} {time.time()-T0:.0f}s', flush=True)
    # identity: AB = 保存物
    bad_list = [m for m in res if res[m]['arms']['AB'].get('pc', []) != (ref.get(m) or {}).get('pc', [])] if ref else []
    bad_rel = []
    for m in (res if ref else []):
        r0 = ref.get(m) or {}
        ab = res[m]['arms']['AB']
        if r0.get('fz_top') is not None and ab.get('fz_top') is not None:
            if abs(ab['fz_top'] - r0['fz_top']) > 1e-3 or abs(ab['best_pool_fz'] - r0['best_pool_fz']) > 1e-3:
                bad_rel.append(m)
        elif (r0.get('fz_top') is None) != (ab.get('fz_top') is None):
            bad_rel.append(m)
    meta = dict(panel=a.panel, n=len(res), n_ref=len(ref), list_mismatch_AB=len(bad_list), list_mismatch_examples=bad_list[:10],
                rel_mismatch_AB=len(bad_rel), rel_mismatch_examples=bad_rel[:10], lin_err_max=max(lin),
                secs=round(time.time() - T0, 1), workers=nw, arms=list(ARMS), iso_cap=ISO_CAP, c=a.c, qtags=list(qz),
                n_drop_keys=len(drop), n_drop_rows=int(dmask.sum()), skipped_q=skipped_q, identity_checked=bool(ref),
                pcdir=PCDIR, pop_dir=os.environ.get('CASMI_POP_DIR'), pool=POOL,
                no_task=sorted(set(str(m) for m, _ in groups) - set(res)))
    OUTD = os.path.join(ROOT, 'data/processed/p096', a.out) if a.out else OUT
    os.makedirs(OUTD, exist_ok=True)
    tag = a.panel + (f'_max{a.max}' if a.max else '')
    json.dump(dict(meta=meta, mol=res), open(os.path.join(OUTD, f'{tag}.json'), 'w'))
    print('[p096 r0]', json.dumps(meta)[:2000], flush=True)
    assert len(res) == len(tasks) > 0
    assert not bad_list, f'AB の枠が保存物と {len(bad_list)} 分子で違う: {bad_list[:5]}'
    assert not bad_rel, f'AB の rel が保存物と {len(bad_rel)} 分子で違う: {bad_rel[:5]}'


if __name__ == '__main__':
    main()
