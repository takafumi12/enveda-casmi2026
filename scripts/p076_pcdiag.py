"""PROP-076 (info、記述): 攻めの PubChem 経路 (b421 の probe_core2 v17 = 本線 p071 と同じ) の段の中間を、正解について記録する。

保存物 (pc_lists.json) には上位 25 本しか無く、質量窓・段 1 (ECFP4 の部分 f.z の上位 5,000 本 + 知名度の上位 200 本)・段 2 (全 bit の f.z と
z(f.z) + 0.25·知名度) の中での正解の位置が無い。runner を 1 回回し直し、採点経路と同じ計算 (probe_core2 の v17 の probe_one を逐語で写し、
記録だけ足す) で次を残す:
  - 窓の行数・段 1 の通過数・段 2 の行数
  - 正解と重原子の骨格 (stereo を除いた rdMolHash ElementGraph = 元素つきの無向グラフ、結合次数・電荷・H を捨てる) が同じ窓の行 (= 公式 key が
    正解と一致しうる行の上位集合。tautomer と stereo は骨格を変えない) について: 段 1 の順位・段 1 の通過 (5,000 本 / 知名度 200 本)・
    段 2 の sc 順位 (z(f.z) + 0.25·pop)・list の位置 (pool の外の key の重複を除いた順位、sc 順位 ≤ 300 のときだけ数える)
  - 出力の list 25 本 (保存物の pc_lists.json との違いを数える。CPU の logits なので深い位置の同点の入れ替わりは残る → 25 本の段は保存物を正とする)
骨格の一致した行の公式 key の照合は scripts/p076_funnel.py --stage score (.venv、rdkit 2026.3.3) で行う。
FPNet の logits は GPU (保存物と同じ。CPU の logits は f.z が ~0.4 ずれて list の順が 48% の分子で入れ替わる)、段 1/段 2 の worker は CPU。
identity control = list 25 本の文字列が保存物と全分子で一致 (assert)。
出力: data/processed/p076/pcdiag_v3/<panel>.json (pcdiag_v2 = CPU の logits の版、pcdiag/ = 骨格に stereo が残るバグの版。どちらも使わない)
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p076_pcdiag.py --panel e180_400 [--max 20]
"""
import argparse, glob, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
V3MOD = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models')
POOL = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool')
PCDIR = os.path.join(A, 'casmi26-p026-pctier')
POPDIR = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior')
PROBE = os.path.join(ROOT, 'data/processed/p044/g0/k25')          # b421 の code 3 から取り出した runner / probe (p044 で prefix 一致を確認済み)
PANELS = {'mb116': 'data/processed/p042/local/mb116', 'e180_400': 'data/processed/p042/local/e180_400_ref',
          'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
OUT = os.path.join(ROOT, 'data/processed/p076/pcdiag_v3')   # v3 = GPU の logits (保存物と一致)。v2 = CPU の logits (list が 43% でずれる、使わない)、pcdiag/ = 骨格に stereo が残るバグの版 (無効)
LISTPOS_MAX_SC = 300

os.environ.setdefault('CASMI_POP_DIR', POPDIR)
os.environ.setdefault('CASMI_POP_LAM', '0.25')
os.environ.setdefault('CASMI_POP_UNION', '200')
assert (os.environ['CASMI_POP_LAM'], os.environ['CASMI_POP_UNION']) == ('0.25', '200'), '本線と同じ知名度の設定で回す'
sys.path.insert(0, V3CODE); sys.path.insert(0, PROBE)
import probe_core2 as pc  # noqa: E402

_W = pc._W


def _skel(m):
    """元素つきの無向グラフ。ElementGraph は stereo の印 ([C@H]) を残すので、写しで stereo を除いてから (PubChem の表は [CH] 表記)"""
    from rdkit import Chem
    from rdkit.Chem import rdMolHash
    try:
        m = Chem.Mol(m)
        Chem.RemoveStereochemistry(m)
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return None


def probe_diag(task):
    """probe_core2 の v17 の probe_one を逐語で写し、正解の骨格の行の記録を足したもの (list の作り方は変えない)。"""
    mid, target, z, truth_smi = task
    t0 = time.time()
    chem = _W['chem']; Chem = _W['Chem']; gen = _W['ecfp4']
    PPM, PC_N1, K = pc.PPM, pc.PC_N1, pc.K
    _POP_LAM, _POP_UNION = pc._POP_LAM, pc._POP_UNION
    tm = Chem.MolFromSmiles(truth_smi) if truth_smi else None
    tsk = _skel(tm) if tm is not None else None
    tol = float(target) * PPM * 1e-6
    a0 = int(np.searchsorted(_W['mass'], float(target) - tol, 'left'))
    smis = pc._window(float(target))
    n = len(smis)
    diag = dict(molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0, fz_top=None,
                truth_skel=tsk, n_skel=0)
    rec = {}
    if n == 0:
        diag['secs'] = time.time() - t0
        return mid, [], [], [], diag, rec
    raw_e = _W['raw_e']; z_e = z[_W['sel_e']].astype(np.float32)
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
        if tsk is not None and _skel(m) == tsk:              # [p076 記録] 正解と骨格が同じ行
            rec[i] = dict(smiles=s)
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(PC_N1, int(ok.sum()))
    diag['n_pass1'] = n1
    diag['n_ok'] = int(ok.sum())
    diag['n_skel'] = len(rec)
    if rec:                                                   # [p076 記録] 段 1 の順位 (ok の行の中、sc1 の降順、同点は index の小さい方を上)
        o1 = np.lexsort((np.arange(n), -sc1))
        r1 = np.empty(n, np.int64); r1[o1] = np.arange(1, n + 1)
        for i in rec:
            rec[i]['sc1_rank'] = int(r1[i])
    if n1 == 0:
        diag['secs'] = time.time() - t0
        return mid, [], [], [], diag, rec
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    in5000 = set(int(i) for i in top1)
    use_pop = ('ls' in _W) and _POP_LAM > 0
    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) if use_pop else np.zeros(n, np.float32)
    inpop = set()
    if use_pop and _POP_UNION > 0:
        pp = np.where(ok, pop, -np.inf); ku = min(_POP_UNION, int(ok.sum()))
        popi = np.argpartition(-pp, ku - 1)[:ku]
        inpop = set(int(i) for i in popi)
        top1 = np.union1d(top1, popi)
    for i in rec:
        rec[i]['in_pass1'] = i in in5000; rec[i]['in_pop200'] = i in inpop; rec[i]['pop'] = float(pop[i])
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
        return mid, [], [], [], diag, rec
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
    sc = zf + _POP_LAM * pop[idx]
    order = np.argsort(-sc, kind='stable')
    out, out_s, out_k, out_p, out_sc, seen = [], [], [], [], [], set()
    for j in order:
        k = key(j)
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in _W['pool_keys']:
            diag['n_in_pool'] += 1
            continue
        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]])); out_sc.append(float(sc[j]))
        if len(out) >= K:
            break
    diag['n_listed'] = len(out)
    diag['S'] = float(out_sc[0]) if out_sc else 0.0
    diag['top_pop'] = float(out_p[0]) if out_p else 0.0
    # [p076 記録] 段 2 の sc 順位と list の位置 (採点経路の後で数える。list は上で確定済み)
    if rec:
        pos_of_idx = {int(idx[j]): r for r, j in enumerate(order, 1)}
        jr = {int(idx[j]): int(j) for j in range(len(idx))}
        fzr = {int(idx[j]): r for r, j in enumerate(np.argsort(-fz, kind='stable'), 1)}
        for i in rec:
            rec[i]['in_pass2'] = i in pos_of_idx
            rec[i]['sc_rank'] = pos_of_idx.get(i)
            rec[i]['fz_rank'] = fzr.get(i)
            rec[i]['sk'] = None
            rec[i]['list_pos'] = None
            if i in pos_of_idx and pos_of_idx[i] <= LISTPOS_MAX_SC:
                ki = key(jr[i]); rec[i]['sk'] = ki
                seen2, p = set(), 0
                for j in order[:pos_of_idx[i]]:
                    k = key(j)
                    if k is None or k in seen2:
                        continue
                    seen2.add(k)
                    if k in _W['pool_keys']:
                        continue
                    p += 1
                    if int(idx[j]) == i or k == ki:
                        break
                rec[i]['list_pos'] = p if ki is not None and ki not in _W['pool_keys'] else None
                rec[i]['sk_in_pool'] = ki in _W['pool_keys'] if ki is not None else None
            elif i not in pos_of_idx:
                # [p076 記録] 段 1 で落ちた行の反実仮想: 段 2 に入っていたら sc は段 2 の集合の何位か (z は段 2 の集合の平均・SD のまま)
                fp = chem.raw_fingerprint(smis[i])
                if fp is not None:
                    scc = (float(fp[bits].astype(np.float32) @ z) - fz.mean()) / (fz.std() + 1e-9) + _POP_LAM * float(pop[i])
                    rec[i]['sc_rank_cf'] = 1 + int((sc > scc).sum())
    diag['secs'] = time.time() - t0
    return mid, out, out_s, out_k, diag, rec


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True, choices=list(PANELS))
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    a = ap.parse_args()
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import torch
    from casmi import fpnet, chem
    # 保存物 (p042 の pc_lists.json) は GPU (RTX 3090) の logits で作られた。CPU の logits は f.z が全分子でずれ (中央値 0.44)、
    # 近い同点が入れ替わる (e180_400 で 191 / 400 分子) → 既定は GPU (logits だけ、数分)。worker の段 1/段 2 は CPU
    assert a.device == 'cpu' or torch.cuda.is_available(), 'GPU が見えない (CUDA_VISIBLE_DEVICES=<空き>)'
    T0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    assert len(models) == 2, models
    bank = fpnet.ModelBank(models, device=a.device)
    te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', a.panel, 'test.parquet'))
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tdir = 'mb116' if a.panel == 'mb116' else 'e180_all1572'
    truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
    truth = dict(zip(truth.molecule_id.astype(str), truth.smiles))
    ref = json.load(open(os.path.join(ROOT, PANELS[a.panel], 'kroot/kaggle/working/pc_lists.json')))
    groups = list(te.groupby('molecule_id', sort=False))
    if a.max:
        groups = groups[:a.max]
    tasks, extra = [], {}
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
        z = pc.molecule_logits(bank, spectra[:16])
        if z is None:
            continue
        extra[str(mid)] = dict(target=target)
        tasks.append((str(mid), target, z, truth[str(mid)]))
    del bank
    torch.cuda.empty_cache() if a.device == 'cuda' else None
    print(f'[p076 pcdiag] {a.panel} logits {len(tasks)} 分子 {time.time()-T0:.0f}s', flush=True)
    import multiprocessing as mp
    res = {}
    with mp.get_context('fork').Pool(nw, initializer=pc.init_worker, initargs=(PCDIR, os.path.join(POOL, 'fp_bits.npy'),
                                                                                 os.path.join(POOL, 'pool_meta.parquet'), V3CODE)) as P:
        for k, (mid, smis, fzs, keys, d, rec) in enumerate(P.imap_unordered(probe_diag, tasks, chunksize=1)):
            res[mid] = dict(pc=smis, pc_keys=keys, S=d.get('S'), top_pop=d.get('top_pop'), fz_top=d.get('fz_top'), diag=d,
                            skel=[dict(i=int(i), **v) for i, v in sorted(rec.items())], **extra[mid])
            if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                print(f'  pcdiag {k+1}/{len(tasks)} {time.time()-T0:.0f}s', flush=True)
    # identity control: list 25 本の文字列が保存物 (本線の系譜の pc_lists.json) と同じ
    bad = [m for m in res if res[m]['pc'] != (ref.get(m) or {}).get('pc', [])]
    # CPU の logits は保存物 (GPU) と f.z が ~1 ずれ、近い同点が深い位置で入れ替わる (16 分子の試験で 6 分子、最初の違いは 7-20 位、集合は 5/6 で同じ)。
    # → 25 本の段は保存物を正とし、この runner は窓・段 1・段 2 の記録にだけ使う。違いの大きさを数えて残す (assert はしない)
    ov = {m: len(set(res[m]['pc']) & set((ref.get(m) or {}).get('pc', []))) for m in res}
    fd = {m: next((i + 1 for i, (x, y) in enumerate(zip(res[m]['pc'], ref[m]['pc'])) if x != y), None) for m in bad}
    meta = dict(panel=a.panel, n=len(res), n_ref=len(ref), list_mismatch=len(bad), list_mismatch_examples=bad[:10],
                set_mismatch=sum(set(res[m]['pc']) != set((ref.get(m) or {}).get('pc', [])) for m in res),
                overlap_hist={str(k): int(v) for k, v in zip(*np.unique(list(ov.values()), return_counts=True))},
                first_diff_hist={str(k): int(v) for k, v in zip(*np.unique([x for x in fd.values() if x], return_counts=True))},
                secs=round(time.time() - T0, 1), listpos_max_sc=LISTPOS_MAX_SC, workers=nw, no_task=sorted(set(str(m) for m, _ in groups) - set(res)),
                logits=a.device)
    os.makedirs(OUT, exist_ok=True)
    tag = a.panel + (f'_max{a.max}' if a.max else '')
    json.dump(dict(meta=meta, mol=res), open(os.path.join(OUT, f'{tag}.json'), 'w'))
    print('[p076 pcdiag]', json.dumps(meta), flush=True)
    assert len(res) == len(tasks) > 0, (len(res), len(tasks))
    assert a.device == 'cpu' or not bad, f'PubChem の list が保存物と {len(bad)} 分子で違う: {bad[:5]}'   # identity control (GPU の logits で全分子一致)


if __name__ == '__main__':
    main()
