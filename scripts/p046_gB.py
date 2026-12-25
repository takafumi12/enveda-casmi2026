"""PROP-046 g-B: 攻めの PubChem runner (b421 の code 3 = probe_core2・FPNet A+B) が E180 の [M+H]+ を持たない分子で正解を
上位に出せない理由を、runner の中間 (窓・pass-1・pass-2・list の位置・FP の質) で切り分ける。CPU のみ。

標本 (seed 46、E180 1,572 から adduct の組で層化): MH (どれかの spectrum が [M+H]+) 50 / H2O ([M-H2O+H]+ あり・MH 無し) 50 /
  NH4 ([M+NH4]+ あり・MH・H2O 無し) 50 / Na ([M+Na]+ あり・上の 3 つ無し) 全 41 / K ([M+K]+ だけ) 全 10。
分子ごとに z (FPNet A+B の logits、runner と同じ molecule_logits) を 3-4 通りで作り、同じ窓で正解の位置を数える:
  orig  = 注記のまま (runner と同じ)
  lbl   = adduct の注記だけ [M+H]+ に (precursor m/z はそのまま)
  shift = [M+H]+ に注記し、precursor m/z を target (中性質量) + 1.007276 に置く (peak はそのまま。中性損失の基準を [M+H]+ にそろえる)
  rev   = (MH だけ) [M+H]+ の spectrum を [M+NH4]+ と注記 (precursor はそのまま) — 注記への依存の逆向きの対照
数える量 (正解の行 = 窓の中で正解と同じ分子式かつ runner の chem.score_key が一致する行。複数なら最良):
  in_window / n_window / p1_rank (pass-1 = ECFP 部分の f.z の順位) / in_pass2 (pass-1 の上位 5,000 ∪ pop 上位 200) /
  fz_rank_full (全窓で全 bit の f.z の順位) / fz_pct (= fz_rank_full / n_window) / list_pos (runner と同じ walk の K = 100 の位置) /
  bit_auc (正解の bit と z の AUC = spectrum → FP の質、窓に依らない)
identity: orig の list_pos が PROP-044 の K = 100 の json (GPU の logits) の t_pc100 と一致する分子の割合 (p046-prereg: ≥ 90%)
出力: experiments/evidence/p046-gB/{per_molecule.parquet, gB_meta.json}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p046_gB.py
"""
import glob, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
V3MOD = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models')
POOL = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool')
PCDIR = os.path.join(A, 'casmi26-p026-pctier')
POPDIR = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior')
K100 = os.path.join(ROOT, 'data/processed/p044/g0/k100')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
E180 = ['e180_400', 'e180_rest1172']
OUT = os.path.join(ROOT, 'experiments/evidence/p046-gB')
NS = {'MH': 50, 'H2O': 50, 'NH4': 50, 'Na': None, 'K': None}
HPLUS = 1.007276
os.environ.setdefault('CASMI_POP_DIR', POPDIR)
os.environ.setdefault('CASMI_POP_LAM', '0.25')
os.environ.setdefault('CASMI_POP_UNION', '200')
sys.path.insert(0, V3CODE)
sys.path.insert(0, K100)


def group_of(adds):
    s = set(adds)
    if '[M+H]+' in s:
        return 'MH'
    if '[M-H2O+H]+' in s:
        return 'H2O'
    if '[M+NH4]+' in s:
        return 'NH4'
    if '[M+Na]+' in s:
        return 'Na'
    if s == {'[M+K]+'}:
        return 'K'
    return 'other'


def sample():
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet')) for p in E180], ignore_index=True)
    g = te.groupby('molecule_id').adduct.agg(lambda x: group_of(list(x)))
    rng = np.random.default_rng(46)
    pick = []
    ns_ = {'other': None} if os.environ.get('P46_EXTRA') == 'neg' else NS     # 追加 (10-12 司令): 負イオンだけの分子 (全 19)、出力は OUT/neg
    for grp, n in ns_.items():
        ids = sorted(g[g == grp].index)
        pick += ids if n is None or n >= len(ids) else sorted(rng.choice(ids, n, replace=False).tolist())
    return te[te.molecule_id.isin(pick)].copy(), g


def spectra_of(sub, variant, target):
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        ad, prec = r.adduct, float(r.precursor_mz)
        if variant in ('lbl', 'shift') and r.ionization_mode == 'positive':
            ad = '[M+H]+'
            if variant == 'shift':
                prec = target + HPLUS
        elif variant == 'rev' and r.adduct == '[M+H]+':
            ad = '[M+NH4]+'
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == 'positive' else -1, adduct=ad, prec=prec,
                        ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out[:16]


def _auc(score, y):
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank().values
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def work(task):
    import probe_core2 as pc
    W = pc._W
    chem = W['chem']; Chem = W['Chem']; gen = W['ecfp4']
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mid, target, tsmi, zs = task
    t0 = time.time()
    tkey = chem.score_key(tsmi)
    tm = Chem.MolFromSmiles(tsmi)
    tform = CalcMolFormula(tm)
    smis = pc._window(float(target))
    n = len(smis)
    tol = float(target) * pc.PPM * 1e-6
    a0 = int(np.searchsorted(W['mass'], float(target) - tol, 'left'))
    raw_e = W['raw_e']; bits = W['bits']
    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool); trow = []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
        if CalcMolFormula(m) == tform and chem.score_key(s) == tkey:
            trow.append(i)
    F = np.zeros((n, len(bits)), np.uint8); okf = np.zeros(n, bool)
    for i in np.where(ok)[0]:
        fp = chem.raw_fingerprint(smis[i])
        if fp is not None:
            F[i] = fp[bits]; okf[i] = True
    tfp = chem.raw_fingerprint(tsmi)
    ybits = tfp[bits] if tfp is not None else np.zeros(len(bits), np.uint8)
    pop = (np.asarray(W['ls'][a0:a0 + n], np.float32) + np.asarray(W['lp'][a0:a0 + n], np.float32))
    keyc = {}

    def key(i):
        if i not in keyc:
            keyc[i] = chem.score_key(smis[i])
        return keyc[i]
    rows = []
    for v, z in zs.items():
        r = dict(molecule_id=mid, variant=v, n_window=n, in_window=bool(trow), n_truth_rows=len(trow),
                 bit_auc=_auc(z.astype(np.float64), ybits))
        z_e = z[W['sel_e']].astype(np.float32)
        sc1 = E @ z_e; sc1[~ok] = -np.inf
        z32 = z.astype(np.float32)
        fz = np.concatenate([F[i:i + 4096].astype(np.float32) @ z32 for i in range(0, max(n, 1), 4096)])[:n]
        fz[~okf] = -np.inf
        n1 = min(pc.PC_N1, int(ok.sum()))
        top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
        pp = np.where(ok, pop, -np.inf); ku = min(int(os.environ['CASMI_POP_UNION']), int(ok.sum()))
        p2 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
        p2 = p2[okf[p2]]
        if trow:
            tr = np.asarray(trow)
            r['p1_rank'] = int(1 + (sc1 > sc1[tr].max()).sum())
            r['fz_rank_full'] = int(1 + (fz > fz[tr].max()).sum())
            r['fz_pct'] = r['fz_rank_full'] / n
            r['in_pass2'] = bool(np.isin(tr, p2).any())
        # runner の walk (K = 100): pass-2 の集合で z(f.z) + λ pop、key の重複と pool の key を飛ばす
        f2 = fz[p2].astype(np.float64)
        zf = (f2 - f2.mean()) / (f2.std() + 1e-9)
        sc = zf + float(os.environ['CASMI_POP_LAM']) * pop[p2]
        pos, seen, listed = None, set(), 0
        for j in np.argsort(-sc, kind='stable'):
            k = key(int(p2[j]))
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in W['pool_keys']:
                continue
            listed += 1
            if k == tkey:
                pos = listed; break
            if listed >= 100:
                break
        r['list_pos'] = pos
        rows.append(r)
    for r in rows:
        r['secs'] = time.time() - t0
    return rows


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    import torch
    import probe_core2 as pc
    from casmi import fpnet, chem
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    sub, g = sample()
    if os.environ.get('P46_EXTRA') == 'neg':
        globals()['OUT'] = os.path.join(OUT, 'neg'); os.makedirs(OUT, exist_ok=True)
    maxm = int(os.environ.get('P46_MAXM', '0'))          # smoke 用 (先頭 maxm 分子だけ、出力は OUT/smoke)
    if maxm:
        sub = sub[sub.molecule_id.isin(sorted(sub.molecule_id.unique())[:maxm])]
        globals()['OUT'] = os.path.join(OUT, 'smoke'); os.makedirs(OUT, exist_ok=True)
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in E180]).set_index('molecule_id')
    k100 = {}
    for p in E180:
        k100.update(json.load(open(os.path.join(ROOT, 'data/processed/p044/g0/out', f'k100_{p}.json'))))
    pm = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p044-g0/per_molecule.parquet')).set_index('molecule_id')
    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    assert len(models) == 2, models
    bank = fpnet.ModelBank(models, device='cpu')
    sub['nm'] = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values)
    tasks, meta_rows = [], []
    for mid, s in sub.groupby('molecule_id', sort=True):
        nms = s.nm.values[np.isfinite(s.nm.values)]
        target = float(np.median(nms))
        assert abs(target - k100[mid]['target']) < 1e-6, (mid, target, k100[mid]['target'])
        grp = g[mid]
        vs = ['orig', 'rev'] if grp == 'MH' else ['orig'] if grp == 'other' else ['orig', 'lbl', 'shift']
        zs = {}
        for v in vs:
            z = pc.molecule_logits(bank, spectra_of(s, v, target))
            assert z is not None and np.isfinite(z).all() and np.abs(z).sum() > 0, (mid, v)
            zs[v] = z
        tasks.append((mid, target, truth.at[mid, 'smiles'], zs))
        meta_rows.append(dict(molecule_id=mid, group=grp, adducts='|'.join(sorted(set(s.adduct))), n_spec=len(s),
                              n_peaks_med=float(np.median([len(x) for x in s.ms2_mzs])), target=target,
                              t_pc100_gpu=pm.at[mid, 't_pc100'], mh=bool(pm.at[mid, 'mh'])))
    del bank
    print(f'[p046 gB] logits {len(tasks)} molecules {time.time()-t0:.0f}s', flush=True)
    ctx = get_context('fork')
    rows = []
    with ctx.Pool(workers, initializer=pc.init_worker,
                  initargs=(PCDIR, os.path.join(POOL, 'fp_bits.npy'), os.path.join(POOL, 'pool_meta.parquet'), V3CODE)) as P:
        for k, rr in enumerate(P.imap_unordered(work, tasks, chunksize=1)):
            rows += rr
            if (k + 1) % 20 == 0:
                print(f'  {k+1}/{len(tasks)} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).merge(pd.DataFrame(meta_rows), on='molecule_id')
    df.to_parquet(os.path.join(OUT, 'per_molecule.parquet'), index=False)
    o = df[df.variant == 'orig']
    gpu = o.t_pc100_gpu.where(o.t_pc100_gpu.notna(), -1).astype(int).values
    cpu = o.list_pos.where(o.list_pos.notna(), -1).astype(int).values
    M = dict(n_mol=int(o.molecule_id.nunique()), groups=o.group.value_counts().to_dict(),
             identity_list_pos=dict(n_same=int((gpu == cpu).sum()), frac=float((gpu == cpu).mean()),
                                    examples=o.molecule_id[gpu != cpu].tolist()[:8]),
             secs=round(time.time() - t0))
    json.dump(M, open(os.path.join(OUT, 'gB_meta.json'), 'w'), indent=1, default=str)
    print('[p046 gB] DONE', json.dumps(M, default=str), flush=True)


if __name__ == '__main__':
    main()
