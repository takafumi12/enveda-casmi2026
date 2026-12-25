#!/usr/bin/env python3
"""PROP-134 段 1 K5 (尺度)・K6 (前段の当たり方、記述): Q_up1 と今の Q (all_q) を同じ問いの spectrum に当てて比べる (GPU 1 枚)。

規則は値を見る前にこの docstring で固定し、走らせる前に commit する (§3.1 の K5・K6 の具体化):

Q の z = 1 seed の single と merged の対で `pubfp.pair_logits` を出し、分子の先頭 16 本の spectrum で平均 (p096_qlogits と同じ)。
腕は old_s7・old_s17 (p096/fpnet の all_q、sha = p128_h.HJ_Q_SHA)・up1_s7・up1_s17 (p134/q_up1、sha = up1_outputs.json)、
old・up1 = 2 seed の z の平均 (engine の FP bank と同じ)。候補の FP = Ahmed の 10,226 bit (pool_fp と同じ定義、identity を assert)。

K0 identity: old_s7・old_s17 の H の z が保存済みの p096/qz/h_q_s{7,17}.npz と一致 (max |Δz| ≤ 0.01)。候補の FP の作りが
    pool_fp の行と 1,000 行で全 bit 一致
K5 (H = p096/panels/h、H の構造は old・up1 のどちらでも Q の学習外):
  - 50 問い = H の panel と p128/cands/h の両方に居る分子を crc32(molecule_id) の昇順で先頭 50
  - 列: 候補の行ごとの fz (候補の FP · z) と fz_z (問いの中の z-score)、問いごとの fz_gap (1 位 − 2 位)・bit AUC (z と正解の FP)
  - 分位 10・50・90%。D = |Q(old) − Q(up1)|、床 F = |Q(old_s7) − Q(old_s17)|、eps = 0.01 × (Q90 − Q10)(old)
  - **線**: どれかの列・分位で D > 2 × max(F, eps) なら司令へ (PROP-133 K4 の線)。全 H (~1,990) の bit AUC は記述
K6 (記述、線なし): HOLDX の C1 の 2 つの半分 = roles_v1 の sim・source holdx_np* のうち R95 の問いの単位が写しでない参照を持つ
    (n_nc_other + n_nc_same > 0、MSG の写しの群を除く = roles_alloc の c1cand) を holdout = query / struct で分ける。
    問い = r95.parquet (pool holdx) の qrows の先頭 16 本 (train の行)
  - 量: 正解の bit AUC・pool の窓 (正解の質量 ± 10 ppm、pool_v1 の全行、正解の key は除いて正解を 1 つ入れる) の中の正解の fz の順位
    (1 + 正解より fz が大きい候補の数、同点の数は別に記録)・1/順位・上位 1 / 25
  - 半分の差 (query − struct) を old と up1 で、差の差 (up1 の差 − old の差) を分子の bootstrap 2,000 回で。old は両方の半分の
    構造も問いも学習内なので、old の差 = 半分の組成の差 (対照)
出力: experiments/evidence/p134-up/k56.json (集計だけ)、分子ごとの表は data/processed/p134/k56/ (git 外)
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 \
         .venv_gpu/bin/python scripts/p134/k56.py
"""
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from casmi.channels import pubfp  # noqa: E402

PR = Path(os.path.realpath(ROOT / "data")) / "processed"
RAW = Path(os.path.realpath(ROOT / "data")) / "raw"
RV = PR / "splits/roles_v1"
WK = PR / "p134/roles_work"
POOL = PR / "p112/runs/9c/e180_400/kroot/kaggle/input/casmi26-p103-assets/casmi26-v2-pool"
EV = ROOT / "experiments/evidence/p134-up"
OUT = PR / "p134/k56"
NB = 10226
OLD_DIR = PR / "p096/fpnet"
OLD_SHA = {'fp_single_all_q_s7_last.pt': '651a3b17a37da93a93f5ee3c6cf7d68d7cb8f96598401dbbeb84a56920aaa2d0',
           'fp_merged_all_q_s7_last.pt': 'e206c458eb981586624121df63b4d41e7de25abce0ff764b657627716af41642',
           'fp_single_all_q_s17_last.pt': 'd6c9cfa02f78707dcf376239b74a87c6d251836df4fccb38976203a019d84774',
           'fp_merged_all_q_s17_last.pt': '0eb332577bd92cb7f95e5f691a7fcf0efb35a6280c2dc16209b61b4da4376c69'}
PPM = 10.0
QS = (0.1, 0.5, 0.9)


def log(*a):
    print('[p134 k56]', time.strftime('%H:%M:%S'), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def nets_paths():
    up = json.load(open(EV / 'up1_outputs.json'))
    P = {}
    for s in (7, 17):
        a, b = f'fp_single_all_q_s{s}_last.pt', f'fp_merged_all_q_s{s}_last.pt'
        for f in (a, b):
            assert sha256(OLD_DIR / f) == OLD_SHA[f], f
        P[f'old_s{s}'] = (OLD_DIR / a, OLD_DIR / b)
        a2, b2 = f'p134/q_up1/fp_single_all_q_up1_s{s}_last.pt', f'p134/q_up1/fp_merged_all_q_up1_s{s}_last.pt'
        for f in (a2, b2):
            assert sha256(PR / f) == up[f], f
        P[f'up1_s{s}'] = (PR / a2, PR / b2)
    return P


def zs(groups, nets):
    Z = np.zeros((len(groups), NB), np.float32)
    for s in range(0, len(groups), 256):
        g = groups[s:s + 256]
        out, _ = pubfp.pair_logits(g, nets, device='cuda', nbits=NB)
        off = np.cumsum([0] + [len(x) for x in g])
        for i in range(len(g)):
            Z[s + i] = out[off[i]:off[i + 1]].mean(0)
    nz = np.abs(Z).sum(1) > 0
    assert nz.mean() > 0.99 and np.isfinite(Z).all(), nz.mean()
    return Z


def all_z(groups, P):
    import torch
    Z = {}
    for k, (a, b) in P.items():
        nets = pubfp.load_pair(str(a), str(b), device='cuda', nbits=NB)
        Z[k] = zs(groups, nets)
        del nets; torch.cuda.empty_cache()
        log('z', k, Z[k].shape)
    Z['old'] = 0.5 * (Z['old_s7'] + Z['old_s17']); Z['up1'] = 0.5 * (Z['up1_s7'] + Z['up1_s17'])
    return Z


_BITS = {}


def _fp(smi):
    if 'b' not in _BITS:
        _BITS['b'] = np.load(POOL / 'fp_bits.npy')
    if 'g' not in _BITS:   # v5 の casmi.chem.raw_fingerprint と同じ並び (FP_BLOCKS、16,551 → fp_bits で 10,226)
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator as g
        RDLogger.DisableLog('rdApp.*')
        _BITS['g'] = [g.GetMorganGenerator(radius=2, fpSize=4096), g.GetMorganGenerator(radius=3, fpSize=4096),
                      g.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
                      g.GetRDKitFPGenerator(fpSize=2048, maxPath=6), g.GetAtomPairGenerator(fpSize=2048),
                      g.GetTopologicalTorsionGenerator(fpSize=2048)]
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    m = Chem.MolFromSmiles(smi)
    assert m is not None, smi
    f = np.concatenate([x.GetFingerprintAsNumPy(m).astype(np.uint8) for x in _BITS['g']] + [np.array(list(MACCSkeys.GenMACCSKeys(m)), np.uint8)])
    assert len(f) == 16551, len(f)
    return f[_BITS['b']].astype(np.uint8)


def fps(smiles):
    from multiprocessing import get_context
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 8))
    with get_context('fork').Pool(nw) as p:
        return np.stack(p.map(_fp, list(smiles), chunksize=200))


def auc(z, y):
    """bit AUC (rank の式、同点は平均順位)"""
    from scipy.stats import rankdata
    y = y.astype(bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(z)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def qd(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.quantile(x, q)) for q in QS]


def fp_identity(out):
    pm = pd.read_parquet(POOL / 'pool_meta.parquet', columns=['smiles'])
    pfp = np.load(POOL / 'pool_fp.npy', mmap_mode='r')
    chk = np.sort(np.random.default_rng(134).choice(len(pm), 1000, replace=False))
    Fc = fps(pm.smiles.values[chk])
    ok = (np.packbits(Fc, axis=1)[:, :pfp.shape[1]] == pfp[chk]).all(1)
    out.setdefault('K0', {})['pool_fp_identity'] = [int(ok.sum()), 1000]
    log('K0 pool fp identity', int(ok.sum()), '/ 1000')
    assert ok.mean() >= 0.995, ok.mean()


def k5(P, out):
    D = PR / 'p096/panels/h'
    te = pd.read_parquet(D / 'test.parquet'); tr = pd.read_parquet(D / 'truth.parquet')
    groups, mids = [], []
    for mid, sub in te.groupby('molecule_id', sort=False):
        groups.append(sub.iloc[:16].reset_index(drop=True)); mids.append(str(mid))
    fp_identity(out)
    Z = all_z(groups, P)
    # K0 identity: 保存済みの z
    for s in (7, 17):
        sv = np.load(PR / f'p096/qz/h_q_s{s}.npz')
        assert list(sv['molecule_id']) == mids, 'h の分子の順'
        d = float(np.abs(sv['z'] - Z[f'old_s{s}']).max())
        out.setdefault('K0', {})[f'h_old_s{s}_maxdz'] = d
        assert d <= 0.01, (s, d)
    log('K0 z identity ok', out['K0'])
    tcol = 'smiles' if 'smiles' in tr.columns else [c for c in tr.columns if 'smiles' in c.lower()][0]
    tsmi = dict(zip(tr.molecule_id.astype(str), tr[tcol].astype(str)))
    TF = fps([tsmi[m] for m in mids])
    AUC = {k: np.array([auc(Z[k][i], TF[i]) for i in range(len(mids))]) for k in Z}
    out['K5_all_h'] = dict(n=len(mids), bit_auc_median={k: float(np.nanmedian(v)) for k, v in AUC.items()},
                           bit_auc_mean={k: float(np.nanmean(v)) for k, v in AUC.items()})
    # 50 問い
    C = pd.read_parquet(PR / 'p128/cands/h.parquet', columns=['molecule_id', 'key', 'smiles'])
    C['mid'] = C.molecule_id.str.replace('h:', '', regex=False)
    both = sorted(set(mids) & set(C.mid), key=lambda m: zlib.crc32(m.encode()))
    q50 = both[:50]
    assert len(q50) == 50, len(both)
    C = C[C.mid.isin(q50)].drop_duplicates(['mid', 'key']).reset_index(drop=True)
    us = C.smiles.unique(); F = dict(zip(us, fps(us)))
    ix = {m: i for i, m in enumerate(mids)}
    cols = {k: dict(fz=[], fz_z=[], fz_gap=[], bit_auc=[]) for k in Z}
    for m, g in C.groupby('mid'):
        X = np.stack([F[s] for s in g.smiles]).astype(np.float32)
        for k in Z:
            fz = X @ Z[k][ix[m]]
            cols[k]['fz'] += fz.tolist()
            cols[k]['fz_z'] += ((fz - fz.mean()) / (fz.std() + 1e-9)).tolist()
            s2 = np.sort(fz)[::-1]
            cols[k]['fz_gap'].append(float(s2[0] - s2[1]) if len(s2) > 1 else np.nan)
            cols[k]['bit_auc'].append(AUC[k][ix[m]])
    res, flags = {}, []
    for c in ('fz', 'fz_z', 'fz_gap', 'bit_auc'):
        Q = {k: qd(cols[k][c]) for k in Z}
        r = dict(q=Q, D=[], F=[], eps=[], ratio=[])
        for j in range(len(QS)):
            Dv = abs(Q['old'][j] - Q['up1'][j]); Fv = abs(Q['old_s7'][j] - Q['old_s17'][j])
            ep = 0.01 * (Q['old'][2] - Q['old'][0]); den = max(Fv, ep)
            r['D'].append(Dv); r['F'].append(Fv); r['eps'].append(ep); r['ratio'].append(Dv / den)
            r.setdefault('same_seed_D', []).append([abs(Q['old_s7'][j] - Q['up1_s7'][j]), abs(Q['old_s17'][j] - Q['up1_s17'][j])])
            if Dv > 2 * den:
                flags.append(f'{c}@q{int(QS[j] * 100)}')
        res[c] = r
    out['K5'] = dict(n_query=50, n_cand_rows=int(len(C)), cols=res, flags=flags, line='D > 2 x max(F, eps)', passed=not flags)
    log('K5', 'flags', flags)


def train_rows(rows):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(RAW / 'train.parquet')
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'instrument_type', 'collision_energy_ev', 'ionization_mode']
    rows = np.asarray(sorted(set(int(r) for r in rows)), np.int64)
    off = np.cumsum([0] + [f.metadata.row_group(i).num_rows for i in range(f.metadata.num_row_groups)])
    parts = []
    for i in range(f.metadata.num_row_groups):
        sel = rows[(rows >= off[i]) & (rows < off[i + 1])]
        if len(sel):
            t = f.read_row_group(i, columns=cols).take(sel - off[i]).to_pandas()
            t['row'] = sel; parts.append(t)
    T = pd.concat(parts).set_index('row')
    tm = pd.read_parquet(PR / 'train_meta.parquet', columns=['row', 'precursor_mz']).set_index('row')
    assert np.allclose(T.precursor_mz.values, tm.precursor_mz.reindex(T.index).values), 'train の行の番号'
    return T


def k6(P, out):
    S = pd.read_parquet(RV / 'structs.parquet', columns=['group_id', 'key', 'smiles_orig', 'role', 'holdout', 'source'])
    r = pd.read_parquet(WK / 'r95.parquet'); r = r[r.pool == 'holdx']
    ms = pd.read_parquet(WK / 'msg.parquet'); msgh = set(ms.group_id[(ms.pool == 'holdx') & ms.hit_tv])
    x = S[(S.role == 'sim') & S.source.str.startswith('holdx_np')].merge(r, on='group_id', how='inner', validate='1:1')
    x = x[((x.n_nc_other + x.n_nc_same) > 0) & ~x.group_id.isin(msgh)].reset_index(drop=True)
    n_half = x.holdout.value_counts().to_dict()
    log('K6 halves', n_half)
    assert set(n_half) == {'query', 'struct'} and min(n_half.values()) > 1000, n_half
    # 問いだけの側の問いの行は台帳の q_unit と一致すること
    sp = pd.read_parquet(RV / 'spectra.parquet', columns=['row', 'group_id', 'excl', 'q_unit'])
    qx = x[x.holdout == 'query']
    qu = sp[sp.q_unit.notna()]; qu = qu[qu.group_id.isin(set(qx.group_id))]
    assert set(qu.row) == set(int(v) for a in qx.qrows for v in a), 'q_unit と r95 の qrows'
    sx = x[x.holdout == 'struct']; srow = [int(v) for a in sx.qrows for v in a]
    assert (sp.set_index('row').excl.reindex(srow) == 'struct').all(), '構造ごとの側の問いの行が struct で外れていない'
    qrows = [list(a)[:16] for a in x.qrows]
    T = train_rows([v for a in qrows for v in a])
    groups = [T.loc[list(a)].reset_index(drop=True) for a in qrows]
    Z = all_z(groups, P)
    # 正解の FP と pool の窓
    pm = pd.read_parquet(POOL / 'pool_meta.parquet', columns=['key', 'smiles', 'mass'])
    pfp = np.load(POOL / 'pool_fp.npy', mmap_mode='r')
    rng = np.random.default_rng(134)
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    kmass = pm.drop_duplicates('key').set_index('key').mass
    mass = np.array([kmass[k] if k in kmass.index else ExactMolWt(Chem.MolFromSmiles(s)) for k, s in zip(x.key, x.smiles_orig)])
    TF = fps(x.smiles_orig.values)
    order = np.argsort(pm.mass.values); msort = pm.mass.values[order]; pkey = pm.key.values
    recs = {k: [] for k in Z}
    nwin, intool = [], []
    for i in range(len(x)):
        lo, hi = np.searchsorted(msort, [mass[i] * (1 - PPM * 1e-6), mass[i] * (1 + PPM * 1e-6)])
        idx = order[lo:hi]; idx = idx[pkey[idx] != x.key[i]]
        _, u = np.unique(pkey[idx], return_index=True); idx = np.sort(idx[u])
        X = np.unpackbits(pfp[idx], axis=1)[:, :NB].astype(np.float32) if len(idx) else np.zeros((0, NB), np.float32)
        nwin.append(len(idx)); intool.append(x.key[i] in kmass.index)
        t = TF[i].astype(np.float32)
        for k in Z:
            ft = float(t @ Z[k][i]); fc = X @ Z[k][i]
            recs[k].append((1 + int((fc > ft).sum()), int((fc == ft).sum()), auc(Z[k][i], TF[i])))
    out['K6_window'] = dict(n_mol=len(x), win_median=float(np.median(nwin)), win_q90=float(np.quantile(nwin, 0.9)),
                            truth_in_pool=float(np.mean(intool)))
    hq = (x.holdout == 'query').values
    tab = {}
    B = rng.integers
    for k in Z:
        R = np.array([a[0] for a in recs[k]], float); tie = np.array([a[1] for a in recs[k]]); A = np.array([a[2] for a in recs[k]])
        def summ(m):
            return dict(n=int(m.sum()), rank_median=float(np.median(R[m])), mrr=float(np.mean(1 / R[m])), top1=float(np.mean(R[m] == 1)),
                        top25=float(np.mean(R[m] <= 25)), bit_auc_median=float(np.nanmedian(A[m])), ties_any=float(np.mean(tie[m] > 0)))
        tab[k] = dict(query=summ(hq), struct=summ(~hq))
        pd.DataFrame(dict(group_id=x.group_id, holdout=x.holdout, rank=R, ties=tie, bit_auc=A, nwin=nwin)).to_parquet(OUT / f'k6_{k}.parquet', index=False)
    # 差 (query − struct) と差の差 (up1 − old)、分子の bootstrap (半分ごとに独立に引く)
    def stat(k, ii_q, ii_s):
        R = np.array([a[0] for a in recs[k]], float); A = np.array([a[2] for a in recs[k]])
        return np.array([np.median(R[ii_q]) - np.median(R[ii_s]), np.mean(1 / R[ii_q]) - np.mean(1 / R[ii_s]),
                         np.nanmedian(A[ii_q]) - np.nanmedian(A[ii_s])])
    iq, is_ = np.where(hq)[0], np.where(~hq)[0]
    pt = {k: stat(k, iq, is_) for k in ('old', 'up1')}
    bs = {'old': [], 'up1': [], 'did': []}
    for _ in range(2000):
        a, b = iq[B(0, len(iq), len(iq))], is_[B(0, len(is_), len(is_))]
        so, su = stat('old', a, b), stat('up1', a, b)
        bs['old'].append(so); bs['up1'].append(su); bs['did'].append(su - so)
    names = ['rank_median', 'mrr', 'bit_auc_median']
    diff = {}
    for k in ('old', 'up1', 'did'):
        p = pt['up1'] - pt['old'] if k == 'did' else pt[k]
        a = np.array(bs[k])
        diff[k] = {n: dict(point=float(p[j]), ci95=[float(np.quantile(a[:, j], 0.025)), float(np.quantile(a[:, j], 0.975))]) for j, n in enumerate(names)}
    out['K6'] = dict(halves=n_half, table=tab, diff_query_minus_struct=diff,
                     forecast='問いだけ − 構造ごと の正解の fz の順位の中央 (up1) = −1 位 (0〜−3)、§3.2')
    log('K6', json.dumps(diff, ensure_ascii=False)[:600])


def main():
    import torch
    assert torch.cuda.is_available()
    EV.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    P = nets_paths()
    out = dict(nets={k: [str(a), str(b)] for k, (a, b) in P.items()})
    t0 = time.time()
    k5(P, out)
    k6(P, out)
    out['secs'] = round(time.time() - t0)
    json.dump(out, open(EV / 'k56.json', 'w'), ensure_ascii=False, indent=1)
    log('done', out['secs'], 's')


if __name__ == '__main__':
    main()
