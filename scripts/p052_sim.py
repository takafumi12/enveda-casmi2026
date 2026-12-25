"""PROP-052 案 2: 別 adduct のスペクトル類似は構造を区別するか。CPU のみ。

query 分子 = posnon を持つ J-np の 98 分子 (paired 76: query = non の行 / MH 無しの posnon 22: query = pos の行、p052_mf.py の tasks.pkl)。
参照 (どれも [M+H]+ の spectrum、1 構造あたり最大 4 本、seed 52):
  own       同じ group の np-examples 以外の行 (主の陽性)
  own_np    np-examples 自身の MH の行の先頭 4 本 (paired だけ、campaign の上振れの記録)
  isomer    split_v2 の fold 0-4 の構造で mono_mass が正解の exact mass ±10 ppm (別 group)、MH を 1 本以上持つもの。最大 200 構造
            正解との ECFP4 (Morgan r2・2048) Tanimoto ≥ 0.7 は兄弟 (主の陰性から除き、別に記述)
類似度 (query の行 × 参照の行の最大): mod = modified cosine (主) / cos = 普通の cosine / g2 = 提出経路の library と同じ
  spectral.cosine_2grid の frag と NL の最大。mod・cos は pp_v1 の後に precursor − 1.5 Da より上を除き 0.01 Da、積の大きい順の貪欲。
量 (分子ごと): AUC (陽性 1 構造 vs 陰性、Mann-Whitney、同点 0.5) / top1 (悲観: 陰性に陽性以上がいなければ 1)。
  F100 (同じ query の行の z の ll、6,930 bit) で同じ集合を並べた AUC・top1 (同点 = FP が同一)。
  天井 (paired): query を np-examples の MH の行に替えた同じ量 (z も mh)。
出力: data/processed/p052/sim.parquet、experiments/evidence/p052/{sim_per_molecule.parquet, sim_run_meta.json}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_gpu/bin/python scripts/p052_sim.py [--smoke N] [--iso-no-tims]
  --iso-no-tims: 異性体の参照から timsTOF を除いた記述用の版 (_notims)
"""
import json, os, pickle, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p046_gB2 as g2  # noqa: E402

OUTD = os.path.join(ROOT, 'data/processed/p052')
EV = os.path.join(ROOT, 'experiments/evidence/p052')
SPLIT = os.path.join(ROOT, 'data/processed/splits/split_v2')
TOL = 0.01
PREC_CUT = 1.5
N_REF, N_ISO, PPM, SIB = 4, 200, 10.0, 0.7


def prep(mz, it, prec):
    from casmi.spectra import preprocess
    a, w = preprocess(np.asarray(mz), np.asarray(it), float(prec))
    a = a.astype(np.float64); w = w.astype(np.float64)
    full = (a, w, float(prec))
    k = a <= prec - PREC_CUT
    return full, (a[k], w[k], float(prec))


def _greedy(i, j, wa, wb):
    o = np.argsort(-(wa[i] * wb[j])); ua, ub, s = set(), set(), 0.0
    for k in o:
        if i[k] in ua or j[k] in ub:
            continue
        ua.add(i[k]); ub.add(j[k]); s += wa[i[k]] * wb[j[k]]
    return s


def cos_pair(a, b, shift):
    """a, b = (mz, w, prec)。shift=True で modified cosine (ずれ = a の precursor − b の precursor も許す)。"""
    (ma, wa, pa), (mb, wb, pb) = a, b
    if len(ma) == 0 or len(mb) == 0:
        return np.nan
    d = ma[:, None] - mb[None, :]
    hit = np.abs(d) <= TOL
    if shift:
        hit |= np.abs(d - (pa - pb)) <= TOL
    i, j = np.where(hit)
    if len(i) == 0:
        return 0.0
    return float(_greedy(i, j, wa, wb) / (np.linalg.norm(wa) * np.linalg.norm(wb)))


def g2_sim(Q, R):
    """提出経路の library と同じ 2 格子の bin cosine (frag と NL の最大)。Q, R = full (mz, w, prec) の list → [len(R), len(Q)]。"""
    from casmi.channels import spectral as spc
    mz = np.concatenate([r[0] for r in R]) if R else np.zeros(0)
    it = np.concatenate([r[1] for r in R]) if R else np.zeros(0)
    off = np.cumsum([0] + [len(r[0]) for r in R])
    prec = np.array([r[2] for r in R])
    out = None
    for nl in (False, True):
        Rs = {o: spc.build_matrix(mz, it, off, prec, nl, o) for o in spc.OFFSETS}
        S = spc.cosine_2grid(Rs, [q[0] for q in Q], [q[1] for q in Q], [q[2] for q in Q], nl)
        out = S if out is None else np.maximum(out, S)
    return np.asarray(out)


def auc_top1(pos, neg):
    """pos: 陽性の点 (float)、neg: 陰性の点の配列。→ (AUC, top1 悲観)。"""
    neg = np.asarray(neg, float)
    if len(neg) == 0 or not np.isfinite(pos):
        return np.nan, np.nan
    neg = np.where(np.isfinite(neg), neg, -np.inf)
    auc = float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / len(neg))
    return auc, float((neg >= pos).sum() == 0)


def work(job):
    from casmi.channels import pubfp
    mid, role, tsmi, queries, refs, iso_info, zs = job
    bits = g2._W['bits']
    tf = pubfp._fp_one(tsmi)[bits].astype(np.float32)
    iso_fp = {}
    for gid, smi, sib in iso_info:
        f = pubfp._fp_one(smi)
        iso_fp[gid] = None if f is None else f[bits].astype(np.float32)
    rows = []
    for qv, Q in queries.items():
        zv = zs[qv]
        lp, ln = -np.logaddexp(0, -zv), -np.logaddexp(0, zv)
        w = (lp - ln).astype(np.float32)
        tll = float(tf @ w)
        pos_sets = {'own': refs['own']}
        if 'own_np' in refs and qv == 'non':
            pos_sets['own_np'] = refs['own_np']
        sims = {}   # 構造 -> {metric: 最大類似度}

        def struct_sim(R):
            if not R:
                return dict(mod=np.nan, cos=np.nan, g2=np.nan)
            m = max(cos_pair(q[1], r[1], True) for q in Q for r in R)
            c = max(cos_pair(q[1], r[1], False) for q in Q for r in R)
            g = float(np.nanmax(g2_sim([q[0] for q in Q], [r[0] for r in R])))
            return dict(mod=m, cos=c, g2=g)
        for ps, R in pos_sets.items():
            sims[ps] = struct_sim(R)
        iso_s = {gid: struct_sim(refs['iso'][gid]) for gid, _, _ in iso_info}
        sib = {gid: s for gid, _, s in iso_info}
        ll_iso = {gid: (float(iso_fp[gid] @ w) if iso_fp[gid] is not None else np.nan) for gid in iso_s}
        same_iso = {gid: (iso_fp[gid] is not None and bool((iso_fp[gid] == tf).all())) for gid in iso_s}
        r = dict(molecule_id=mid, role=role, qv=qv, n_query=len(Q), n_own=len(refs['own']), n_own_np=len(refs.get('own_np', [])),
                 n_iso=len(iso_info), n_sib=int(sum(sib.values())), n_iso_fp_same=int(sum(same_iso.values())),
                 q_peaks_med=float(np.median([len(q[1][0]) for q in Q])))
        for sel, keep in (('nsib', lambda g: not sib[g]), ('sib', lambda g: sib[g]), ('alliso', lambda g: True)):
            gs = [g for g in iso_s if keep(g)]
            for ps in sims:
                for met in ('mod', 'cos', 'g2'):
                    a, t1 = auc_top1(sims[ps][met], [iso_s[g][met] for g in gs])
                    r[f'{ps}_{met}_{sel}_auc'], r[f'{ps}_{met}_{sel}_top1'] = a, t1
            # F100: 同一 FP は同点 (悲観は同点を上に数える = auc_top1 の >= と同じ)
            neg = [tll if same_iso[g] else ll_iso[g] for g in gs]
            r[f'f100_{sel}_auc'], r[f'f100_{sel}_top1'] = auc_top1(tll, neg)
        for ps in sims:
            for met in ('mod', 'cos', 'g2'):
                r[f'{ps}_{met}_sim'] = sims[ps][met]
        for met in ('mod', 'cos', 'g2'):
            v = [iso_s[g][met] for g in iso_s if not sib[g]]
            r[f'iso_{met}_sim_med'] = float(np.nanmedian(v)) if len(v) and np.isfinite(v).any() else np.nan
            vs = [iso_s[g][met] for g in iso_s if sib[g]]
            r[f'sib_{met}_sim_med'] = float(np.nanmedian(vs)) if len(vs) and np.isfinite(vs).any() else np.nan
        rows.append(r)
    return rows


def main():
    import p048_np as p48
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    t0 = time.time(); os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    tasks = pickle.load(open(os.path.join(OUTD, 'tasks.pkl'), 'rb'))
    Z = np.load(os.path.join(OUTD, 'z.npz'))
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    gid_of = pan[pan.panel == 'J-np'].set_index('molecule_id').group_id
    meta = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['row', 'adduct', 'ingest_lib', 'instrument_type'])
    rows_ = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id'])
    mh = meta[meta.adduct == '[M+H]+'].merge(rows_, on='row')
    g = pd.read_parquet(os.path.join(SPLIT, 'groups.parquet'), columns=['normalized_smiles', 'group_id', 'fold', 'mono_mass'])
    g = g.drop_duplicates('group_id').set_index('group_id')
    mh_groups = set(mh.group_id)
    notims = '--iso-no-tims' in sys.argv   # 記述 (§2.2 の装置の交絡): 異性体の参照から timsTOF を除く
    mh_iso = mh[mh.instrument_type.astype(str) != 'timsTOF'] if notims else mh
    iso_groups = set(mh_iso.group_id)
    sfx = '_notims' if notims else ''
    tr = g[(g.fold != 'J') & g.index.isin(iso_groups)].sort_values('mono_mass')
    tm, tg = tr.mono_mass.to_numpy(), tr.index.to_numpy()
    mh_by_g = mh.sort_values('row').groupby('group_id')
    iso_by_g = mh_iso.sort_values('row').groupby('group_id')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rng = np.random.default_rng(52)
    plan, need = [], []
    for t in tasks:
        if t['role'] == 'main' and 'pos' not in t['groups']:
            continue
        mid = t['molecule_id']; gid = gid_of[mid]
        own = mh_by_g.get_group(gid) if gid in mh_groups else mh.iloc[:0]
        own = own[own.ingest_lib != 'enveda-np-examples']
        own_rows = sorted(rng.choice(own.row.to_numpy(), min(N_REF, len(own)), replace=False).tolist()) if len(own) else []
        tol = t['target'] * PPM * 1e-6
        a, b = np.searchsorted(tm, t['target'] - tol, 'left'), np.searchsorted(tm, t['target'] + tol, 'right')
        iso = [x for x in tg[a:b] if x != gid]
        if len(iso) > N_ISO:
            iso = sorted(rng.choice(np.array(iso, dtype=object), N_ISO, replace=False).tolist())
        tfp = gen.GetFingerprint(Chem.MolFromSmiles(t['tsmi']))
        iso_info, iso_rows = [], {}
        for x in iso:
            smi = g.at[x, 'normalized_smiles']
            m = Chem.MolFromSmiles(smi)
            tc = DataStructs.TanimotoSimilarity(tfp, gen.GetFingerprint(m)) if m is not None else 0.0
            rr = iso_by_g.get_group(x).row.to_numpy()
            iso_rows[x] = sorted(rng.choice(rr, min(N_REF, len(rr)), replace=False).tolist())
            iso_info.append((x, smi, bool(tc >= SIB)))
            need += iso_rows[x]
        need += own_rows
        plan.append((t, own_rows, iso_info, iso_rows))
    T = p48.read_train_rows(np.asarray(sorted(set(need)), dtype=np.int64))
    inst = T.instrument_type.fillna('NA').map(str)

    def spec(r):
        x = T.loc[r]
        return prep(x.ms2_mzs, x.ms2_normalized_intensities, x.precursor_mz)

    def spec_df(df):
        return [prep(m, i, p) for m, i, p in zip(df.ms2_mzs, df.ms2_normalized_intensities, df.precursor_mz)]
    jobs, inst_rec = [], []
    for t, own_rows, iso_info, iso_rows in plan:
        if t['role'] == 'paired':
            queries = {'non': spec_df(t['groups']['non']), 'mh': spec_df(t['groups']['mh'])}
            refs = {'own': [spec(r) for r in own_rows], 'own_np': spec_df(t['groups']['mh'].head(N_REF)),
                    'iso': {x: [spec(r) for r in iso_rows[x]] for x, _, _ in iso_info}}
            zs = {'non': Z[f'{t["molecule_id"]}__non'], 'mh': Z[f'{t["molecule_id"]}__mh']}
        else:
            queries = {'pos': spec_df(t['groups']['pos'])}
            refs = {'own': [spec(r) for r in own_rows], 'iso': {x: [spec(r) for r in iso_rows[x]] for x, _, _ in iso_info}}
            zs = {'pos': Z[f'{t["molecule_id"]}__pos']}
        jobs.append((t['molecule_id'], t['role'], t['tsmi'], queries, refs, iso_info, zs))
        inst_rec.append(dict(molecule_id=t['molecule_id'], own_inst=';'.join(inst.loc[own_rows]),
                             iso_inst=';'.join(inst.loc[[r for x in iso_rows for r in iso_rows[x]]])))
    assert len(jobs) == 98, len(jobs)
    assert sum(1 for j in jobs if j[4]['own']) >= 0.8 * len(jobs), '陽性の参照がある分子 < 80%'
    s0 = jobs[0][3][next(iter(jobs[0][3]))][0][1]
    assert abs(cos_pair(s0, s0, True) - 1) < 1e-9, '自分自身の modified cosine ≠ 1'
    print(f'[p052 sim] jobs {len(jobs)} 参照 {len(need)} 行 {time.time()-t0:.0f}s', flush=True)
    smoke = int(sys.argv[sys.argv.index('--smoke') + 1]) if '--smoke' in sys.argv else 0
    if smoke:
        jobs = [j for j in jobs if j[1] == 'paired'][:smoke]
    out = []
    with get_context('fork').Pool(workers, initializer=g2.init) as P:
        for n, rs in enumerate(P.imap_unordered(work, jobs, chunksize=1)):
            out += rs
            if (n + 1) % 20 == 0:
                print(f'  {n+1}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(out).merge(pd.DataFrame(inst_rec), on='molecule_id').sort_values(['role', 'molecule_id', 'qv'])
    if smoke:
        df.to_parquet(os.path.join(OUTD, 'sim_smoke.parquet'), index=False)
        print(f'[p052 sim] smoke DONE {len(df)} 行 {time.time()-t0:.0f}s', flush=True)
        return
    df.to_parquet(os.path.join(OUTD, f'sim{sfx}.parquet'), index=False)
    df.to_parquet(os.path.join(EV, f'sim_per_molecule{sfx}.parquet'), index=False)
    json.dump(dict(n_rows=len(df), n_mol=int(df.molecule_id.nunique()), n_ref_rows=len(set(need)),
                   no_own=int((df.drop_duplicates('molecule_id').n_own == 0).sum()),
                   no_iso=int((df.drop_duplicates('molecule_id').n_iso == 0).sum()), secs=round(time.time() - t0)),
              open(os.path.join(EV, f'sim_run_meta{sfx}.json'), 'w'), indent=1)
    print(f'[p052 sim] DONE {len(df)} 行 {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
