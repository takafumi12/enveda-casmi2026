"""PROP-103 段 2 I10 の 2 回目の pass: 1 回目 (scripts/p103_s2_pop.py) で引けなかった pool の行だけ、PopLookup の
max_key_rows (hform で絞った窓が 64 行を超えると metric key の照合を飛ばす) を外して引き直す (司令の決定 10-26:
元の作り方の再現の誤差を pool の差と混ぜないため)。

照合の規則は PopLookup.get と同じ: process_smiles → ±1 ppm の窓 → hform 一致 → (1 回目で済んだ) 標準化 SMILES の一致 →
official_key (stereo 除去済みの標準化 SMILES の公式 key) の一致、複数なら pop の max。1 回目で窓 ≤ 64 行の行は key の照合も
済んでいるので飛ばす (結果は同じ)。PubChem 側の key は窓の行の和集合について 1 回だけ計算し cache (v2・v1 で共有)。

段:
  est  : 引けなかった行・窓 > 64 の行・窓の和集合の行数を数え、和集合から無作為 2,000 行の key の時間で費用を見積もる
  skel : 和集合の PubChem 行の骨格 (casmi.pubchem.skeleton、key 一致の必要条件) の hash を計算して cache (pop2/skel_<which>.npz)。
         窓の全行の key は和集合 3,190 万行 × 約 27 ms で 245 コア時間 (est) なので、骨格が query と同じ行だけ key を計算する
  apply: 骨格の一致の候補だけ key を計算して照合し (前選別の検査: 窓 ≤ 3,000 行の target 無作為 200 で全行の key と一致を assert)、tables_<which>/pop/pool_lsid.npy を 2 回目の値で書き直す (1 回目の版は pool_lsid_pass1.npy に残す)、
         evidence pop2_<which>.json (v2 は元 dmitrii と引けた割合を測り直す)
usage: CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p103_s2_pop2.py --which v2 --stage est
"""
import argparse, json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
sys.path.insert(0, str(ROOT / 'src'))
S2 = MR / 'data/processed/p103/s2'
P2 = S2 / 'pop2'
EV = ROOT / 'experiments/evidence/p103-s2'
DMI = MR / 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior'
MAX_KEY_ROWS = 64   # 1 回目の PopLookup の既定
T0 = time.time()
_G = {}


def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)


def _pcx():
    if 'pcx' not in _G:
        from casmi.pubchem import PubChemIndex
        _G['pcx'] = PubChemIndex(MR / 'data/processed/pubchem_idx')
    return _G['pcx']


def _proc(smis):
    from casmi.pubchem import OK, process_smiles
    out = []
    for s in smis:
        r, ss, m, _q, hf = process_smiles(s)
        out.append((ss, m, hf) if r == OK else (None, np.nan, 0))
    return out


def _keys_pc(rows):
    from casmi.metric import official_key
    pcx = _pcx()
    sm = pcx.smiles(rows)
    return [official_key(s) for s in sm]


def _keys_q(smis):
    from casmi.metric import official_key
    return [official_key(s) for s in smis]


def pmap(fn, items, C, nw, label):
    tasks = [items[i:i + C] for i in range(0, len(items), C)]
    out = []
    with get_context('fork').Pool(nw) as P:
        for k, v in enumerate(P.imap(fn, tasks, chunksize=1)):
            out.extend(v)
            if k % max(1, len(tasks) // 20) == 0:
                log(f'{label} {k+1}/{len(tasks)}')
    return out


def targets(which, nw):
    """1 回目で引けなかった行 → (行番号, ss, 窓の PubChem 行) のうち窓 > 64 のもの。cache する。"""
    f = P2 / f'targets_{which}.pkl'
    if f.exists():
        return pd.read_pickle(f)
    d = S2 / f'tables_{which}'
    m = pd.read_parquet(d / 'pool/pool_meta.parquet', columns=['smiles', 'mass'])
    p1f = d / 'pop/pool_lsid_pass1.npy'
    lsid = np.load(p1f if p1f.exists() else d / 'pop/pool_lsid.npy').astype(np.float32)
    assert len(lsid) == len(m)
    miss = np.flatnonzero(lsid == 0)   # pop.npy の最小は 0.69 → 0 は引けなかった行
    log(f'{which}: 行 {len(m)}・1 回目で引けなかった {len(miss)}')
    pr = pmap(_proc, m.smiles.values[miss].astype(str).tolist(), 1000, nw, 'process')
    pcx = _pcx()
    recs, n_bad, n_le = [], 0, 0
    wcache = {}
    for i, (ss, mm, hf) in zip(miss, pr):
        if ss is None:
            n_bad += 1
            continue
        g = (hf, round(mm, 6))
        if g not in wcache:
            rows = pcx.window([mm], 1.0)
            rows = rows[np.asarray(pcx.hform[rows]) == hf] if len(rows) else rows
            wcache[g] = rows
        rows = wcache[g]
        if len(rows) <= MAX_KEY_ROWS:
            n_le += 1
            continue
        recs.append((int(i), ss, g))
    T = dict(which=which, n=len(m), n_miss=int(len(miss)), n_process_fail=n_bad, n_win_le64=n_le, recs=recs,
             wins={g: wcache[g] for g in {r[2] for r in recs}}, mass=m.mass.values)
    P2.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(T, f)
    return T


def union_rows(T):
    return np.unique(np.concatenate(list(T['wins'].values()))) if T['wins'] else np.zeros(0, np.int64)


def stage_est(which, nw):
    T = targets(which, nw)
    U = union_rows(T)
    sizes = np.array([len(T['wins'][r[2]]) for r in T['recs']])
    rng = np.random.default_rng(0)
    smp = np.sort(rng.choice(U, size=min(12000, len(U)), replace=False))
    t = time.time()
    pmap(_keys_pc, smp.tolist(), 250, nw, 'key 見積')
    dt = time.time() - t
    est_wall = dt / len(smp) * len(U)
    smp2 = np.sort(rng.choice(U, size=min(48000, len(U)), replace=False))
    t = time.time()
    pmap(_skel_pc, smp2.tolist(), 1000, nw, 'skel 見積')
    dt2 = time.time() - t
    est_wall2 = dt2 / len(smp2) * len(U)
    info = dict(which=which, n_miss=T['n_miss'], n_process_fail=T['n_process_fail'], n_win_le64=T['n_win_le64'],
                n_target_gt64=len(T['recs']), n_groups=len(T['wins']), n_union_pubchem_rows=int(len(U)),
                win_size_q={q: float(np.quantile(sizes, q)) for q in (0.5, 0.9, 0.99, 1.0)} if len(sizes) else {},
                workers=nw,
                key_all=dict(sample_rows=int(len(smp)), sample_secs=round(dt, 1), est_wall_hours=round(est_wall / 3600, 2),
                             est_core_hours=round(est_wall * nw / 3600, 1)),
                skel_all=dict(sample_rows=int(len(smp2)), sample_secs=round(dt2, 1), est_wall_hours=round(est_wall2 / 3600, 2),
                              est_core_hours=round(est_wall2 * nw / 3600, 1)))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(EV / f'pop2_est_{which}.json', 'w'), indent=1)
    log(info)


def _skel_pc(rows):
    """PubChem 行の骨格 (casmi.pubchem.skeleton) の hash。key 一致の必要条件 = 前選別にだけ使う。"""
    from casmi.pubchem import hform_hash, skeleton
    pcx = _pcx()
    return [hform_hash(skeleton(s) or '') for s in pcx.smiles(rows)]


def _skel_q(smis):
    from casmi.pubchem import hform_hash, skeleton
    return [hform_hash(skeleton(s) or '') for s in smis]


def stage_skel(which, nw):
    """窓の和集合の PubChem 行の骨格 hash を計算して cache (v2・v1 で共有、行番号 → hash)。"""
    T = targets(which, nw)
    U = union_rows(T)
    have_r, have_h = [], []
    for w in ('v2', 'v1'):
        f = P2 / f'skel_{w}.npz'
        if f.exists():
            z = np.load(f)
            have_r.append(z['row']); have_h.append(z['h'])
    if have_r:
        hr = np.concatenate(have_r); hh = np.concatenate(have_h)
        hr, ix = np.unique(hr, return_index=True); hh = hh[ix]
    else:
        hr = np.zeros(0, np.int64); hh = np.zeros(0, np.int64)
    todo = np.setdiff1d(U, hr)
    log(f'{which}: 和集合 {len(U)}・cache 済み {len(U)-len(todo)}・計算 {len(todo)}')
    hs = np.array(pmap(_skel_pc, todo.tolist(), 5000, nw, 'skel'), np.int64) if len(todo) else np.zeros(0, np.int64)
    allr = np.concatenate([hr, todo]); allh = np.concatenate([hh, hs])
    o = np.argsort(allr); allr, allh = allr[o], allh[o]
    pos = np.searchsorted(allr, U)
    assert np.all(allr[pos] == U)
    np.savez(P2 / f'skel_{which}.npz', row=U, h=allh[pos])
    log(f'skel 書き出し {len(U)}')


def stage_apply(which, nw):
    T = targets(which, nw)
    U = union_rows(T)
    z = np.load(P2 / f'skel_{which}.npz')
    assert np.array_equal(z['row'], U), 'skel が和集合と合わない'
    sh = z['h']
    recs = T['recs']
    qss = [r[1] for r in recs]
    qs = np.array(pmap(_skel_q, qss, 500, nw, 'query skel'), np.int64)
    qk = pmap(_keys_q, qss, 500, nw, 'query key')
    # 前選別: 窓の行のうち骨格が query と同じ行だけ key を計算する
    cand = []
    for (i, _ss, g), h in zip(recs, qs):
        W = T['wins'][g]
        cand.append(W[sh[np.searchsorted(U, W)] == h])
    cu = np.unique(np.concatenate(cand)) if cand else np.zeros(0, np.int64)
    log(f'骨格の一致の候補 {len(cu)} 行 (窓の延べ {sum(len(T["wins"][r[2]]) for r in recs)})')
    rk = dict(zip(cu.tolist(), pmap(_keys_pc, cu.tolist(), 200, nw, 'cand key')))
    hits_all = [[r for r in c.tolist() if q is not None and rk[r] == q] for c, q in zip(cand, qk)]
    # 前選別の検査: 窓 ≤ 3,000 行の target から無作為 200 で、窓の全行の key で照合した結果と同じか
    rng = np.random.default_rng(0)
    small = [j for j, r in enumerate(recs) if len(T['wins'][r[2]]) <= 3000]
    chk = sorted(rng.choice(small, size=min(200, len(small)), replace=False).tolist())
    crow = np.unique(np.concatenate([T['wins'][recs[j][2]] for j in chk]))
    fk = dict(zip(crow.tolist(), pmap(_keys_pc, crow.tolist(), 200, nw, 'check key')))
    n_chk_hit = 0
    for j in chk:
        full = [r for r in T['wins'][recs[j][2]].tolist() if qk[j] is not None and fk[r] == qk[j]]
        assert full == hits_all[j], f'前選別が全行の照合と違う: target {recs[j][0]} {full} vs {hits_all[j]}'
        n_chk_hit += int(bool(full))
    log(f'前選別の検査 {len(chk)} target ({len(crow)} 行) 全一致、うち引けた {n_chk_hit}')
    pop = np.load(MR / 'data/processed/pubchem_pop/pop.npy', mmap_mode='r')
    d = S2 / f'tables_{which}'
    p1f = d / 'pop/pool_lsid_pass1.npy'
    if not p1f.exists():
        os.replace(d / 'pop/pool_lsid.npy', p1f)
    lsid1 = np.load(p1f)
    lsid = lsid1.astype(np.float32).copy()
    n_new = 0
    for (i, _ss, g), hits in zip(recs, hits_all):
        if hits:
            lsid[i] = float(np.max(np.asarray(pop[hits], np.float32)))
            n_new += 1
    assert np.all(lsid[lsid1 > 0] == lsid1[lsid1 > 0].astype(np.float32)), '1 回目で引けた行が変わった'
    lsid = lsid.astype(np.float16)
    np.save(d / 'pop/pool_lsid.npy', lsid)
    mass = T['mass']
    inr = (mass >= 157) & (mass <= 1159)
    found1, found = lsid1 > 0, lsid > 0
    info = dict(which=which, n=T['n'], n_target_gt64=len(T['recs']), n_new_found=n_new,
                found_frac_pass1=float(found1.mean()), found_frac=float(found.mean()),
                found_frac_mass_157_1159_pass1=float(found1[inr].mean()), found_frac_mass_157_1159=float(found[inr].mean()),
                new_pop_q={q: float(np.quantile(lsid[found & ~found1].astype(np.float64), q)) for q in (0.25, 0.5, 0.75, 0.9)} if n_new else {},
                prefilter=dict(n_cand_rows=int(len(cu)), n_check_targets=len(chk), n_check_rows=int(len(crow)), n_check_hit=n_chk_hit,
                               check_all_equal=True),
                secs=round(time.time() - T0))
    if which == 'v2':
        from scipy.stats import spearmanr
        ref = np.load(DMI / 'pool_lsid.npy').astype(np.float64) + np.load(DMI / 'pool_lpmid.npy').astype(np.float64)
        assert len(ref) == T['n']
        both = found & (ref > 0)
        dd = lsid.astype(np.float64)[both] - ref[both]
        new = found & ~found1
        info['vs_dmitrii'] = dict(ref_found_frac=float((ref > 0).mean()), ref_found_frac_mass_157_1159=float((ref[inr] > 0).mean()),
                                  found_agree=float(np.mean(found == (ref > 0))), mine_only=int((found & (ref <= 0)).sum()),
                                  ref_only=int((~found & (ref > 0)).sum()), ref_only_mass_157_1159=int((~found & (ref > 0) & inr).sum()),
                                  new_also_ref=int((new & (ref > 0)).sum()), new_not_ref=int((new & (ref <= 0)).sum()),
                                  spearman_both=float(spearmanr(lsid.astype(np.float64)[both], ref[both]).correlation),
                                  spearman_new=float(spearmanr(lsid.astype(np.float64)[new & (ref > 0)], ref[new & (ref > 0)]).correlation) if (new & (ref > 0)).sum() > 10 else None,
                                  absdiff_le_0p1=float(np.mean(np.abs(dd) <= 0.1)),
                                  diff_q={q: float(np.quantile(dd, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)})
    json.dump(info, open(EV / f'pop2_{which}.json', 'w'), indent=1)
    log(info)


if __name__ == '__main__':
    from rdkit import rdBase
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=['v1', 'v2'], required=True)
    ap.add_argument('--stage', choices=['est', 'skel', 'apply'], required=True)
    a = ap.parse_args()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    dict(est=stage_est, skel=stage_skel, apply=stage_apply)[a.stage](a.which, nw)
