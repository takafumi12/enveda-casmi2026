"""PROP-096 段 0-a (準備): Ahmed の 10,226 bit の正解 FP を pool_v1 の全構造に作り、v2-pool の値と照合し、保留集合 H を固定する。

1. FP: pool_v1 (`data/processed/candidate_db/pool_v1/pool.parquet`、712,916 構造) の smiles から、Ahmed v3 の
   `casmi.chem.raw_fingerprint` (ECFP4 4096‖ECFP6 4096‖FCFP4 2048‖RDKit6 2048‖AP 2048‖TT 2048‖MACCS 167) を .venv (rdkit 2026.3.3)
   で作り、v2-pool の `fp_bits.npy` (10,226 本) で選んで packbits → `data/processed/p096/fp_ahmed/pool_v1_fp10226.npy` (行 = pool_v1 の行)。
   作れない構造 (None) は `pool_v1_fp10226_ok.npy` に False (学習の正例・decoy から外す)。
2. identity (PROP-096 §3.1 (2)、設計レビュー R12):
   (i) 対応づけ (止める): v2-pool の `pool_meta.key` = pool_v1 の key の構造から seed 0 で 2,000 を抜き、構造ごとの on-bit Jaccard
       ≥ 0.95 が 99.5% 以上 (行ずれは Jaccard 0.1〜0.3 で出る)。満たさなければ assert で落ちる
   (ii) 版の一致 (記述): 全 bit の一致率・on-bit Jaccard の中央値・構造ごとの完全一致率・block 別の外れ率。v2-pool の値を正とする
       (R と本番の候補 FP は各環境の raw_fingerprint で作るので、版差は全腕に共通のハンデで Q 固有の欠陥ではない)
3. H (保留集合、§2.1): split_v2 の fold 0-4 の構造で、np_score ≥ 0.48・[M+H]+ の実測 (label 衝突の除外行を除く。q_ok は J の query 用の旗なので使わない) がある・MSG に無い
   (`data/processed/p003/msg_keys.parquet`)・J / E180 1,572 / MB116 の key でなく、それらとの ECFP4 (2048) Tc < 0.85 の構造から、
   timsTOF の [M+H]+ を持つものを優先して seed 0 で 2,000 → `data/processed/p096/h_set.parquet` (metric_key・group_id・tims)
出力の集計: experiments/evidence/p096-prep/prep.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p096_prep.py
"""
import json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

A = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
V3CODE = os.path.join(A, 'casmi26-v3-models/code')
V2POOL = os.path.join(A, 'casmi26-v2-pool')
OUT = os.path.join(MAIN, 'processed/p096')
FPD = os.path.join(OUT, 'fp_ahmed')
EV = os.path.join(ROOT, 'experiments/evidence/p096-prep')
NB = 10226
T0 = time.time()

_chem = None
_bits = None


def _init():
    global _chem, _bits
    import importlib.util  # Ahmed の chem.py は自己完結 (numpy・rdkit だけ)。自前の casmi と package 名が衝突するのでファイルから読む
    spec = importlib.util.spec_from_file_location('ahmed_chem', os.path.join(V3CODE, 'casmi/chem.py'))
    c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
    _chem = c
    _bits = np.load(os.path.join(V2POOL, 'fp_bits.npy'))


def _fp(chunk):
    out = np.zeros((len(chunk), (NB + 7) // 8), np.uint8)
    ok = np.zeros(len(chunk), bool)
    for i, s in enumerate(chunk):
        r = _chem.raw_fingerprint(s)
        if r is None:
            continue
        out[i] = np.packbits(r[_bits])
        ok[i] = True
    return out, ok


def jacc(a, b):
    """packed の行どうしの on-bit Jaccard と全 bit 一致率。"""
    ua, ub = np.unpackbits(a, axis=1)[:, :NB].astype(bool), np.unpackbits(b, axis=1)[:, :NB].astype(bool)
    inter = (ua & ub).sum(1); uni = (ua | ub).sum(1)
    return np.where(uni > 0, inter / np.maximum(uni, 1), 1.0), (ua == ub).mean(1), ua, ub


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(FPD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    rep = {}
    bits = np.load(os.path.join(V2POOL, 'fp_bits.npy'))
    assert len(bits) == NB, len(bits)
    pool = pd.read_parquet(os.path.join(MAIN, 'processed/candidate_db/pool_v1/pool.parquet'), columns=['key', 'smiles'])
    # 1. FP
    fpath = os.path.join(FPD, 'pool_v1_fp10226.npy')
    if os.path.exists(fpath):
        fp = np.load(fpath); ok = np.load(os.path.join(FPD, 'pool_v1_fp10226_ok.npy'))
        print('既存の FP を使う', fp.shape, flush=True)
    else:
        nw = int(os.environ.get('CASMI_MAX_WORKERS', 8))
        sm = pool.smiles.tolist()
        chunks = [sm[i:i + 2000] for i in range(0, len(sm), 2000)]
        with get_context('spawn').Pool(nw, initializer=_init) as P:
            res = P.map(_fp, chunks, chunksize=1)
        fp = np.concatenate([r[0] for r in res]); ok = np.concatenate([r[1] for r in res])
        assert fp.shape[0] == len(pool)
        np.save(fpath, fp); np.save(os.path.join(FPD, 'pool_v1_fp10226_ok.npy'), ok)
        print(f'FP {fp.shape} 作れない {(~ok).sum()} {time.time() - T0:.0f}s', flush=True)
    assert ok.mean() > 0.999, f'FP を作れない構造が多い: {(~ok).mean():.4%}'
    on = np.unpackbits(fp[ok][:5000], axis=1)[:, :NB].sum(1)
    assert on.min() > 0, 'on-bit 0 の FP がある'
    rep['fp'] = dict(n=int(len(pool)), n_fail=int((~ok).sum()), onbits_median=float(np.median(on)))
    # 2. identity
    vm = pd.read_parquet(os.path.join(V2POOL, 'pool_meta.parquet'), columns=['key'])
    vfp = np.load(os.path.join(V2POOL, 'pool_fp.npy'), mmap_mode='r')
    v_idx = pd.Series(np.arange(len(vm)), index=vm.key.values)
    v_idx = v_idx[~v_idx.index.duplicated()]
    p_idx = pd.Series(np.arange(len(pool)), index=pool.key.values)
    p_idx = p_idx[~p_idx.index.duplicated()]
    common = np.intersect1d(v_idx.index.values, p_idx.index.values)
    rep['identity_n_common_key'] = int(len(common))
    print(f'key の共通 {len(common)} (v2-pool {len(vm)} / pool_v1 {len(pool)})', flush=True)
    rng = np.random.default_rng(0)
    smp = rng.choice(common, min(2000, len(common)), replace=False)
    pi, vi = p_idx[smp].values, v_idx[smp].values
    keep = ok[pi]
    pi, vi = pi[keep], vi[keep]
    J, agree, ua, ub = jacc(fp[pi], np.asarray(vfp[vi]))
    blocks = [('ecfp4', 4096), ('ecfp6', 4096), ('fcfp4', 2048), ('rdk6', 2048), ('ap', 2048), ('tt', 2048), ('maccs', 167)]
    edges = np.cumsum([0] + [n for _, n in blocks])
    bl = {}
    diff = ua != ub
    for (nm, _), a, b in zip(blocks, edges[:-1], edges[1:]):
        m = (bits >= a) & (bits < b)
        bl[nm] = dict(n_bits=int(m.sum()), struct_with_diff=float(diff[:, m].any(1).mean()), bit_diff_rate=float(diff[:, m].mean()))
    rep['identity'] = dict(n=int(len(pi)), jacc_ge095=float((J >= 0.95).mean()), jacc_median=float(np.median(J)),
                           jacc_p01=float(np.quantile(J, 0.01)), all_bit_agree=float(agree.mean()),
                           exact_struct=float((agree == 1).mean()), blocks=bl)
    print('identity', json.dumps(rep['identity'], ensure_ascii=False), flush=True)
    assert rep['identity']['jacc_ge095'] >= 0.995, f"対応づけの identity 不通過: Jaccard ≥ 0.95 が {rep['identity']['jacc_ge095']:.4f}"
    # 3. H
    g = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/groups.parquet'),
                        columns=['normalized_smiles', 'metric_key', 'group_id', 'fold', 'np_score'])
    rows = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/rows.parquet'), columns=['row', 'group_id', 'fold'])
    ex = set(pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/excluded_rows.parquet'))['row'])
    meta = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'), columns=['row', 'adduct', 'instrument_type'])
    rows = rows.merge(meta, on='row')
    rows = rows[rows.fold.isin(list('01234')) & ~rows.row.isin(ex) & (rows.adduct == '[M+H]+')]
    tims = rows.groupby('group_id').instrument_type.apply(lambda s: bool(s.astype(str).str.contains('tims', case=False).any()))
    cand = g[g.fold.isin(list('01234')) & (g.np_score >= 0.48) & g.metric_key.notna() & g.group_id.isin(tims.index)].copy()
    msg = set(pd.read_parquet(os.path.join(MAIN, 'processed/p003/msg_keys.parquet'), columns=['key']).key)
    cand = cand[~cand.metric_key.isin(msg)]
    excl_keys = set(g.loc[g.fold == 'J', 'metric_key'].dropna())
    excl_smiles = list(g.loc[g.fold == 'J', 'normalized_smiles'])
    for src in ('e180_all1572', 'mb116'):
        t = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', src, 'truth.parquet'))
        excl_keys |= set(metric.metric_key(s) for s in t.smiles)
        excl_smiles += list(t.smiles)
    cand = cand[~cand.metric_key.isin(excl_keys)]
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    efp = [gen.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in excl_smiles) if m is not None]
    cand['tims'] = cand.group_id.map(tims).astype(bool)
    cand = cand.sample(frac=1.0, random_state=0).sort_values('tims', ascending=False, kind='stable')
    picked = []
    for s, k, gid, tm in zip(cand.normalized_smiles, cand.metric_key, cand.group_id, cand.tims):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        if max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), efp)) >= 0.85:
            continue
        picked.append(dict(metric_key=k, group_id=int(gid), tims=bool(tm), smiles=s))
        if len(picked) >= 2000:
            break
    H = pd.DataFrame(picked)
    assert len(H) >= 1500, len(H)
    H.to_parquet(os.path.join(OUT, 'h_set.parquet'))
    rep['H'] = dict(n=int(len(H)), n_tims=int(H.tims.sum()), n_candidates=int(len(cand)), n_excl_keys=len(excl_keys))
    print('H', rep['H'], flush=True)
    rep['secs'] = round(time.time() - T0)
    json.dump(rep, open(os.path.join(EV, 'prep.json'), 'w'), indent=1, ensure_ascii=False)
    print('DONE', f'{time.time() - T0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
