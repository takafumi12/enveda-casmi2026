"""PROP-113 段 1 の準備 (.venv、CPU、rdkit 2026.3.3): XEnc の学習の表を作る。
- 構造の pool = train の構造 (casmi.metric の key) のうち J (enveda-np-examples) を抜き、同じ CalcMolFormula の構造が 2 つ以上あるもの (論点 4)
- 構造ごとの graph (原子の特徴・結合・最短距離) と Morgan FP、同じ分子式の群の中の Tanimoto の高い順 8 本 (hard)
- 問い = pool の構造ごとに train の spectrum を最大 4 本 (seed 113 固定)。peak は前駆体 + 0.5 未満を強度の上位 64 本
- val = MM2-B (p111/panels/mm2b_k0、1,180 分子、XEnc の学習外の spectrum) の群 = 正解 + 同じ分子式の pool 構造 (hard 8 + 一様 7、seed 固定)
出力: data/processed/p113/xenc/{mols.npz, mol_index.parquet, hard.npy, train_spec.npz, train_q.parquet, val_spec.npz, val_groups.parquet, prep.json}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p113_xenc_prep.py [--frac 0.01]
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p113_common as CM  # noqa: E402
from casmi.xenc_own import featurize_smiles, process_peaks, meta_ids, MAX_ATOMS  # noqa: E402

OUT = os.path.join(CM.OUT, 'xenc')
TRAIN = os.path.join(CM.MAIN, 'raw/train.parquet')
MM2B = os.path.join(CM.PR, 'p111/panels/mm2b_k0')
WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
SEED = 113


def _feat(s):
    try:
        return featurize_smiles(s)
    except Exception:
        return None


def _fp(s):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return np.packbits(g.GetFingerprintAsNumPy(m).astype(np.uint8))


def _formula(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def pmap(f, xs, cs=256):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(f, xs, chunksize=cs))


def pack_mols(feats):
    """feats: list of dict(atoms (n,7) int8, edges (e,2) int16, btype (e,) int8, spd (n,n) uint8) → 連結の配列 + ptr"""
    na = np.array([f['atoms'].shape[0] for f in feats], np.int64)
    ne = np.array([f['edges'].shape[0] for f in feats], np.int64)
    return dict(atoms=np.concatenate([f['atoms'] for f in feats]), a_ptr=np.concatenate([[0], np.cumsum(na)]),
                edges=np.concatenate([f['edges'] for f in feats]), btype=np.concatenate([f['btype'] for f in feats]),
                e_ptr=np.concatenate([[0], np.cumsum(ne)]),
                spd=np.concatenate([f['spd'].ravel() for f in feats]), s_ptr=np.concatenate([[0], np.cumsum(na * na)]),
                frag=np.concatenate([f['frag'] for f in feats]), f_ptr=np.concatenate([[0], np.cumsum([len(f['frag']) for f in feats])]))


def hard_negs(fps, formula, n_hard=8):
    """同じ分子式の群の中で Tanimoto の高い順 n_hard 本 (自分を除く、足りなければ -1)"""
    H = np.full((len(fps), n_hard), -1, np.int64)
    bits = np.unpackbits(fps, axis=1).astype(np.float32)
    cnt = bits.sum(1)
    for f, idx in pd.Series(np.arange(len(formula))).groupby(np.asarray(formula)).groups.items():
        idx = np.asarray(idx)
        if len(idx) < 2:
            continue
        B = bits[idx]
        inter = B @ B.T
        tan = inter / np.maximum(cnt[idx][:, None] + cnt[idx][None, :] - inter, 1)
        np.fill_diagonal(tan, -1)
        k = min(n_hard, len(idx) - 1)
        top = np.argsort(-tan, axis=1)[:, :k]
        H[idx, :k] = idx[top]
    return H


def pack_spec(rows):
    """rows: list of dict(mz, it, prec, add, mode, inst, ce) → 連結の配列"""
    n = np.array([len(r['mz']) for r in rows], np.int64)
    assert (n > 0).all(), 'peak 0 本の spectrum'
    return dict(mz=np.concatenate([r['mz'] for r in rows]).astype(np.float32), it=np.concatenate([r['it'] for r in rows]).astype(np.float32),
                p_ptr=np.concatenate([[0], np.cumsum(n)]), prec=np.array([r['prec'] for r in rows], np.float32),
                add=np.array([r['add'] for r in rows], np.int64), mode=np.array([r['mode'] for r in rows], np.int64),
                inst=np.array([r['inst'] for r in rows], np.int64), ce=np.array([r['ce'] for r in rows], np.float32))


def spec_row(mz, it, prec, adduct, mode, inst, ce):
    m, i = process_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec))
    a, md, ins = meta_ids(adduct, mode, inst)
    c = float(ce[0]) if ce is not None and len(ce) and np.isfinite(ce[0]) else -1.0
    return dict(mz=m, it=i, prec=float(prec), add=a, mode=md, inst=ins, ce=c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frac', type=float, default=1.0, help='問いの構造の割合 (1% の試走は 0.01、graph と hard は全部作る)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); info = dict(seed=SEED, max_atoms=MAX_ATOMS)
    rng = np.random.default_rng(SEED)
    # --- 構造の pool
    U = pd.read_parquet(os.path.join(CM.OUT, 'train_struct_formula.parquet'))
    J = U.libs.str.contains('enveda-np-examples', regex=False)
    UJ = U[~J].copy()
    L = pd.read_parquet(os.path.join(CM.PR, 'label_keys.parquet'), columns=['normalized_smiles', 'metric_key', 'parse_ok', 'n_heavy'])
    L = L[L.parse_ok & L.metric_key.isin(UJ.index)].sort_values('normalized_smiles')
    rep = L.groupby('metric_key').agg(smiles=('normalized_smiles', 'first'), n_heavy=('n_heavy', 'max'))
    UJ = UJ.join(rep, how='inner')
    UJ = UJ[UJ.n_heavy <= MAX_ATOMS]
    UJ['g2'] = UJ.formula.map(UJ.groupby('formula').size())
    P = UJ[UJ.g2 >= 2].copy()
    info.update(n_J_removed=int(J.sum()), n_pool=int(len(P)), n_formula=int(P.formula.nunique()))
    print(f'[prep] pool {len(P)} 構造 / 分子式 {P.formula.nunique()} ({time.time()-t0:.0f}s)', flush=True)
    # --- MM2-B の val の正解 (pool に無い構造も graph を作る)
    tb = pd.read_parquet(os.path.join(MM2B, 'truth.parquet'))
    tb['formula'] = pmap(_formula, list(tb.smiles), 64)
    extra = tb[~tb.key.isin(P.index)].drop_duplicates('key')
    keys = list(P.index) + list(extra.key)
    smis = list(P.smiles) + list(extra.smiles)
    feats = pmap(_feat, smis)
    fps = pmap(_fp, smis)
    bad = [k for k, f, p in zip(keys, feats, fps) if f is None or p is None]
    assert len(bad) < 0.001 * len(keys), f'graph の失敗が多い: {len(bad)}'
    ok = [i for i, (f, p) in enumerate(zip(feats, fps)) if f is not None and p is not None]
    keys = [keys[i] for i in ok]; feats = [feats[i] for i in ok]; fps = np.stack([fps[i] for i in ok])
    form = list(P.formula) + list(extra.formula); form = [form[i] for i in ok]
    in_pool = np.array([i < len(P) for i in ok])
    MI = pd.DataFrame(dict(key=keys, formula=form, in_pool=in_pool, n_atoms=[f['atoms'].shape[0] for f in feats]))
    np.savez(os.path.join(OUT, 'mols.npz'), **pack_mols(feats))
    info.update(n_graph_fail=len(bad), n_mols=len(MI))
    print(f'[prep] graph {len(MI)} ({time.time()-t0:.0f}s)', flush=True)
    # hard は pool の中だけ (val の正解は pool の外なら別に)
    pidx = np.where(MI.in_pool)[0]
    Hp = hard_negs(fps[pidx], MI.formula.values[pidx])
    H = np.full((len(MI), 8), -1, np.int64)
    H[pidx] = np.where(Hp >= 0, pidx[np.clip(Hp, 0, None)], -1)
    np.save(os.path.join(OUT, 'hard.npy'), H)
    MI.to_parquet(os.path.join(OUT, 'mol_index.parquet'))
    print(f'[prep] hard ({time.time()-t0:.0f}s)', flush=True)
    # --- val の群: 正解 + 同じ分子式の pool 構造 (Tanimoto の高い順 8 + 一様 7)
    kidx = {k: i for i, k in enumerate(MI.key)}
    pool_by_f = MI[MI.in_pool].groupby('formula').groups
    bits = np.unpackbits(fps, axis=1).astype(np.float32); cnt = bits.sum(1)
    vg = []
    for m, k, f in zip(tb.molecule_id, tb.key, tb.formula):
        if k not in kidx or f not in pool_by_f:
            continue
        cand = np.array([c for c in pool_by_f[f] if MI.key.iat[c] != k])
        if len(cand) == 0:
            continue
        ti = kidx[k]
        inter = bits[cand] @ bits[ti]
        tan = inter / np.maximum(cnt[cand] + cnt[ti] - inter, 1)
        o = np.argsort(-tan)
        hard = list(cand[o[:8]]); rest = cand[o[8:]]
        uni = list(rng.choice(rest, size=min(7, len(rest)), replace=False)) if len(rest) else []
        vg.append(dict(molecule_id=str(m), truth=ti, cands=[ti] + [int(x) for x in hard + uni]))
    VG = pd.DataFrame(vg)
    te = pd.read_parquet(os.path.join(MM2B, 'test.parquet'))
    te = te[te.molecule_id.astype(str).isin(set(VG.molecule_id))].reset_index(drop=True)
    vrows = [spec_row(a, b, c, d, e, f, g) for a, b, c, d, e, f, g in zip(te.ms2_mzs, te.ms2_normalized_intensities, te.precursor_mz, te.adduct,
                                                                         te.ionization_mode, te.instrument_type, te.collision_energy_ev)]
    np.savez(os.path.join(OUT, 'val_spec.npz'), **pack_spec(vrows))
    VG['spec_idx'] = VG.molecule_id.map(te.reset_index().groupby(te.molecule_id.astype(str))['index'].apply(list))
    VG.to_parquet(os.path.join(OUT, 'val_groups.parquet'))
    info.update(n_val_mol=int(len(VG)), n_val_spec=int(len(te)), val_grp_mean=float(VG.cands.map(len).mean()))
    print(f'[prep] val {len(VG)} 分子 / {len(te)} spectrum ({time.time()-t0:.0f}s)', flush=True)
    # --- 問い: pool の構造ごとに train の spectrum を最大 4 本
    import pyarrow.parquet as pq
    sm = pd.read_parquet(TRAIN, columns=['normalized_smiles'])
    key_of = pd.read_parquet(os.path.join(CM.PR, 'label_keys.parquet'), columns=['normalized_smiles', 'metric_key']).drop_duplicates('normalized_smiles').set_index('normalized_smiles').metric_key
    sm['key'] = sm.normalized_smiles.map(key_of)
    pool_keys = set(MI.key[MI.in_pool])
    if args.frac < 1.0:
        pk = sorted(pool_keys); pool_keys = set(rng.choice(pk, size=max(1, int(len(pk) * args.frac)), replace=False))
    sm = sm[sm.key.isin(pool_keys)]
    sm['r'] = rng.random(len(sm))
    sel = sm.sort_values('r').groupby('key').head(4).sort_index()
    rows, qkeys = [], []
    pf = pq.ParquetFile(TRAIN); off = 0; seli = set(sel.index)
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type', 'collision_energy_ev']
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        want = [i for i in range(off, off + n) if i in seli]
        if want:
            T = pf.read_row_group(rg, columns=cols).to_pandas()
            for i in want:
                r = T.iloc[i - off]
                rows.append(spec_row(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, r.ionization_mode, r.instrument_type, r.collision_energy_ev))
                qkeys.append(sel.key.at[i])
        off += n
        print(f'[prep] train rg {rg} ({len(rows)} spectrum, {time.time()-t0:.0f}s)', flush=True)
    np.savez(os.path.join(OUT, 'train_spec.npz'), **pack_spec(rows))
    Q = pd.DataFrame(dict(key=qkeys)); Q['mol'] = Q.key.map(kidx).astype(np.int64)
    Q.to_parquet(os.path.join(OUT, 'train_q.parquet'))
    info.update(frac=args.frac, n_query_spec=int(len(Q)), n_query_struct=int(Q.key.nunique()), secs=round(time.time() - t0))
    json.dump(info, open(os.path.join(OUT, 'prep.json'), 'w'), indent=1)
    print('[prep] DONE', json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
