"""Candidate pool = train structures U COCONUT (dedup on score key) -> work/pool_*.

pool_meta.parquet: key, smiles, formula, mass, n_heavy, src (1=train, 2=coconut, 3=both), train_sid
pool_fp.npy: packed informative bits (fp_bits.npy), rows aligned with pool_meta (sorted by mass)
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi import structs, chem

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--pcl', action='store_true'); ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    bits = np.load('work/fp_bits.npy')
    tr = pd.read_parquet('work/train_structs.parquet')
    co = pd.read_parquet('work/coconut_structs.parquet')
    tr_fp = np.load('work/train_fp_raw.npy'); co_fp = np.load('work/coconut_fp_raw.npy')
    print('train', len(tr), 'coconut', len(co))
    # train side: dedup on score key (tautomer twins) keeping first
    tr = tr[tr.key.notna()].copy()
    tr_keep = ~tr.key.duplicated(keep='first')
    trk = tr[tr_keep]
    trfp = tr_fp[trk.index.values]
    tr_keys = set(trk.key)
    co_keep = ~co.key.isin(tr_keys)
    cok = co[co_keep]; cofp = co_fp[cok.index.values]
    both = set(co.key) & tr_keys
    src_tr = np.where(trk.key.isin(both), 3, 1).astype(np.int8)
    meta = pd.DataFrame(dict(
        key=np.concatenate([trk.key.values, cok.key.values]),
        smiles=np.concatenate([trk.smiles.values, cok.smiles.values]),
        formula=np.concatenate([trk.formula.values, cok.formula.values]),
        mass=np.concatenate([trk.mass.values, cok.mass.values]).astype(np.float64),
        n_heavy=np.concatenate([trk.n_heavy.values, cok.n_heavy.values]).astype(np.int16),
        src=np.concatenate([src_tr, np.full(len(cok), 2, np.int8)]),
        train_sid=np.concatenate([trk.sid.values, np.full(len(cok), -1)]).astype(np.int64),
        np_likeness=np.concatenate([np.full(len(trk), np.nan), cok.np_likeness.values.astype(np.float64)]),
    ))
    fp_raw = np.concatenate([trfp, cofp])
    meta['tier'] = 0
    # PubChemLite annotation counts for every entry (by score key); optional PCL-only tier
    pcl = pd.read_parquet('work/pcl_structs.parquet')
    pcl_fp = np.load('work/pcl_fp_raw.npy')
    kk = pcl.key.values
    pm = dict(zip(kk, pcl.PubMed_Count.values)); pt = dict(zip(kk, pcl.Patent_Count.values)); pa = dict(zip(kk, pcl.AnnoTypeCount.values))
    meta['in_pcl'] = meta.key.isin(set(kk)).astype(np.int8)
    if a.pcl:
        new = ~pcl.key.isin(set(meta.key.values)) & pcl.key.notna()
        pn = pcl[new]
        extra = pd.DataFrame(dict(key=pn.key.values, smiles=pn.smiles.values, formula=pn.formula.values,
                                  mass=pn.mass.values.astype(np.float64), n_heavy=pn.n_heavy.values.astype(np.int16),
                                  src=np.full(len(pn), 4, np.int8), train_sid=np.full(len(pn), -1, np.int64),
                                  np_likeness=np.full(len(pn), np.nan), tier=np.ones(len(pn), np.int8),
                                  in_pcl=np.ones(len(pn), np.int8)))
        meta = pd.concat([meta, extra], ignore_index=True)
        fp_raw = np.concatenate([fp_raw, pcl_fp[new.values]])
        print('PCL-only structures added:', len(pn))
    meta['pubmed'] = meta.key.map(pm).fillna(0).astype(np.float32)
    meta['patent'] = meta.key.map(pt).fillna(0).astype(np.float32)
    meta['anno'] = meta.key.map(pa).fillna(0).astype(np.float32)
    o = np.argsort(meta.mass.values, kind='mergesort')
    meta = meta.iloc[o].reset_index(drop=True)
    fp_raw = fp_raw[o]
    print('pool', len(meta), 'src counts', meta.src.value_counts().to_dict())
    # select informative bits and repack
    out = np.zeros((len(meta), (len(bits) + 7) // 8), np.uint8)
    for s in range(0, len(meta), 50000):
        blk = structs.unpack_bits(fp_raw[s:s + 50000], bits)
        out[s:s + 50000] = np.packbits(blk, axis=1)
        print(f'  fp {s+len(blk)}/{len(meta)}', flush=True)
    meta['pid'] = np.arange(len(meta))
    meta.to_parquet(f'{a.out}/pool_meta.parquet', index=False)
    np.save(f'{a.out}/pool_fp.npy', out)
    # window statistics for held-out np structures
    split = pd.read_parquet('work/split.parquet')
    keys_np = split[split.fold == 'np'].key.values
    k2p = dict(zip(meta.key.values, meta.pid.values))
    m = meta.mass.values
    sizes = []
    for k in keys_np:
        p = k2p.get(k)
        if p is None: continue
        t = m[p]; tol = t * 10e-6
        sizes.append(np.searchsorted(m, t + tol, 'right') - np.searchsorted(m, t - tol, 'left'))
    print('np-holdout window(+-10ppm) size: median', np.median(sizes), 'p90', np.percentile(sizes, 90), 'max', max(sizes))
    print('done', f'{time.time()-t0:.0f}s')
