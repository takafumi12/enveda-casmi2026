"""Structure-level holdout split + informative fingerprint bit selection.

Holdout groups (never seen by the spectrum->fingerprint model):
  np     : all enveda-np-examples structures (timsTOF natural products, closest to test)
  nplib  : random structures with spectra in the NP libraries (riken/gnps/massbank/mona/...)
  syn    : random enveda-180-only structures (timsTOF, synthetic)
  plusk  : random pluskal_ms2 structures (Orbitrap bioactives)
Everything else: train.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi import structs

LIBS = ['enveda-180', 'pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse',
        'msdial', 'drug_plus', 'enveda-np-examples', 'masaryk']
NP_LIBS = ['riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'masaryk']

if __name__ == '__main__':
    rng = np.random.default_rng(2026)
    st = pd.read_parquet('work/train_structs.parquet')
    mask = st.libmask.values
    bit = {l: 1 << i for i, l in enumerate(LIBS)}
    is_np = (mask & bit['enveda-np-examples']) > 0
    in_nplib = np.zeros(len(st), bool)
    for l in NP_LIBS:
        in_nplib |= (mask & bit[l]) > 0
    e180_only = mask == bit['enveda-180']
    in_plusk = (mask & bit['pluskal_ms2']) > 0
    fold = np.array(['train'] * len(st), dtype=object)
    fold[is_np] = 'np'
    cand = np.where(in_nplib & ~is_np)[0]
    fold[rng.choice(cand, 3000, replace=False)] = 'nplib'
    cand = np.where(e180_only)[0]
    fold[rng.choice(cand, 1500, replace=False)] = 'syn'
    cand = np.where(in_plusk & (fold == 'train'))[0]
    fold[rng.choice(cand, 600, replace=False)] = 'plusk'
    # structures sharing a score key with a holdout structure must be held out too (tautomer twins)
    hold_keys = set(st.key.values[fold != 'train'])
    twin = (fold == 'train') & st.key.isin(hold_keys).values
    fold[twin] = 'twin'
    st['fold'] = fold
    print(st.fold.value_counts())
    st[['sid', 'inchikey14', 'key', 'fold']].to_parquet('work/split.parquet', index=False)

    fp = np.load('work/train_fp_raw.npy')
    bits = structs.select_bits(fp, lo=0.005, hi=0.995, sample=200000)
    np.save('work/fp_bits.npy', bits)
    print('informative bits', len(bits))
