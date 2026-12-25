"""Unique training structures -> work/train_structs.parquet + work/train_fp_raw.npy

Per structure: normalized_smiles (as given), inchikey14 (given), score key (tautomer-canonical),
formula, exact mass, n_heavy, raw fingerprint (packed). Libraries per structure are stored as a
bitmask so the holdout split can reason about cross-library coverage.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd, pyarrow.parquet as pq
from casmi import structs

LIBS = ['enveda-180', 'pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse',
        'msdial', 'drug_plus', 'enveda-np-examples', 'masaryk']
LIB_IX = {l: i for i, l in enumerate(LIBS)}

if __name__ == '__main__':
    os.makedirs('work', exist_ok=True)
    t0 = time.time()
    t = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'ingest_lib',
                                                     'molecular_formula', 'instrument_type'])
    df = t.to_pandas()
    print('spectra', len(df))
    df['lib'] = df.ingest_lib.map(LIB_IX).astype(np.int64)
    df['is_tims'] = df.instrument_type.fillna('').str.lower().str.contains('timstof')
    g = df.groupby('inchikey14', sort=False)
    st = g.agg(smiles=('normalized_smiles', 'first'), formula_given=('molecular_formula', 'first'),
               n_spec=('lib', 'size'), n_tims=('is_tims', 'sum')).reset_index()
    libmask = g.lib.apply(lambda s: int(np.bitwise_or.reduce(1 << s.values)))
    st['libmask'] = st.inchikey14.map(libmask).astype(np.int64)
    print('unique structures', len(st), f'{time.time()-t0:.0f}s')

    rec, fp = structs.process_smiles(st.smiles.tolist(), workers=20, standardize=False, desc='train')
    st = st.iloc[rec.orig_index.values].reset_index(drop=True)
    for c in ['formula', 'mass', 'n_heavy', 'key', 'rawkey']:
        st[c] = rec[c].values
    st['sid'] = np.arange(len(st))
    st.to_parquet('work/train_structs.parquet', index=False)
    np.save('work/train_fp_raw.npy', fp)
    print('keys: raw', st.rawkey.nunique(), 'score', st.key.nunique(), 'null keys', st.key.isna().sum())
    print('formula mismatch vs given:', (st.formula != st.formula_given).mean())
    print('done', f'{time.time()-t0:.0f}s')
