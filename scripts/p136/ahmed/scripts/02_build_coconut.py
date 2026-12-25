"""COCONUT csv -> work/coconut_structs.parquet + work/coconut_fp_raw.npy

Standardisation: largest fragment, uncharge, drop stereo; keep 100-1500 Da and 5-150 heavy atoms.
Dedup on score key (tautomer-canonical InChIKey14) keeping the first occurrence.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi import structs

if __name__ == '__main__':
    t0 = time.time()
    src = 'data/external/coconut/coconut_csv_lite-09-2026.csv'
    df = pd.read_csv(src, usecols=['identifier', 'canonical_smiles', 'standard_inchi_key',
                                   'exact_molecular_weight', 'heavy_atom_count', 'np_likeness',
                                   'annotation_level', 'np_classifier_pathway', 'np_classifier_superclass',
                                   'np_classifier_class', 'formal_charge'])
    print('rows', len(df))
    df = df.dropna(subset=['canonical_smiles'])
    m = df.exact_molecular_weight.between(90, 1600) & df.heavy_atom_count.between(5, 160)
    df = df[m].reset_index(drop=True)
    print('after mass/size filter', len(df))
    rec, fp = structs.process_smiles(df.canonical_smiles.tolist(), workers=22, standardize=True,
                                     chunksize=32, log_every=25000, desc='coconut')
    out = df.iloc[rec.orig_index.values].reset_index(drop=True)
    out = out.rename(columns={'canonical_smiles': 'smiles_orig'})
    for c in ['smiles', 'formula', 'mass', 'n_heavy', 'key', 'rawkey']:
        out[c] = rec[c].values
    out = out[out.key.notna() & out.mass.between(100, 1500) & out.n_heavy.between(5, 150)]
    keep = ~out.key.duplicated(keep='first')
    print('after dedup on score key', keep.sum(), 'of', len(out))
    fp = fp[out.index.values[keep.values]]
    out = out[keep].reset_index(drop=True)
    out['sid'] = np.arange(len(out))
    out.to_parquet('work/coconut_structs.parquet', index=False)
    np.save('work/coconut_fp_raw.npy', fp)
    print('done', len(out), f'{time.time()-t0:.0f}s')
