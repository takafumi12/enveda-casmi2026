"""PubChemLite (CC BY 4.0) -> work/pcl_structs.parquet + work/pcl_fp_raw.npy (annotation counts kept)."""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi import structs

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    t0 = time.time()
    src = 'data/external/pubchemlite/PubChemLite_CCSbase_20260828.csv'
    cols = ['Identifier', 'FirstBlock', 'PubMed_Count', 'Patent_Count', 'MolecularFormula', 'SMILES', 'MonoisotopicMass',
            'AnnoTypeCount', 'AgroChemInfo', 'BioPathway', 'DrugMedicInfo', 'FoodRelated', 'PharmacoInfo', 'SafetyInfo',
            'ToxicityInfo', 'KnownUse', 'DisorderDisease', 'Identification']
    df = pd.read_csv(src, usecols=cols)
    print('rows', len(df))
    df = df.dropna(subset=['SMILES'])
    df = df[df.MonoisotopicMass.between(90, 1600)].reset_index(drop=True)
    print('after mass filter', len(df))
    rec, fp = structs.process_smiles(df.SMILES.tolist(), workers=a.workers, standardize=True, chunksize=32,
                                     log_every=25000, desc='pcl')
    out = df.iloc[rec.orig_index.values].reset_index(drop=True).rename(columns={'SMILES': 'smiles_orig'})
    for c in ['smiles', 'formula', 'mass', 'n_heavy', 'key', 'rawkey']:
        out[c] = rec[c].values
    out = out[out.key.notna() & out.mass.between(100, 1500) & out.n_heavy.between(5, 150)]
    keep = ~out.key.duplicated(keep='first')
    fp = fp[out.index.values[keep.values]]; out = out[keep].reset_index(drop=True)
    out['sid'] = np.arange(len(out))
    out.to_parquet('work/pcl_structs.parquet', index=False); np.save('work/pcl_fp_raw.npy', fp)
    print('done', len(out), f'{time.time()-t0:.0f}s')
