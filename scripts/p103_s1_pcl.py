"""[PROP-103 段 1 O8] engine 2 の PubChemLite (franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints、385,760 行、作るコード無し) を
cosmicbe の CSV (pubchemlite_filtered.csv: smiles・inchikey14・mass、445,038 行) から自前で作る。

規則 (10-25 に元のファイルと照らして決めた、scratchpad の探索):
  CSV の行のうち inchikey14 が COCONUT bank の key (--coco) に無い行 → RDKit 2026.3.3 で SMILES が読めない行を落とす (元は 12 行、
  超原子価のハロゲン等) → (mass, inchikey14) の辞書順に並べる。SMILES・mass は CSV の値をそのまま (mass は SMILES から計算し直さない)。
  FP は engine 2 の 6,930 bit (src/casmi/channels/pubfp.fingerprints_pub)。
出力: data/processed/p103/o8/<name>/casmi26-pubchemlite-cc0-candidate-fingerprints/{pubchemlite_meta.pkl, pubchemlite_fp.npy, pubchemlite_mass.npy}・stats.json
identity (--check、--coco が元の bank のとき): 元のファイルと行・順・SMILES・mass・FP の一致 → experiments/evidence/p103-s1/o8_identity_<name>.json
usage: CASMI_MAX_WORKERS=15 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s1_pcl.py --name orig_coco --check
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
MAIN = Path(os.path.realpath(ROOT / 'data'))
CSV = MAIN / 'external/pubchemlite_cosmicbe/files/pubchemlite_filtered.csv'
ORIG = MAIN / 'external/pubchemlite_fa/files'
COCO = MAIN / 'processed/kaggle_assets/casmi26-p071-assets/coconut-casmi26-candidates'
OUT = MAIN / 'processed/p103/o8'
EV = ROOT / 'experiments/evidence/p103-s1'
DS = 'casmi26-pubchemlite-cc0-candidate-fingerprints'


def _ok(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    return Chem.MolFromSmiles(s) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--coco', default=str(COCO / 'coco_meta.pkl'), help='除く key の COCONUT bank の meta (pickle の keys)')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    from multiprocessing import get_context
    from casmi.channels.pubfp import fingerprints_pub
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    t0 = time.time()
    coco = set(map(str, pickle.load(open(a.coco, 'rb'))['keys']))
    assert len(coco) > 100000, len(coco)
    csv = pd.read_csv(CSV)
    assert len(csv) > 400000 and csv.inchikey14.is_unique
    rest = csv[~csv.inchikey14.isin(coco)].reset_index(drop=True)
    with get_context('spawn').Pool(workers) as p:
        ok = np.array(p.map(_ok, list(rest.smiles), chunksize=2000))
    dropped = rest.loc[~ok, 'inchikey14'].tolist()
    rest = rest[ok].sort_values(['mass', 'inchikey14']).reset_index(drop=True)
    bits = np.load(COCO / 'fp_bits.npy')
    fp = fingerprints_pub(list(rest.smiles), bits, workers=workers)
    assert fp.shape == (len(rest), 867) and fp.any(1).mean() > 0.99
    mass = rest.mass.values.astype(np.float64)
    dd = OUT / a.name / DS
    dd.mkdir(parents=True, exist_ok=True)
    meta = dict(keys=list(rest.inchikey14), smiles=list(rest.smiles), nbits=6930)
    pickle.dump(meta, open(dd / 'pubchemlite_meta.pkl', 'wb'))
    np.save(dd / 'pubchemlite_fp.npy', fp)
    np.save(dd / 'pubchemlite_mass.npy', mass)
    st = dict(csv_rows=len(csv), not_in_coco=int(len(ok)), rdkit_unparsable=dropped, rows=len(rest), coco=a.coco, n_coco_keys=len(coco),
              order='(mass, inchikey14)', sec=round(time.time() - t0, 1))
    json.dump(st, open(OUT / a.name / 'stats.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != 'rdkit_unparsable'}, ensure_ascii=False), flush=True)
    if not a.check:
        return
    om = pickle.load(open(ORIG / 'pubchemlite_meta.pkl', 'rb'))
    omass = np.load(ORIG / 'pubchemlite_mass.npy'); ofp = np.load(ORIG / 'pubchemlite_fp.npy')
    B = list(map(str, om['keys']))
    same_len = len(B) == len(meta['keys'])
    out = dict(n_mine=len(meta['keys']), n_theirs=len(B), keys_order_equal=same_len and B == meta['keys'],
               smiles_equal=same_len and list(om['smiles']) == meta['smiles'],
               mass_equal=bool(same_len and np.array_equal(omass, mass)),
               fp_equal=bool(same_len and np.array_equal(ofp, fp)), n_dropped_unparsable=len(dropped), stats_mine=st)
    out['row_identical'] = bool(out['keys_order_equal'] and out['smiles_equal'] and out['mass_equal'] and out['fp_equal'])
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / f'o8_identity_{a.name}.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'stats_mine'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
