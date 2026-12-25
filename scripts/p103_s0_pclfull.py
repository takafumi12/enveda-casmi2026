"""PROP-103 段 0 (棚卸しの s_i の材料): engine 2 の PCL の FP (pubchemlite_fp.npy、385,760 行) を、自前のコード (src/casmi/channels/pubfp.py の
fingerprints_pub、prvsiyan の 6,930 bit) で全行作り直して、ファイルと行ごとに一致するかを数える (p084-g0 は 2,000 行の抜き取りだった)。
出力: experiments/evidence/p103-s0/pcl_full.json
usage: CASMI_MAX_WORKERS=15 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s0_pclfull.py
"""
import hashlib, json, os, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from casmi.channels.pubfp import fingerprints_pub  # noqa: E402

MR = Path(os.path.realpath(ROOT / 'data')).parent
PCL = MR / 'data/processed/kaggle_assets/casmi26-pcl'
COCO = MR / 'data/processed/kaggle_assets/casmi26-p071-assets/coconut-casmi26-candidates'
if __name__ == '__main__':
    m = pickle.load(open(PCL / 'pubchemlite_meta.pkl', 'rb'))
    smi = list(m['smiles']); assert len(smi) > 0
    theirs = np.load(PCL / 'pubchemlite_fp.npy')
    mine = fingerprints_pub(smi, np.load(COCO / 'fp_bits.npy'))
    assert mine.shape == theirs.shape, (mine.shape, theirs.shape)
    eq = (mine == theirs).all(1)
    out = dict(n=len(smi), row_identical=float(eq.mean()), n_diff=int((~eq).sum()),
               array_sha_equal=hashlib.sha256(mine.tobytes()).hexdigest() == hashlib.sha256(theirs.tobytes()).hexdigest(),
               bit_diff_total=int(np.unpackbits(mine[~eq] ^ theirs[~eq], axis=1).sum()) if (~eq).any() else 0)
    json.dump(out, open(ROOT / 'experiments/evidence/p103-s0/pcl_full.json', 'w'), indent=1)
    print(out)
