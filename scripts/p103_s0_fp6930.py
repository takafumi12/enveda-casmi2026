"""PROP-103 段 0 (棚卸しの s_i の材料): engine 2 の fp_bits (prvsiyan、6,930 bit) が、prvsiyan の公開の元のコード (reproduction/legacy-v2/
public_source/build_fps.py・train_fp.py: Morgan r2 4096 + r3 4096 + RDKit path maxPath 6 2048 + MACCS 167 = 10,407、全 train 構造で頻度が
[0.005, 0.995]) を train 構造に当てて出るかを数える。raw FP は p103_g0c_rawfp.py の (Ahmed の 16,551 bit の配置) から列を抜いて作る
(生成器の設定が同じ: GetMorganGenerator r2/r3 4096・GetRDKitFPGenerator 2048 maxPath 6・GenMACCSKeys)。
出力: experiments/evidence/p103-s0/fp6930.json
"""
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
G = MR / 'data/processed/p103/g0c'
COCO = MR / 'data/processed/kaggle_assets/casmi26-p071-assets/coconut-casmi26-candidates'
cols = np.r_[np.arange(0, 8192), np.arange(10240, 12288), np.arange(16384, 16551)]
assert len(cols) == 10407
ref = np.load(COCO / 'fp_bits.npy')
out = {}
for tag in ('fwd', 'r2026'):
    raw = np.load(G / f'raw_train_{tag}.npy', mmap_mode='r')
    s = np.zeros(10407)
    for i in range(0, raw.shape[0], 20000):
        s += np.unpackbits(raw[i:i + 20000], axis=1)[:, :16551][:, cols].sum(0)
    f = s / raw.shape[0]
    keep = np.where((f >= 0.005) & (f <= 0.995))[0]
    k, r = set(keep.tolist()), set(ref.tolist())
    out[tag] = dict(n_struct=int(raw.shape[0]), n_keep=len(k), n_ref=len(r), jaccard=len(k & r) / len(k | r), extra=len(k - r), missing=len(r - k))
json.dump(out, open(ROOT / 'experiments/evidence/p103-s0/fp6930.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
