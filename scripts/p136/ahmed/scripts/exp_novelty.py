"""How does channel performance depend on structural novelty (max Tanimoto of the held-out
structure to any training-fold structure)?  Bins per regime."""
import os, sys, glob, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd, torch
from casmi.ranker import mrr_at

ap = argparse.ArgumentParser(); ap.add_argument('--rows', default='work/sim2/rows'); a = ap.parse_args()
sys.argv = ['x']
exec(open(os.path.join(os.path.dirname(__file__), '08_train_ranker.py')).read().split('def main')[0])
X, y, g, meta, feats = load_rows(a.rows)
split = pd.read_parquet('work/split.parquet')
tfp = np.load('work/train_fp_sel.npy'); nbits = int(np.load('work/fp_bits.npy').shape[0])
fold = split.fold.values
tr_idx = np.where(fold == 'train')[0]; ho_idx = np.where(fold != 'train')[0]
dev = 'cuda'
def unpack(idx):
    return torch.from_numpy(np.unpackbits(tfp[idx], axis=1)[:, :nbits]).to(dev).float()
H = unpack(ho_idx); hs = H.sum(1)
maxtan = np.zeros(len(ho_idx)); t0 = time.time()
for s in range(0, len(tr_idx), 20000):
    T = unpack(tr_idx[s:s + 20000]); ts = T.sum(1)
    inter = H @ T.T
    tan = inter / (hs[:, None] + ts[None, :] - inter + 1e-9)
    maxtan = np.maximum(maxtan, tan.max(1).values.cpu().numpy())
    del T, inter, tan
print(f'max-Tanimoto computed for {len(ho_idx)} holdout structures ({time.time()-t0:.0f}s)')
mt = dict(zip(split.sid.values[ho_idx], maxtan))
meta['maxtan'] = meta.sid.map(mt)
print(meta.groupby('fold').maxtan.describe()[['mean', '25%', '50%', '75%']])
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
meta['bin'] = pd.cut(meta.maxtan, bins, right=False)
for name in ['fz', 'ap', 'lib_max', 'fr_int', 'sf_int']:
    meta['rr'] = mrr_at(X[:, feats.index(name)].astype(np.float64), y, g)
    tab = meta[meta.regime.isin(['c1', 'c2'])].groupby(['regime', 'bin'], observed=True).rr.agg(['mean', 'size']).round(3)
    print(f'\n== {name}\n' + tab.to_string())
np.save('work/holdout_maxtan.npy', np.stack([split.sid.values[ho_idx], maxtan]))
