"""Lonely-c3/c2 neighbour lists for all np + nplib structures (track C, item 2).

For every np/nplib structure: all other train_structs entries with 10,226-bit (selected-bit) Tanimoto >= 0.55
(long format, with the neighbour's fold so consumers can restrict to train-fold relatives).
GPU fp16 matmul in chunks (inference-only, < 1.5 GB VRAM).

Outputs (work/analysis/class3_v2/):
  lonely_neighbours.parquet : sid, fold, nb_sid, nb_fold, tan            (tan >= 0.55, nb_sid != sid)
  lonely_structs.parquet    : sid, fold, n85/n70/n55 (train-fold neighbours), n85_all/..., maxtan_train, maxtan_all
"""
import os, sys, time
R = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(R)
import numpy as np, pandas as pd, torch

OUT = 'work/analysis/class3_v2'
t0 = time.time()
split = pd.read_parquet('work/split.parquet')
fold_of = split.fold.values                       # indexed by sid (sid == row, checked below)
assert (split.sid.values == np.arange(len(split))).all()
sids = np.sort(split.sid.values[split.fold.isin(['np', 'nplib'])])
tfp = np.load('work/train_fp_sel.npy', mmap_mode='r'); nbits = int(np.load('work/fp_bits.npy').shape[0])
assert len(tfp) == len(split)
dev = 'cuda'
H = torch.from_numpy(np.unpackbits(np.asarray(tfp[sids]), axis=1)[:, :nbits]).to(dev).half(); hs = H.float().sum(1)
rows_q, rows_n, rows_t = [], [], []
CH = 20000
for s0 in range(0, len(tfp), CH):
    T = torch.from_numpy(np.unpackbits(np.asarray(tfp[s0:s0 + CH]), axis=1)[:, :nbits]).to(dev).half()
    ts = T.float().sum(1)
    inter = (H @ T.T).float()
    tan = inter / (hs[:, None] + ts[None, :] - inter + 1e-9)
    qi, tj = torch.where(tan >= 0.55)
    tv = tan[qi, tj]
    qi = qi.cpu().numpy(); tj = tj.cpu().numpy() + s0; tv = tv.cpu().numpy()
    keep = sids[qi] != tj
    rows_q.append(sids[qi[keep]]); rows_n.append(tj[keep]); rows_t.append(tv[keep])
    del T, inter, tan
print(f'tanimoto done {time.time()-t0:.0f}s, peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
D = pd.DataFrame(dict(sid=np.concatenate(rows_q).astype(np.int32), nb_sid=np.concatenate(rows_n).astype(np.int32),
                      tan=np.concatenate(rows_t).astype(np.float32)))
D['fold'] = fold_of[D.sid.values]; D['nb_fold'] = fold_of[D.nb_sid.values]
D = D.sort_values(['sid', 'tan'], ascending=[True, False])[['sid', 'fold', 'nb_sid', 'nb_fold', 'tan']].reset_index(drop=True)
D.to_parquet(f'{OUT}/lonely_neighbours.parquet', index=False)
S = pd.DataFrame(dict(sid=sids, fold=fold_of[sids]))
tr = D[D.nb_fold == 'train']
for T, nm in [(0.85, '85'), (0.70, '70'), (0.55, '55')]:
    S[f'n{nm}'] = S.sid.map(tr[tr.tan >= T].groupby('sid').size()).fillna(0).astype(int)
    S[f'n{nm}_all'] = S.sid.map(D[D.tan >= T].groupby('sid').size()).fillna(0).astype(int)
S['maxtan_train'] = S.sid.map(tr.groupby('sid').tan.max()).fillna(0.0)
S['maxtan_all'] = S.sid.map(D.groupby('sid').tan.max()).fillna(0.0)
S.to_parquet(f'{OUT}/lonely_structs.parquet', index=False)
print(len(D), 'pairs;', f'{time.time()-t0:.0f}s')
print(S.groupby('fold')[['n85', 'n70', 'n55', 'n85_all', 'maxtan_train']].describe().T.round(2).to_string())
for f in ('np', 'nplib'):
    s = S[S.fold == f]
    print(f, 'share with >=1 train-fold neighbour: T.85 %.3f  T.70 %.3f  T.55 %.3f' % ((s.n85 > 0).mean(), (s.n70 > 0).mean(), (s.n55 > 0).mean()))
