"""Frozen evaluation query sets for FPNet-v2 (lever 2, step 0). Deterministic (rng 2027), written once.

sets (truth = the structure's pool entry; candidates = full pool window +-10 ppm around the truth mass):
  np    : enveda-np-examples structures (fold np), timsTOF spectra only (lib 9).  np-dev / np-lock via np_split.parquet
          single = every lib-9 spectrum; merged = all lib-9 spectra of a (sid, mode) merged (= window_mrr merged)
  nplib : fold nplib (3,000 structures, NP libraries).
          single = up to 4 spectra per structure drawn uniformly from all its spectra;
          merged = per (sid, mode): the library with most spectra (tie -> lowest lib id), up to 6 of its spectra merged
  npo   : np structures' spectra from the OTHER libraries (report only), same recipe as nplib.
  molecule level (computed at eval time) = sum of the merged-query logits of a structure (all modes) -> one rank per sid.

python work/analysis/fpnet_v2/evalsets.py
"""
import os, sys
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'
os.chdir(ROOT)
import numpy as np, pandas as pd

OUT = 'work/analysis/fpnet_v2/evalq.parquet'
if os.path.exists(OUT):
    sys.exit(f'{OUT} exists (frozen) - not overwriting')
rng = np.random.default_rng(2027)
meta = pd.read_parquet('work/spec_meta.parquet', columns=['sid', 'lib', 'mode'])
meta['i'] = np.arange(len(meta))
sp = pd.read_parquet('work/split.parquet')
fold = dict(zip(sp.sid.values, sp.fold.values))
meta['fold'] = meta.sid.map(fold).fillna('train')
st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key'])
pool = pd.read_parquet('work/pool_meta.parquet', columns=['key'])
k2p = dict(zip(pool.key.values, np.arange(len(pool))))
sid2pid = dict(zip(st.sid.values, [k2p.get(k, -1) for k in st.key.values]))
nps = pd.read_parquet('work/analysis/fpnet_v2/np_split.parquet')
npsplit = dict(zip(nps.sid.values, nps.split.values))

rows = []


def add(qset, level, specs):
    s = int(meta.sid.values[specs[0]])
    rows.append(dict(qset=qset, level=level, sid=s, pid=int(sid2pid[s]), mode=int(meta['mode'].values[specs[0]]),
                     lib=int(meta.lib.values[specs[0]]), n_spec=len(specs), specs=[int(x) for x in specs]))


# np (timsTOF) -- mirrors traindata.window_mrr (single + merged by (sid, mode), spectra in index order)
n9 = meta[(meta.fold == 'np') & (meta.lib == 9)]
for i in n9.i.values:
    add('np', 'single', [i])
for (s, md), g in n9.groupby(['sid', 'mode'], sort=True):
    add('np', 'merged', list(g.i.values))


def lib_recipe(df, qset):
    for s, g in df.groupby('sid', sort=True):
        ids = g.i.values
        pick = np.sort(rng.choice(ids, min(4, len(ids)), replace=False))
        for i in pick:
            add(qset, 'single', [i])
        for md, gm in g.groupby('mode', sort=True):
            cnt = gm.groupby('lib').size()
            best = int(cnt.index[np.argmax(cnt.values)])        # first max = lowest lib id
            ids2 = gm[gm.lib == best].i.values
            m = np.sort(rng.choice(ids2, min(6, len(ids2)), replace=False))
            add(qset, 'merged', list(m))


lib_recipe(meta[meta.fold == 'nplib'], 'nplib')
lib_recipe(meta[(meta.fold == 'np') & (meta.lib != 9)], 'npo')
Q = pd.DataFrame(rows)
Q['q'] = np.arange(len(Q))
Q['npsplit'] = Q.sid.map(npsplit).fillna('')
assert (Q.pid >= 0).all()
print(Q.groupby(['qset', 'level']).agg(n=('q', 'size'), n_sid=('sid', 'nunique'), mean_spec=('n_spec', 'mean')).round(2).to_string())
Q.to_parquet(OUT, index=False)
print('wrote', OUT, len(Q))
