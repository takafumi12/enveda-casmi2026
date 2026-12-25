"""DreamsFP checkpoint -> casmi.fpnet.ModelBank (mixed with an FPNet) and window scoring sanity.
python work/analysis/dreams_ft/test_modelbank.py <dreams_fp.pt>"""
import os, sys
ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT)
sys.path.insert(0, 'src'); sys.path.insert(0, 'work/analysis/dreams_ft'); sys.path.insert(0, 'work/analysis/fpnet_v2')
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
from casmi import fpnet
import dreams_model as dm
ck = sys.argv[1]
dm.patch_fpnet_load_model()
mb = fpnet.ModelBank(['work/fpnet_a.pt', ck])
print('ModelBank types:', [type(m).__name__ for m in mb.models], 'nbits', mb.nbits)
meta = pd.read_parquet('work/spec_meta.parquet', columns=['sid', 'mode', 'precursor_mz', 'adduct_ix', 'ce_mean', 'ce_n', 'lib'])
off = np.load('work/spec_off.npy'); MZ = np.load('work/spec_mz.npy', mmap_mode='r'); IT = np.load('work/spec_it.npy', mmap_mode='r')
ids = np.where(meta.lib.values == 9)[0][:40]
items = []
for i in ids:
    pm, pi = fpnet.prep_peaks(MZ[off[i]:off[i + 1]], IT[off[i]:off[i + 1]], meta.precursor_mz.values[i])
    ce = meta.ce_mean.values[i]
    items.append(dict(mz=pm, it=pi, prec=float(meta.precursor_mz.values[i]), adduct_ix=int(meta.adduct_ix.values[i]),
                      ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                      n_merged=max(1, int(meta.ce_n.values[i])), mode=float(meta['mode'].values[i])))
z, el = mb.logits_el(items)
print('ensemble logits', z.shape, el.shape, 'finite', bool(np.isfinite(z).all()), 'modes', np.unique(meta['mode'].values[ids]))
solo = fpnet.ModelBank([ck]).logits_el(items)[0]
fa = fpnet.ModelBank(['work/fpnet_a.pt']).logits_el(items)[0]
print('ensemble == mean(FPNet A, DreamsFP):', float(np.abs(z - (solo + fa) / 2).max()))
