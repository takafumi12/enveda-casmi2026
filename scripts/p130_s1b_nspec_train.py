import os, sys, json
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts')); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import numpy as np, pandas as pd
import p130_fit as J0
B = J0.build(); X, sel = B['X'], B['sel']
T = X[sel['delta_J']].copy(); v = T.e1__lib_nspec.fillna(0)
out = {}
for (ln, y), g in T.assign(v=v).groupby(['lane', 'y']):
    out[f'{ln}|{"pos" if y else "neg"}'] = dict(rows=len(g), gt24=int((g.v > 2.4 + 1e-9).sum()), gt35=int((g.v > 3.5).sum()), q50=round(float(g.v.median()), 2), q90=round(float(g.v.quantile(.9)), 2), mx=round(float(g.v.max()), 2))
for k, o in out.items(): print(k, o)
print('cap10 check log1p(10)=', np.log1p(10))
