"""PROP-129 p129-web-check の W3 (I2) の記述: Web の ctab の s (8 seed の z の平均) を手元で raw_<seed> から c129.agg で計算し直し、8 ULP の線を外れた行の |s| と差を出す (smoke の visible も同じ式で)。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129_web_sover.py
"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.dont_write_bytecode = True
from c129 import agg
out = {}
for nm, w in (('web', '/path/to/enveda/data/processed/p129/web/kroot'), ('smoke_visible', '/path/to/enveda/data/processed/p129/smoke/visible/kroot/kaggle/working')):
    T = pd.read_parquet(f'{w}/p129/ctab.parquet')
    mcol = 'molecule_id' if 'molecule_id' in T else 'm'
    seeds = [7, 17, 27, 37, 47, 57, 67, 77]
    P = np.array([T[f'raw_{s}'].values for s in seeds])
    s, r = agg.agg_scores('lambdarank', T[mcol].astype(str).values, P)
    d = np.abs(s - T.s.values); u = np.spacing(np.maximum(np.abs(s), np.abs(T.s.values)))
    ov = d > 8 * u
    # ULP of the intermediate scale (max |z| in the molecule's rows ~ order 1)
    out[nm] = dict(n=int(len(T)), n_over=int(ov.sum()), max_abs=float(d.max()), over_abs_s=[float(abs(x)) for x in T.s.values[ov]],
                   over_diff=[float(x) for x in d[ov]], over_ulp=[float(x) for x in (d[ov] / u[ov])], max_ulp_of_1=float(d.max() / np.spacing(1.0)))
print(json.dumps(out))
json.dump(out, open('experiments/evidence/p129-web-check/identity/s_over.json', 'w'), indent=1)
