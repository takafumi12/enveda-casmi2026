"""PROP-147 段 4: NB の cell 51 の stk の式 (scripts/p147/make_nb.py の B51_F を exec) と学習の fit_b.stk_q が同じ値を返すかを、窓の表 7 lane
(data/processed/p136/e1_up1_m/<lane>_w.parquet、R_m の点) で全行照合する (NaN の位置も)。出力 experiments/evidence/p147-s4/stk_parity.json
usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/stk_parity.py
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fit_b as FB  # noqa: E402
import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location('p147_make_nb', os.path.join(HERE, 'make_nb.py')); MN = _iu.module_from_spec(_sp); _sp.loader.exec_module(MN)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

code = MN.B51_F[len(MN.A51_F):]
code = code[:code.index('json.dump(P147')]   # stk の式の部分だけ (健全性の記録より前)
res = {}
for l in ('ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172'):
    W = pd.read_parquet(os.path.join(FB.XR.E1W_R, f'{l}_w.parquet')); W['molecule_id'] = W.molecule_id.astype(str)
    q = FB.stk_q(W)
    g = dict(_F128=W.reset_index(drop=True), _np128=np, pd=pd, P128_FJ=dict(arm='parity'), P128_KERNEL='g')
    exec(compile(code, 'b51_stk', 'exec'), g)
    s = g['_stk147']
    same_nan = bool((np.isnan(q) == np.isnan(s)).all())
    mx = float(np.nanmax(np.abs(q - s))) if np.isfinite(q).any() else None
    res[l] = dict(rows=int(len(W)), present=round(float(np.isfinite(q).mean()), 4), same_nan=same_nan, max_abs=mx, pass_=bool(same_nan and mx == 0.0))
    print('[p147 stk_parity]', l, res[l], flush=True)
json.dump(res, open(os.path.join(FB.EV4D, 'stk_parity.json'), 'w'), indent=1)
assert all(v['pass_'] for v in res.values()), res
