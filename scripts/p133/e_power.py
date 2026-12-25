"""PROP-133 起案: C1 の線の通過確率 (130 の δ_J − δ の分子ごとの差 = per_mol9 の dJ − d の形を借りる、分子の bootstrap だけで τ なし)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p133/e_power.py"""
import sys, json
sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd
from gate_power import power
d = pd.read_parquet('data/processed/p130/s1b/per_mol9.parquet')
m = d[d.lane.str.startswith('mm2a')]; j = d[d.lane == 'jnp_c1']
o = {}
for name, x in [('mm2a', (m.dJ - m.d).values), ('jnp_c1', (j.dJ - j.d).values)]:
    for delta in [0.0, 0.005, 0.01, 0.02]:
        # 点 ≥ 0 だけの規則: CI を外すため lo の条件を常に真に (min_diff で読む)
        base = x - x.mean(); rng = np.random.default_rng(0); n = len(x)
        ms = np.array([(base + delta)[rng.integers(0, n, n)].mean() for _ in range(2000)])
        o[f'{name}_pt_ge0_d{delta}'] = float((ms >= 0).mean())
        o[f'{name}_ci_lo_gt0_d{delta}'] = power(x, delta, n_sim=2000)['pass_prob']
    o[f'{name}_se'] = float(x.std(ddof=1) / np.sqrt(len(x)))
print(json.dumps(o, indent=1))
