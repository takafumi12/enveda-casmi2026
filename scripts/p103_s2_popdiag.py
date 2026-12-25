"""PROP-103 段 2 I10 の記述: 元 (dmitrii) で引けて自前で引けない v2-pool の行 (ref_only) の知名度の大きさと、引けない理由を抜き取りで分ける。
理由: process_smiles が OK でない (元素・電荷・同位体などで pubchem_idx の外) / ±1 ppm・hform の窓が空 / 窓はあるが SMILES も key も一致しない /
窓が max_key_rows (64) を超えて key を見ていない。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_popdiag.py
"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
sys.path.insert(0, str(ROOT / 'src'))
from casmi.metric import official_key  # noqa: E402
from casmi.pubchem import OK, PubChemIndex, process_smiles  # noqa: E402

DMI = MR / 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior'
m = pd.read_parquet(MR / 'data/processed/p103/s2/tables_v2/pool/pool_meta.parquet', columns=['smiles', 'mass'])
mine = np.load(MR / 'data/processed/p103/s2/tables_v2/pop/pool_lsid.npy').astype(np.float64)
ref = np.load(DMI / 'pool_lsid.npy').astype(np.float64) + np.load(DMI / 'pool_lpmid.npy').astype(np.float64)
inr = (m.mass.values >= 157) & (m.mass.values <= 1159)
ro = np.flatnonzero((mine == 0) & (ref > 0) & inr)
out = dict(n_ref_only_inrange=int(len(ro)), ref_pop_q_ref_only={q: float(np.quantile(ref[ro], q)) for q in (0.25, 0.5, 0.75, 0.9, 0.99)},
           ref_pop_q_all_found={q: float(np.quantile(ref[ref > 0], q)) for q in (0.25, 0.5, 0.75, 0.9)},
           frac_ref_only_pop_le_1p1=float(np.mean(ref[ro] <= 1.1)))
pcx = PubChemIndex(MR / 'data/processed/pubchem_idx')
pop = np.load(MR / 'data/processed/pubchem_pop/pop.npy', mmap_mode='r')
smp = np.random.default_rng(0).choice(ro, min(400, len(ro)), replace=False)
why = {}
for i in smp:
    s = m.smiles.values[i]
    r, ss, ms, _q, hf = process_smiles(s)
    if r != OK:
        w = f'process_{r}'
    else:
        rows = pcx.window([ms], 1.0)
        rh = rows[np.asarray(pcx.hform[rows]) == hf] if len(rows) else rows
        if len(rh) == 0:
            w = 'window_empty' if len(rows) == 0 else 'hform_none'
        elif len(rh) > 64:
            w = 'gt64_key_not_checked'   # 窓の全行の key は遅すぎる (1 回目は 15 分で打ち切り)
        else:
            w = 'no_match_le64'
    why[w] = why.get(w, 0) + 1
out['why_sample400'] = why
print(json.dumps(out, indent=1, default=str))
json.dump(out, open(ROOT / 'experiments/evidence/p103-s2/pop_v2_diag.json', 'w'), indent=1, default=str)
