"""PROP-147 段 3: lane rm の smoke の panel (6 問い = kind 5 つに 1 問いずつ + rmc1e をもう 1 問い、group_id の小さい順)。
data/processed/p147/rm/panel/{test,truth,meta}.parquet → data/processed/p147/rm/smoke/panel/ (同じ列・同じ行の写し)。
chain (scripts/p147/rm_chain.sh) が P147_RM_ROOT=p147/rm/smoke で本走と同じ経路を 6 問いで通す。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/rm_smoke_panel.py
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SRC, DST = os.path.join(PR, 'p147/rm/panel'), os.path.join(PR, 'p147/rm/smoke/panel')
M = pd.read_parquet(os.path.join(SRC, 'meta.parquet')); M['molecule_id'] = M.molecule_id.astype(str)
M = M.sort_values(['group_id', 'molecule_id'])
pick = M.groupby('kind').molecule_id.first().tolist() + [M.molecule_id[M.kind == 'rmc1e'].iloc[1]]
assert len(set(pick)) == 6, pick
os.makedirs(DST, exist_ok=True)
for n in ('test', 'truth', 'meta'):
    T = pd.read_parquet(os.path.join(SRC, f'{n}.parquet'))
    S = T[T.molecule_id.astype(str).isin(pick)]
    assert S.molecule_id.astype(str).nunique() == 6, (n, S.molecule_id.nunique())
    S.to_parquet(os.path.join(DST, f'{n}.parquet'), index=False)
    print(n, len(S), '行')
print('smoke の問い', pick)
