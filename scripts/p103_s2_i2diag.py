"""PROP-103 段 2: tables の I2 (pool の train_sid の数 = pool ∩ train の key・sid 一致) が割れた原因を調べる診断 (1 回だけ)。
自前の train_structs と v2-pool の train_structs を列ごとに、v2 の pool_meta の train_sid の行を自前の train 表と照らす。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_i2diag.py
"""
import json, os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
V2 = MR / 'data/external/pub420/ds/casmi26-v2-pool'
mine = pd.read_parquet(MR / 'data/processed/p103/s2/tables_train/pool/train_structs.parquet')
ref = pd.read_parquet(V2 / 'train_structs.parquet')
out = dict(n_mine=len(mine), n_ref=len(ref), cols_ref=list(ref.columns), cols_mine=list(mine.columns))
n = min(len(mine), len(ref))
for c in ref.columns:
    if c in mine.columns:
        out[f'eq_{c}'] = float(np.mean(mine[c].astype(str).values[:n] == ref[c].astype(str).values[:n]))
d = np.flatnonzero(mine.key.astype(str).values[:n] != ref.key.astype(str).values[:n])
out['key_diff_n'] = int(len(d))
out['key_diff_head'] = [dict(sid=int(i), ik_m=mine.inchikey14[i], ik_r=ref.inchikey14[i] if 'inchikey14' in ref else None,
                             smi_m=mine.smiles[i], smi_r=ref.smiles[i] if 'smiles' in ref else None,
                             key_m=mine.key[i], key_r=ref.key[i]) for i in d[:8]]
pm = pd.read_parquet(V2 / 'pool_meta.parquet', columns=['key', 'src', 'train_sid', 'smiles'])
has = pm.train_sid.values >= 0
out['v2_src_counts'] = {int(k): int(v) for k, v in zip(*np.unique(pm.src.values, return_counts=True))}
out['v2_has_sid'] = int(has.sum())
for name, ts in (('mine', mine), ('ref', ref)):
    tk = set(ts.key.astype(str))
    first = ts.sort_values('sid').drop_duplicates('key').set_index('key').sid
    r = dict(n_pool_and_train=int(pm.key.isin(tk).sum()),
             sid_match=float((first.reindex(pm.key[has]).values == pm.train_sid.values[has]).mean()),
             has_sid_not_in_train=int((~pm.key[has].isin(tk)).sum()),
             in_train_no_sid=int((pm.key.isin(tk) & ~has).sum()))
    # sid が指す行の key が pool の key と同じか (規則が「最小 sid」でなく「その sid」なら)
    sk = ts.set_index('sid').key
    r['sid_row_key_eq'] = float((sk.reindex(pm.train_sid.values[has]).values == pm.key.values[has]).mean())
    out[name] = r
bad = pm[has & ~pm.key.isin(set(mine.key.astype(str)))].head(8)
out['has_sid_not_in_mine_head'] = [dict(key=r.key, sid=int(r.train_sid), smi=r.smiles, mine_key_at_sid=mine.key[int(r.train_sid)],
                                        mine_smi_at_sid=mine.smiles[int(r.train_sid)]) for r in bad.itertuples()]
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
