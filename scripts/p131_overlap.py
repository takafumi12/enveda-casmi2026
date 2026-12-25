"""PROP-131 起案の t0 の補い: c25・c27 (fuse2・metric_identity・score_key) が触る SMILES のうち、A の集合の SMILES (e1 の注入・足しで先に key を計算する) に居る割合。
NB の memo の当たり率 h25・h27 の目安 (完全一致の文字列で数える)。入力は PROP-128 の smoke の保存物 (読むだけ)。
  e2 = eng_lists.json の smiles (fuse2 の e_smis、c25 では全本数)、v = submission_pre68.csv の list (fuse2 の後の 25 本 = c25 の入力の v_smis の代理)
出力: experiments/evidence/p131-t0/overlap.json (数だけ)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p131_overlap.py
"""
import json
from pathlib import Path

import pandas as pd

WT = Path(__file__).resolve().parent.parent
SM = (WT / 'data').resolve() / 'processed/p128/smoke'
EV = WT / 'experiments/evidence/p131-t0'
out = {}
for L in ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2', 'mb32']:
    w = SM / L / 'kroot/kaggle/working'
    S = set(pd.read_parquet(w / 'p128/ctab.parquet', columns=['smiles']).smiles.dropna())
    assert S, L
    e = json.load(open(w / 'eng_lists.json'))
    e2 = [s for v in e.values() for s in (v.get('smiles') or [])]
    v = [s for x in pd.read_csv(w / 'submission_pre68.csv').smiles for s in str(x).split(';') if s and s != 'CCO']
    assert e2 and v, L
    u_e2, u_v = set(e2), set(v)
    out[L] = dict(set_uniq=len(S), e2_calls=len(e2), e2_uniq=len(u_e2), e2_in_set=round(len(u_e2 & S) / len(u_e2), 3),
                  v_calls=len(v), v_uniq=len(u_v), v_in_set=round(len(u_v & S) / len(u_v), 3),
                  union_in_set=round(len((u_e2 | u_v) & S) / len(u_e2 | u_v), 3))
EV.mkdir(parents=True, exist_ok=True)
json.dump(out, open(EV / 'overlap.json', 'w'), indent=1)
for L, x in out.items():
    print(L, x)
