"""PROP-052 の記述 (判定に使わない): 案 2 の装置をそろえた版 (異性体の参照から timsTOF を除く) と層・兄弟の内訳。
出力: experiments/evidence/p052/extra.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p052_extra.py
"""
import json, os, pickle, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p052_read import boot, layer_non, OUTD, EV  # noqa: E402

tasks = {t['molecule_id']: t for t in pickle.load(open(os.path.join(OUTD, 'tasks.pkl'), 'rb'))}
out = {}
for sfx in ('', '_notims'):
    sm = pd.read_parquet(os.path.join(EV, f'sim_per_molecule{sfx}.parquet'))
    q = sm[sm.qv.isin(['non', 'pos'])].copy()
    q['layer'] = [layer_non(';'.join(tasks[i]['groups']['non' if r == 'paired' else 'pos'].adduct)) for i, r in zip(q.molecule_id, q.role)]
    qq = q[q.own_mod_nsib_auc.notna() & q.f100_nsib_auc.notna()]
    d = dict(n=len(qq), auc_mod=round(float(qq.own_mod_nsib_auc.mean()), 4), ci=boot(qq.own_mod_nsib_auc),
             auc_f100=round(float(qq.f100_nsib_auc.mean()), 4), diff_ci=boot(qq.own_mod_nsib_auc - qq.f100_nsib_auc),
             n_iso_med=float(qq.n_iso.median()), iso_inst_tims=round(float(np.mean([x.split(';').count('timsTOF') / max(1, len(x.split(';'))) for x in q.iso_inst])), 3))
    for (L, role), s in qq.groupby(['layer', 'role']):
        d[f'{L}_{role}'] = dict(n=len(s), auc_mod=round(float(s.own_mod_nsib_auc.mean()), 3), auc_f100=round(float(s.f100_nsib_auc.mean()), 3),
                                top1_mod=round(float(s.own_mod_nsib_top1.mean()), 3), ci=boot(s.own_mod_nsib_auc) if len(s) > 1 else None)
    s = qq[qq.role == 'main']
    d['noMH'] = dict(n=len(s), auc_mod=round(float(s.own_mod_nsib_auc.mean()), 3), ci=boot(s.own_mod_nsib_auc),
                     auc_f100=round(float(s.f100_nsib_auc.mean()), 3), own_sim_med=round(float(s.own_mod_sim.median()), 3),
                     iso_sim_med=round(float(s.iso_mod_sim_med.median()), 3))
    s = qq[qq.role == 'paired']
    d['paired'] = dict(n=len(s), auc_mod=round(float(s.own_mod_nsib_auc.mean()), 3), ci=boot(s.own_mod_nsib_auc),
                       auc_f100=round(float(s.f100_nsib_auc.mean()), 3))
    out[f'case2{sfx or "_main"}'] = d
sm = pd.read_parquet(os.path.join(EV, 'sim_per_molecule.parquet'))
sb = sm[sm.qv.isin(['non', 'pos']) & (sm.n_sib > 0) & sm.own_mod_sim.notna()]
out['siblings'] = dict(n=len(sb), own_sim_med=round(float(sb.own_mod_sim.median()), 3), sib_sim_med=round(float(sb.sib_mod_sim_med.median()), 3),
                       nsib_sim_med=round(float(sb.iso_mod_sim_med.median()), 3), own_vs_sib_auc=round(float(sb.own_mod_sib_auc.mean()), 3),
                       sib_vs_nsib_higher=int((sb.sib_mod_sim_med > sb.iso_mod_sim_med).sum()))
json.dump(out, open(os.path.join(EV, 'extra.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
