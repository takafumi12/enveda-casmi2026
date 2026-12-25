"""PROP-129 段 3: 守りの発火の割合を手元の再生で lane ごとに数える (smoke の jnp_c1 の 発火 0.760 > 0.6 の読み)。
束 (deltaLR, θ 1.8128) と δ (delta, θ 1.954) を p129/pred の 8 本 × p129/feat の表で。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p129_fire_local.py
"""
import sys, os, json, pickle
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import numpy as np, pandas as pd
import c127
from c129 import agg
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
seeds = [7,17,27,37,47,57,67,77]
TH = {'deltaLR': 1.8128227180148817, 'delta': 1.954}
for lane in ['jnp_c1', 'j_c1np', 'j_c1x', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32']:
    fp = os.path.join(PR, 'p129/feat', f'{lane}.parquet')
    if not os.path.exists(fp):
        continue
    F = pd.read_parquet(fp, columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'A_a_rank', 'e1_rank'])
    F['molecule_id'] = F.molecule_id.astype(str)
    out = [lane, F.molecule_id.nunique()]
    for arm, th in TH.items():
        try:
            P = np.array([pickle.load(open(os.path.join(PR, 'p129/pred', f'{arm}_s{sd}.pkl'), 'rb'))['P'][lane] for sd in seeds])
        except Exception as e:
            out.append(f'{arm}:NA {e!r}'[:60]); continue
        obj = 'lambdarank' if arm == 'deltaLR' else 'binary'
        s, r = agg.agg_scores(obj, F.molecule_id.values, P)
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                              e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool), smiles=F.smiles.values, _row=np.arange(len(F))))
        Rt = c127.ranked_table(D, drop_nosmiles=True)
        G, info = c127.guard(Rt, th)
        out.append(f'{arm} fire {info.fire.mean():.3f} (n {int(info.fire.sum())}/{len(info)})')
    print(*out, sep=' | ')
