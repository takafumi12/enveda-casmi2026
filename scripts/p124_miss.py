"""PROP-124 (C): 新しい e2 の list で増えた GL/ICE の点の欠け (miss_c19・miss_gl2) が v5_J−′ − v5_J− にどれだけ効くかの感度。

腕 (xf / f0〜f4) と腕 base (= v5_J−、床 0) の再生の rows.parquet を分子で突き合わせ、
「腕で新たに欠けた分子」の ΔRR の和と、それを除いた ΔRR、段 (v4 → c19 → xf → post) ごとの差を出す。
出力: experiments/evidence/p124-c/miss_c19.json (読むだけ、p123 の保存物は触らない)。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path('data/processed/p124/p114/replay')
OUT = Path('experiments/evidence/p124-c/miss_c19.json')
LANES = {'j_c1np': ['xf'], 'j_c1x': ['f0', 'f1', 'f2', 'f3', 'f4'],
         'mm2a_0': ['f0', 'f1', 'f2', 'f3', 'f4'], 'mm2a_1': ['f0', 'f1', 'f2', 'f3', 'f4'], 'mm2a_2': ['f0', 'f1', 'f2', 'f3', 'f4']}


def load(spec):
    d = pd.read_parquet(R / spec / 't0' / 'rows.parquet')
    d = d[d.arm == 'promote_rel_x1.0'].set_index('molecule_id')
    assert len(d) > 0, spec
    return d


def rr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1 / np.clip(r, 1, None), 0.0)


out = {}
for lane, arms in LANES.items():
    b = load(f'v5jp_{lane}_base')
    n = len(b)
    out[lane] = {}
    for a in arms:
        x = load(f'v5jp_{lane}_{a}')
        assert set(x.index) == set(b.index), (lane, a)
        x = x.loc[b.index]
        dlt = rr(x.r_post) - rr(b.r_post)
        newmiss = ((x.miss_c19 | x.miss_gl2) & ~(b.miss_c19 | b.miss_gl2)).values
        keep = ~newmiss
        out[lane][a] = dict(
            n=n, n_changed=int((dlt != 0).sum()), n_down=int((dlt < 0).sum()), n_newmiss=int(newmiss.sum()),
            n_changed_and_newmiss=int(((dlt != 0) & newmiss).sum()),
            d=float(dlt.mean()), d_from_newmiss=float(dlt[newmiss].sum() / n), d_excl_newmiss=float(dlt[keep].mean()),
            stage=dict(v4=float((rr(x.r_v4) - rr(b.r_v4)).mean()), c19=float((rr(x.r_c19) - rr(b.r_c19)).mean()),
                       xf=float((rr(x.r_xf) - rr(b.r_xf)).mean()), post=float(dlt.mean())))
        print(lane, a, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[lane][a].items() if k != 'stage'}),
              {k: round(v, 4) for k, v in out[lane][a]['stage'].items()}, flush=True)
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print('wrote', OUT)
