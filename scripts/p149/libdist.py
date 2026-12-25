"""PROP-149 考察レビュー 3 巡目 T2・T4 (記述だけ、判定を替えない)。

T2: 印の無い分子の lib の最大の分布を EV1 (1,571 分子のうち lib の最大 < 0.7) と mm2a (smoke の 2 区画、手元の feat_r で印の無い分子) で並べ、
    mm2a の帯ごとに NB で印になった数も数える (resim.py の near の q_on_far がどの台から測られ、EV1 のどの台に当てられるか)。
T4: NB で印になった分子 (手元は印なし) の手元の lib の最大・NB の lib の最大、NB で lib が最大の行の mkey が手元の A に在るか・在れば手元の lib。
出力: experiments/evidence/p149-lb2/libdist.json (集計と分子ごとの lib の値だけ。分子 id は書かない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p149/libdist.py
"""
import json, os, sys
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, 'src'))
from casmi import popprobe  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(WT, 'data')), 'processed')
OUT = os.path.join(WT, 'experiments/evidence/p149-lb2/libdist.json')
BINS = [('lib=0', 0.0, 0.0), ('(0,0.2]', 0.0, 0.2), ('(0.2,0.3]', 0.2, 0.3), ('(0.3,0.4]', 0.3, 0.4), ('(0.4,0.5)', 0.4, 0.5),
        ('[0.5,0.6)', 0.5, 0.6), ('[0.6,0.7)', 0.6, 0.7)]


def binof(x):
    if x <= 1e-9:          # EV1 に lib の最大が 1e-15 程度の数値上の 0 が 21 分子ある (0 と同じに数える)
        return 'lib=0'
    for nm, lo, hi in BINS[1:]:
        lo_ok = x >= lo if nm.startswith('[') else x > lo
        hi_ok = x <= hi if nm.endswith(']') else x < hi
        if lo_ok and hi_ok:
            return nm
    raise AssertionError(x)


def counts(v):
    c = {nm: 0 for nm, _, _ in BINS}
    for x in v:
        c[binof(float(x))] += 1
    return c


res = {'note': __doc__.strip(), 'bins': [b[0] for b in BINS]}
# EV1: resim.py と同じ定義 (ev1_e1alone の 1,571 分子、feat_r の lib の最大、無い分子は 0)
F = pd.read_parquet(os.path.join(PR, 'p136/feat_r/ev1.parquet'), columns=['molecule_id', 'lib']); F['molecule_id'] = F.molecule_id.astype(str)
L = pd.read_parquet(os.path.join(PR, 'p136/s3_e1alone/ev1_e1alone.parquet'), columns=['molecule_id']); L['molecule_id'] = L.molecule_id.astype(str)
assert len(L) == 1571
e = L.molecule_id.map(F.groupby('molecule_id').lib.max()).fillna(0.0)
eu = e[e < popprobe.LIB_T]
assert len(eu) > 900
res['ev1_unflagged'] = dict(n=int(len(eu)), counts=counts(eu.values), n_lib_le_0p2=int((eu <= 0.2).sum()), n_far_lt_0p5=int((eu < 0.5).sum()))

tot = {nm: dict(n_un=0, n_on=0) for nm, _, _ in BINS}; on_rows = []
for l in ('mm2a_0', 'mm2a_1'):
    I = pd.read_parquet(os.path.join(PR, 'p149/smoke', l, 'kroot/kaggle/working/p149/p1_in.parquet')); I['molecule_id'] = I.molecule_id.astype(str)
    G = pd.read_parquet(os.path.join(PR, 'p136/feat_r', f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'pop', 'lib']); G['molecule_id'] = G.molecule_id.astype(str)
    o, of = popprobe.order(I), popprobe.order(G); ms = sorted(set(o) & set(of))
    assert len(ms) > 300
    a = np.array([o[m][0] for m in ms]); b = np.array([of[m][0] for m in ms])
    g = G.groupby('molecule_id').lib.max().reindex(ms).fillna(0.0)
    assert ((g.values >= popprobe.LIB_T) == b).all()
    I['lib_'] = pd.to_numeric(I.lib, errors='coerce')
    nbl = I.groupby('molecule_id').lib_.max().reindex(ms)
    for m, x, on in zip(np.array(ms)[~b], g.values[~b], (a & ~b)[~b]):
        k = binof(float(x)); tot[k]['n_un'] += 1; tot[k]['n_on'] += int(on)
    gk = G.dropna(subset=['mkey']).groupby(['molecule_id', 'mkey']).lib.max()
    for m in np.array(ms)[a & ~b]:
        Im = I[I.molecule_id == m]; top = Im.loc[Im.lib_.idxmax()]
        in_local = (m, top.mkey) in gk.index
        on_rows.append(dict(lane=l, lib_local_max=round(float(g[m]), 3), lib_nb_max=round(float(nbl[m]), 3),
                            nb_top_mkey_in_local_A=bool(in_local),
                            local_lib_of_nb_top=(round(float(gk[(m, top.mkey)]), 3) if in_local and pd.notna(gk[(m, top.mkey)]) else None),
                            n_rows_nb=int(len(Im)), n_rows_local=int((G.molecule_id == m).sum())))
res['mm2a_unflagged_by_bin'] = tot
res['mm2a_unflagged_n'] = sum(v['n_un'] for v in tot.values()); res['mm2a_on_n'] = sum(v['n_on'] for v in tot.values())
assert res['mm2a_unflagged_n'] == 157 and res['mm2a_on_n'] == 16, (res['mm2a_unflagged_n'], res['mm2a_on_n'])   # resim_near.json と同じ
res['mm2a_far_lt_0p5'] = dict(n_un=sum(tot[k]['n_un'] for k in res['bins'][:5]), n_on=sum(tot[k]['n_on'] for k in res['bins'][:5]))
res['mm2a_lib_le_0p2'] = dict(n_un=sum(tot[k]['n_un'] for k in res['bins'][:2]), n_on=sum(tot[k]['n_on'] for k in res['bins'][:2]))
res['on_molecules'] = sorted(on_rows, key=lambda r: r['lib_local_max'])
res['on_summary'] = dict(nb_lib_min=min(r['lib_nb_max'] for r in on_rows), nb_lib_max=max(r['lib_nb_max'] for r in on_rows),
                         n_nb_top_in_local=sum(r['nb_top_mkey_in_local_A'] for r in on_rows), n=len(on_rows))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'note'}, ensure_ascii=False, indent=1))
