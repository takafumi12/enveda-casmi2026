"""PROP-149: src/casmi/popprobe.py (NB に埋め込む関数) を EV1 の feat_r に当て、p149-sim の P_v3 (sim.py と同じ式) と全分子で比べる (PROP §2)。
違ってよいのは metric の key (mkey) の重複を除いたことで正解の順位が上がる分子だけ (sim は重複の行も順位に数える)。それ以外の差は 0 件を assert。
出力: experiments/evidence/p149-s1/popprobe_check.json (集計だけ)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p149/popprobe_check.py
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, 'src'))
from casmi import popprobe  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(WT, 'data')), 'processed')
OUT = os.path.join(WT, 'experiments/evidence/p149-s1'); os.makedirs(OUT, exist_ok=True)
F = pd.read_parquet(os.path.join(PR, 'p136/feat_r/ev1.parquet'), columns=['molecule_id', 'key', 'mkey', 'y', 'pop', 'lib']).reset_index(drop=True)
F['molecule_id'] = F.molecule_id.astype(str)
assert len(F) > 100000

# sim.py の P_v3 (同じ式を写す)
F['h'] = [hashlib.sha256(k.encode()).hexdigest() for k in F.key]
F['p'] = F['pop'].fillna(-9.0)
lmax = F.groupby('molecule_id').lib.max()
def rr_sim(g):
    if not g.y.any():
        return 0.0
    s = g.sort_values(['p', 'h'], ascending=[False, True]).reset_index(drop=True)
    r = int(s.index[s.y].min()) + 1
    return 1.0 / r if r <= 25 else 0.0
sim = {m: (0.0 if lmax[m] >= 0.7 else rr_sim(g)) for m, g in F.groupby('molecule_id', sort=False)}
new = popprobe.rr(F[['molecule_id', 'key', 'mkey', 'pop', 'lib', 'y']])
assert set(sim) == set(new)
dupm = set(F[F.duplicated(['molecule_id', 'mkey'], keep=False)].molecule_id)
diff = {m for m in sim if abs(sim[m] - new[m]) > 1e-12}
up = {m for m in diff if new[m] > sim[m]}
bad = diff - (up & dupm)
o = popprobe.order(F)
n_flag = sum(1 for v in o.values() if v[0])
res = dict(n_mol=len(sim), n_diff=len(diff), n_diff_up_dupmkey=len(up & dupm), n_bad=len(bad), dup_mkey_mols=len(dupm),
           mean_sim=float(np.mean(list(sim.values()))), mean_new=float(np.mean(list(new.values()))), n_flag=n_flag,
           flag_frac=n_flag / len(o), max_len=max(len(v[1]) for v in o.values()),
           pop_float_is_f16=bool((F['pop'].dropna().astype(np.float16).astype(float) == F['pop'].dropna().astype(float)).mean() == 1.0))
json.dump(res, open(os.path.join(OUT, 'popprobe_check.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False))
assert not bad, ('[p149] popprobe と sim の P_v3 が mkey の重複以外で違う', sorted(bad)[:10])
