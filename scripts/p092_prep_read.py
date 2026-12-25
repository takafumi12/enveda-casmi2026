"""PROP-092 起案の数え上げ (p092-prep) ③: probe の腕の読み (記述)。MB116 のペプチド / 非ペプチド別の ΔMRR・分子ごとの差の SD (LB の SE 用)、
fe_D の 7 特徴と A・B での代わり (ab 腕) の相関 (候補ごと、分子の中で)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p092_prep_read.py
"""
import glob, json, os, pickle, sys
import numpy as np, pandas as pd

MAIN = '/path/to/enveda'
WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WT, 'scripts'))
import p092_probe as PB
PB.np = np
EV = os.path.join(WT, 'experiments/evidence/p092-prep')
R = pd.read_parquet(os.path.join(PB.OUT, 'probe_per_molecule.parquet'))
P = pd.read_parquet(os.path.join(MAIN, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
P = P[P.panel == 'mb116'].assign(molecule_id=lambda d: d.molecule_id.astype(str)).set_index('molecule_id')
out = {'mb116_layers': {}, 'sd_rr_diff': {}, 'feat_corr': {}}
base = R[R.arm == 'base'].set_index(['panel', 'mid']).rr
for arm in ('zero', 'med', 'ab'):
    A = R[R.arm == arm].set_index(['panel', 'mid']).rr.reindex(base.index)
    d = (A - base)
    for p in ('mb116', 'e180_400'):
        dd = d.xs(p, level=0)
        out['sd_rr_diff'][f'{arm}:{p}'] = dict(sd=float(dd.std(ddof=1)), moved=int((dd != 0).sum()), n=int(len(dd)))
    dm = d.xs('mb116', level=0)
    pep = P.pep.reindex(dm.index)
    assert pep.notna().all(), 'MB116 の pep の欠け'
    for nm, msk in (('pep', pep == True), ('nonpep', pep == False)):
        x = dm[msk.values]
        out['mb116_layers'][f'{arm}:{nm}'] = dict(n=int(len(x)), dmrr=float(x.mean()), up=int((x > 0).sum()), down=int((x < 0).sum()))
# 特徴の相関: ABD の値と ab の代わり (分子の中の Spearman の中央値)
from scipy.stats import spearmanr
rho = {f: [] for f in PB.D7}
for f_ in sorted(glob.glob(os.path.join(PB.OUT, '*', 'c*of*.pkl'))):
    d = pickle.load(open(f_, 'rb')); cols = d['meta']['cols']; pos = {c: i for i, c in enumerate(cols)}
    for m, r in d['rec'].items():
        M = r['M']
        if len(M) < 5:
            continue
        X = PB.fill(M, cols, 'ab', None)
        for f in PB.D7:
            a, b = M[:, pos[f]], X[:, pos[f]]
            if np.std(a) > 0 and np.std(b) > 0:
                rho[f].append(spearmanr(a, b).statistic)
out['feat_corr'] = {f: dict(median_spearman=float(np.median(v)), q10=float(np.quantile(v, 0.1)), n=len(v)) for f, v in rho.items()}
json.dump(out, open(os.path.join(EV, 'read.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
