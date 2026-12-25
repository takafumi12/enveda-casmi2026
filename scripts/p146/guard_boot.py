"""PROP-146 考察レビュー #4: 守りの効き (on − off) の腕の差を塊の paired bootstrap で (読むだけ、出力 evidence/p146-s1/guard_boot.json)。

量 = 分子分 (RR の差の和) と D への寄与。分けるもの:
  g_X  = NPX5_on − NPX5_off   (守りが相手の NPX5 を救う分)
  g_U  = NPUX5_on − NPUX5_off (守りが NPUX5 に与える分、負なら害)
  I    = g_U − g_X            (守りとの相互作用 = 主の差 − 守りなしの差)
塊は score_k と同じ (C1 は K5 の群、C2 は E.cl)。セルごとに塊を引き直し、D は層ごとに独立に引いて重みで足す。
bootstrap は分子の抜き出しの幅だけ (seed の τ と割りの SD_rep は入れない、r1 / r2 の点を併記)。aligned の I も併記。
#7: C2a の得・損の件数を |Δ| > 1e-9 (mece.py) と |Δ| ≥ 0.05 で。
usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p146/guard_boot.py
"""
import importlib.util, json, os, sys
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN_DATA = os.path.realpath(os.path.join(WT, 'data'))
sys.path.insert(0, WT + '/scripts/p137'); sys.path.insert(0, WT + '/scripts'); sys.path.insert(0, WT + '/src')
spec = importlib.util.spec_from_file_location('fx', WT + '/scripts/p137/fit_x.py'); FX = importlib.util.module_from_spec(spec); spec.loader.exec_module(FX)
E, ke, mk = FX.frame()
d = pd.read_parquet(os.path.join(MAIN_DATA, 'processed/p146/s1/ev1_s1.parquet'))
assert list(d.molecule_id) == list(E.molecule_id), 'order'
K5 = pd.read_parquet(os.path.join(MAIN_DATA, 'processed/p146/k5_split.parquet')).set_index('key')
lay = E.layer.values
c1 = lay == 'C1'
assert E.key[c1].isin(K5.index).all()
cl = np.where(c1, 'k5:' + E.key.map(K5.grp).astype(str), E.cl.astype(str))
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
nL = {k: int((lay == k).sum()) for k in W}
cells = {'np': mk['np'], 'unused': mk['unused'], 'unused_test': mk['unused'] & ~mk['nontest'], 'unused_nontest': mk['unused'] & mk['nontest'],
         'C1': lay == 'C1', 'C2a': lay == 'C2a', 'C2b': lay == 'C2b'}
NB, SEED = 10000, 146


def vec(var, sfx=''):
    gX = d[f'NPX5_{var}{sfx}'].values - d[f'NPX5_off{sfx}'].values
    gU = d[f'NPUX5_{var}{sfx}'].values - d[f'NPUX5_off{sfx}'].values
    return dict(g_X=gX, g_U=gU, I=gU - gX)


def boot_sum(x, m, rng):
    """セル m の中で塊を引き直した和 (分子分) の NB 本"""
    c = cl[m]; xs = x[m]
    u, inv = np.unique(c, return_inverse=True)
    s = np.bincount(inv, weights=xs, minlength=len(u))
    idx = rng.integers(0, len(u), size=(NB, len(u)))
    return s[idx].sum(1), len(u)


def summ(pt, bb):
    lo, hi = np.percentile(bb, [2.5, 97.5])
    return dict(pt=round(float(pt), 3), lo=round(float(lo), 3), hi=round(float(hi), 3), p_le0=round(float((bb <= 0).mean()), 4))


out = dict(note='分子分 (RR の差の和)。D は寄与 (層の重み / 層の分子数 × 和)。bootstrap は塊の抜き出しだけ (τ・SD_rep なし)', NB=NB, seed=SEED)
for var in ('on', 'aligned'):
    V = vec(var)
    o = {}
    rng = np.random.default_rng(SEED)
    for q, x in V.items():
        oq = {}
        rep_L = {}
        for c, m in cells.items():
            bb, ncl = boot_sum(x, m, rng)
            oq[c] = dict(**summ(x[m].sum(), bb), n=int(m.sum()), n_cl=ncl,
                         r1=round(float(vec(var, '_r1')[q][m].sum()), 3), r2=round(float(vec(var, '_r2')[q][m].sum()), 3))
            if c in W:
                rep_L[c] = bb * W[c] / nL[c]
        Db = sum(rep_L.values())
        Dpt = sum(W[c] / nL[c] * x[lay == c].sum() for c in W)
        lo, hi = np.percentile(Db, [2.5, 97.5])
        oq['D'] = dict(pt=round(float(Dpt), 5), lo=round(float(lo), 5), hi=round(float(hi), 5), p_le0=round(float((Db <= 0).mean()), 4))
        o[q] = oq
    # 消えた割合 (守りなしの未使用の差のうち、相互作用 I が打ち消す分) と、その内訳 (相手を救う分 / NPUX5 を損なう分)
    off_u = float((d.NPUX5_off.values - d.NPX5_off.values)[mk['unused']].sum())
    o['unused_share'] = dict(off_diff_mol=round(off_u, 3), I_mol=o['I']['unused']['pt'],
                             removed_frac=round(-o['I']['unused']['pt'] / off_u, 3),
                             from_rescue_X=round(o['g_X']['unused']['pt'] / -o['I']['unused']['pt'], 3),
                             from_harm_U=round(-o['g_U']['unused']['pt'] / -o['I']['unused']['pt'], 3))
    out[var] = o
# #7: C2a の件数の 2 通りの数え
dd = d.NPUX5_on.values - d.NPX5_on.values
m = lay == 'C2a'
out['C2a_counts'] = {f'eps{t}': dict(n_gain=int((dd[m] > t).sum()), n_loss=int((dd[m] < -t).sum())) for t in (1e-9, 0.05)}
for src in ('dev_np_c2a', 'j_alt'):
    ms = m & (E.source.values == src)
    out['C2a_counts'][src] = {f'eps{t}': dict(n=int(ms.sum()), n_gain=int((dd[ms] > t).sum()), n_loss=int((dd[ms] < -t).sum()),
                                              net_mol=round(float(dd[ms].sum()), 2)) for t in (1e-9, 0.05)}
s = json.dumps(out, ensure_ascii=False, indent=1)
print(s)
open(os.path.join(WT, 'experiments/evidence/p146-s1/guard_boot.json'), 'w').write(s + '\n')
