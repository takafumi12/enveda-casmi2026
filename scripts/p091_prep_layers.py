"""PROP-091 起案の数え上げ 2 (p091-prep): 手元の層による拒否 (final-selection-policy §3.5) と、hash の半分ずつでの符号。
層: E180 兄弟なし (p076 per_molecule の sib == False)・E180 兄弟あり・MB116 非ペプチド (pep == False)・MB116 ペプチド。
規則は ni_count.py で固定された R0s (同じ分子式かつ GL が a を上) と R1 (z の差 >= 1)、癖のモデル Q (同じ分子式なら a)。
出力: experiments/evidence/p091-prep/layers.json
"""
import hashlib, json, math, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'experiments/evidence/p091-prep')
G = pd.read_parquet(os.path.join(ROOT, 'data/processed/next-ideas/per_glarb.parquet'))
G['molecule_id'] = G.molecule_id.astype(str)
P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
P['molecule_id'] = P.molecule_id.astype(str)
assert len(P) == 1688, len(P)
rng = np.random.default_rng(0)


def boot(x):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return [round(float(np.quantile(bs, .025)), 5), round(float(np.quantile(bs, .975)), 5)]


RULES = {'R0s': lambda d: d.prefer_a & d.same_form, 'R1': lambda d: d.zdiff.fillna(-9) >= 1.0, 'Q': lambda d: d.same_form}
LAY = {'E180_sibless': lambda d: d.panel.str.startswith('e180') & (d.sib == False),  # noqa: E712
       'E180_sib': lambda d: d.panel.str.startswith('e180') & (d.sib == True),  # noqa: E712
       'E180_MH_sibless': lambda d: d.panel.str.startswith('e180') & (d.sib == False) & d.has_mh,  # noqa: E712
       'E180_MH_sib': lambda d: d.panel.str.startswith('e180') & (d.sib == True) & d.has_mh,  # noqa: E712
       'MB116_nonpep': lambda d: (d.panel == 'mb116') & (d.pep == False),  # noqa: E712
       'MB116_pep': lambda d: (d.panel == 'mb116') & (d.pep == True)}  # noqa: E712
half = P.molecule_id.map(lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2)
S = {}
for rn, f in RULES.items():
    x = G[f(G)]
    d = pd.Series(0.0, index=P.molecule_id.values)
    d.loc[x.molecule_id.values] = x.d_new.values
    touched = pd.Series(False, index=P.molecule_id.values)
    touched.loc[x.molecule_id.values] = x.d_new.abs().values > 0
    blk = {}
    for ln, lf in LAY.items():
        sel = lf(P).values
        v = d.values[sel]
        ci = boot(v)
        blk[ln] = dict(n=int(sel.sum()), touched=int(touched.values[sel].sum()), n_up=int((v > 1e-12).sum()), n_down=int((v < -1e-12).sum()),
                       dmrr=round(float(v.mean()), 5), ci=ci,
                       reject_rule=bool(ln in ('E180_sibless', 'MB116_nonpep') and touched.values[sel].sum() >= 10 and ci[1] < 0))
    mh = (P.panel.str.startswith('e180') & P.has_mh).values
    blk['E180_MH_half'] = {str(h): round(float(d.values[mh & (half.values == h)].mean()), 5) for h in (0, 1)}
    mb = (P.panel == 'mb116').values
    blk['MB116_half'] = {str(h): round(float(d.values[mb & (half.values == h)].mean()), 5) for h in (0, 1)}
    S[rn] = blk
json.dump(S, open(os.path.join(OUT, 'layers.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(S, ensure_ascii=False, indent=1))
