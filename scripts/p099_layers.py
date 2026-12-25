"""PROP-099 (i) の全段の再生 (scripts/p099_replay.py) を eval-protocol §4.1 の拒否の層で読む: E180 兄弟なし (全 1,572 のうち sib = False)・
MB116 非ペプチド。触った分子 = 最終の 25 本の公式 key の列が変わった分子、拒否 = 触った >= 10 かつ paired 95% CI 上端 < 0 (bootstrap 20,000、seed 96)。
出力 experiments/evidence/p099-s1/layers.json。usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p099_layers.py"""
import json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p085_score as S85
S85.WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
TT = S85.truth_tables()
P76 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'), columns=['panel', 'molecule_id', 'pep', 'sib'])
P76['molecule_id'] = P76.molecule_id.astype(str)
import zlib
L = {'none': {}, 'Q': {}, 'c15_none': {}, 'c15_Q': {}}
mh = set()
for p in ('e180_400', 'e180_rest1172', 'mb116'):
    V = pd.read_parquet(os.path.join(MAIN, 'processed/p099/replay/replay', p, 'p099_variants.parquet'))
    for (arm, var), g in V[V.variant.isin(['post', 'pc_c15'])].groupby(['arm', 'variant']):
        L[arm if var == 'post' else 'c15_' + arm].update(dict(zip(g.molecule_id.astype(str), [S85.toks(x) for x in g.smiles.astype(str)])))
    te = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', p, 'test.parquet'))
    mh |= set(te[te.adduct == '[M+H]+'].molecule_id.astype(str))
mids = sorted(L['none'])
odd = {m for m in mids if zlib.crc32(m.encode()) % 2 == 1}
R = S85.Ranker([(m, L[a][m]) for a in L for m in mids], TT)
rk, kl = {}, {}
for a in L:
    rk[a] = {}; kl[a] = {}
    for m in mids:
        r, ks = R.rank(m, L[a][m]); rk[a][m] = r; kl[a][m] = ks
rr = lambda r: 0.0 if r is None else 1.0 / r
layers = {'E180_sibless': P76[(P76.panel != 'mb116') & (P76.sib == False)].molecule_id,
          'MB116_nonpep': P76[(P76.panel == 'mb116') & (P76.pep == False)].molecule_id,
          'E180_all': P76[P76.panel != 'mb116'].molecule_id}
e180 = set(P76[P76.panel != 'mb116'].molecule_id)
sib0 = set(P76[(P76.panel != 'mb116') & (P76.sib == False)].molecule_id)
layers.update({'E180_sibless_odd': sorted(sib0 & odd), 'E180_odd_MH': sorted(e180 & odd & mh), 'E180_odd_noMH': sorted((e180 & odd) - mh),
               'E180_even': sorted(e180 - odd), 'E180_odd': sorted(e180 & odd)})
out = {}
rng = np.random.default_rng(96)
for name, ms in layers.items():
    ms = sorted(set(ms) & set(mids))
    d = np.array([rr(rk['Q'][m]) - rr(rk['none'][m]) for m in ms])
    touched = sum(kl['Q'][m] != kl['none'][m] for m in ms)
    b = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
    lo, hi = float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
    out[name] = dict(n=len(ms), touched=int(touched), delta=round(float(d.mean()), 5), ci95=[round(lo, 5), round(hi, 5)],
                     up=int((d > 0).sum()), down=int((d < 0).sum()), reject=bool(touched >= 10 and hi < 0))
# c15 の後の順位の分解 (E180 の奇): 1-5 位 (merge が差し込む) と 6-25 位
for nm, ms in (('E180_odd', sorted(e180 & odd)),):
    r0 = np.array([rk['c15_none'][m] or 26 for m in ms], float); r1 = np.array([rk['c15_Q'][m] or 26 for m in ms], float)
    f = lambda r, lo, hi: float(np.where((r >= lo) & (r <= hi), 1 / r, 0).mean())
    out['c15_split_' + nm] = dict(mrr_1_5=[round(f(r0, 1, 5), 5), round(f(r1, 1, 5), 5)], mrr_6_25=[round(f(r0, 6, 25), 5), round(f(r1, 6, 25), 5)],
                                  n_top1=[int((r0 == 1).sum()), int((r1 == 1).sum())], n_1_5=[int((r0 <= 5).sum()), int((r1 <= 5).sum())],
                                  n_6_25=[int(((r0 > 5) & (r0 <= 25)).sum()), int(((r1 > 5) & (r1 <= 25)).sum())], note='[none, Q]')
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p099-s1'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p099-s1/layers.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
