"""PROP-133 段 0 K5 (a): 試す問い (panel hx) と EV1 の問いごとの前駆体の誤差 ppm と |ppm| < 0.05 (理論値に近い印) の割合 (.venv_fwd、CPU)。
問いの誤差 = (正解の単同位体質量 − 問いの target) / 単同位体質量 × 1e6。target = 問いの spectrum の中性質量の中央値 (hinj・engine 1 の
target と同じ式: casmi.pool.neutral_mass は v5 の chem と同じ)。EV1 の印は §3.3 の「EV1 の前駆体の 2 層」(値の前に固定) に使う。
集計だけ evidence に、問いごとの表は data/processed/p133/k5/{hx,ev1}_ppm.parquet (git 外)。
→ experiments/evidence/p133-s0/k5.json の 'a'
"""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import p071_replay as R  # noqa: E402
_chem = R._mods()[0]
neutral_mass = _chem.neutral_mass   # hinj・engine 1 の target と同じ chem (casmi.pool.neutral_mass は [M+C2H4O2-H]- 等を持たない)
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
THR = 0.05
# P133_RESEL=1 (11-09): 問いの単位の選び直し (p133-resel2) の後の panel で数え直す → p133/k5/resel・k5.json の 'a_resel' (旧の 'a' と表は残す)
RESEL = os.environ.get('P133_RESEL') == '1'


def per_q(test, truth):
    te = test.copy(); te['molecule_id'] = te.molecule_id.astype(str)
    te['nm'] = neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    te = te[np.isfinite(te.nm)]
    q = te.groupby('molecule_id').agg(target=('nm', 'median'), tims=('instrument_type', lambda s: bool((s == 'timsTOF').all())),
                                      pol=('ionization_mode', lambda s: 'pos' if (s == 'positive').all() else ('neg' if (s == 'negative').all() else 'mix')))
    tr = truth.copy(); tr['molecule_id'] = tr.molecule_id.astype(str)
    mono = {s: ExactMolWt(Chem.MolFromSmiles(s)) for s in tr.smiles.unique()}
    q['mono'] = q.index.map(dict(zip(tr.molecule_id, tr.smiles.map(mono))))
    assert q.mono.notna().all()
    q['ppm'] = (q.mono - q.target) / q.mono * 1e6
    q['near'] = q.ppm.abs() < THR
    return q


def summ(d):
    a = d.ppm.abs()
    return dict(n=int(len(d)), frac_near=round(float(d.near.mean()), 3), abs_ppm_median=round(float(a.median()), 3),
                ppm_median=round(float(d.ppm.median()), 3), frac_abs_lt1=round(float((a < 1).mean()), 3), frac_tims=round(float(d.tims.mean()), 3))


res = dict(thr_ppm=THR, what='問いの前駆体の誤差 (正解の単同位体質量と問いの target)、|ppm| < 0.05 = 理論値に近い印')
od = os.path.join(PR, 'p133/k5', 'resel' if RESEL else ''); os.makedirs(od, exist_ok=True)
hx = per_q(pd.read_parquet(os.path.join(PR, 'p133/hx/panel/test.parquet')), pd.read_parquet(os.path.join(PR, 'p133/hx/panel/truth.parquet')))
hm = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet')).set_index('molecule_id')
hx['kind'] = hm.kind.reindex(hx.index).values; hx['source'] = hm.source.reindex(hx.index).values
res['hx_by_kind'] = {k: summ(d) for k, d in hx.groupby('kind')}
np_types = hx[hx.kind.isin(['c1q', 'c1s', 'c2a', 'c2b'])]
res['hx_np_by_tims'] = {('tims' if t else 'non_tims'): summ(d) for t, d in np_types.groupby('tims')}
res['hx_np_nontims_rewrite_target'] = int((~np_types.tims).sum())
res['hx_e180_by_pol'] = {p: summ(d) for p, d in hx[hx.kind.str.startswith('e180')].groupby('pol')}
hx.to_parquet(os.path.join(od, 'hx_ppm.parquet'))
ev = per_q(pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet')), pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/truth.parquet')))
em = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet')); em['molecule_id'] = em.molecule_id.astype(str); em = em.set_index('molecule_id')
ev['layer'] = em.layer.reindex(ev.index).values; ev['source'] = em.source.reindex(ev.index).values
assert len(ev) == len(em), (len(ev), len(em))
res['ev1_by_source'] = {s: summ(d) for s, d in ev.groupby('source')}
res['ev1_by_layer'] = {s: summ(d) for s, d in ev.groupby('layer')}
res['ev1_all'] = summ(ev)
ev.to_parquet(os.path.join(od, 'ev1_ppm.parquet'))
for k, v in res.items():
    print(k, json.dumps(v, ensure_ascii=False), flush=True)
p = os.path.join(ROOT, 'experiments/evidence/p133-s0/k5.json')
old = json.load(open(p)) if os.path.exists(p) else {}
old['a_resel' if RESEL else 'a'] = res
json.dump(old, open(p, 'w'), indent=1, ensure_ascii=False)
