"""PROP-095 起案時の漏れの数え (記述)。fpnet_full1 (Ahmed、train.parquet の全 fold で学習 = holdout fold も学習) と A・B (holdout fold
np・nplib・syn・plusk・twin を除いて学習) の学習構造に、gate 0 の panel (E180 400 / 1,172・MB116) と J-np の正解が入っているかを数える。
  - 完全一致: casmi.metric の key (panel の truth.key / split_v2 の metric_key) が train の構造 (groups.parquet) にあるか、あればどのライブラリか
  - 兄弟: ECFP4 (2048 bit、r=2) の Tanimoto の train 構造での最大値 (≥ 0.85 / ≥ 0.70 の分子数)。完全一致の構造自身は除いて数え、≥ 0.85 の兄弟のライブラリも数える
Ahmed の holdout fold の定義は公開されていないので、「A・B の学習に入るか」は ingest_lib で近似する (np-examples = holdout の np [要確認])。
出力: experiments/evidence/p095-leak/leak.json (分子ごとの表は data/processed/p095/leak_per_mol.parquet、commit しない)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p095_leak.py
"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

assert metric.rdkit_version_ok()
T0 = time.time()
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
g = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/groups.parquet'), columns=['normalized_smiles', 'metric_key', 'group_id'])
rows = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/rows.parquet'), columns=['group_id', 'ingest_lib'])
libs = rows.drop_duplicates().groupby('group_id').ingest_lib.apply(lambda s: sorted(set(s))).to_dict()
g = g[g.metric_key.notna()].reset_index(drop=True)
assert len(g) > 270000, len(g)
key2libs = {}
for k, gid in zip(g.metric_key, g.group_id):
    key2libs.setdefault(k, set()).update(libs.get(gid, []))
print(f'train 構造 {len(g)} key {len(key2libs)} {time.time()-T0:.0f}s', flush=True)
fps, fkeys = [], []
for s, k in zip(g.normalized_smiles, g.metric_key):
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    fps.append(gen.GetFingerprint(m)); fkeys.append(k)
fkeys = np.asarray(fkeys)
print(f'train FP {len(fps)} {time.time()-T0:.0f}s', flush=True)

panels = {}
for p in ['e180_400', 'e180_rest1172', 'mb116']:
    src = 'mb116' if p == 'mb116' else 'e180_all1572'
    t = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', src, 'truth.parquet'))
    if p != 'mb116':
        ids = set(pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', p, 'test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
        t = t[t.molecule_id.astype(str).isin(ids)]
    panels[p] = t[['molecule_id', 'smiles']].assign(key=t.key.values)
pv = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/panels.parquet'))
jnp = pv[pv.panel.astype(str).str.contains('np') & ~pv.panel.astype(str).str.contains('e180')]
print('J の panel 名', pv.panel.value_counts().to_dict(), flush=True)
panels['j_np'] = pd.DataFrame(dict(molecule_id=jnp.molecule_id.astype(str), smiles=jnp.truth_smiles, key=[metric.metric_key(s) for s in jnp.truth_smiles]))

out, per = {}, []
for p, t in panels.items():
    n = len(t); ex = 0; lib_ct = {}; tc = []
    for mid, s, k in zip(t.molecule_id, t.smiles, t.key):
        k2 = metric.metric_key(s)
        assert k2 is not None, (p, mid)
        hit = k2 in key2libs
        ex += hit
        for L in key2libs.get(k2, []):
            lib_ct[L] = lib_ct.get(L, 0) + 1
        m = Chem.MolFromSmiles(s)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), fps))
        sims[fkeys == k2] = -1                      # 自分自身 (完全一致) を除いた兄弟
        j = int(sims.argmax())
        tc.append(float(sims[j]))
        per.append(dict(panel=p, molecule_id=str(mid), key_match=(k == k2), in_train=hit, libs=';'.join(sorted(key2libs.get(k2, []))),
                        max_tc_other=float(sims[j]), sib_libs=';'.join(sorted(key2libs.get(fkeys[j], [])))))
    tc = np.asarray(tc)
    sl = {}
    for r in per:
        if r['panel'] == p and r['max_tc_other'] >= 0.85:
            for L in r['sib_libs'].split(';'):
                sl[L] = sl.get(L, 0) + 1
    out[p] = dict(n=n, exact_in_train=int(ex), exact_libs=lib_ct, sib_ge085=int((tc >= 0.85).sum()), sib_ge070=int((tc >= 0.70).sum()),
                  max_tc_median=float(np.median(tc)), sib_ge085_libs=sl, key_col_agree=int(sum(r['key_match'] for r in per if r['panel'] == p)))
    print(p, json.dumps(out[p]), f'{time.time()-T0:.0f}s', flush=True)
os.makedirs(os.path.join(MAIN, 'processed/p095'), exist_ok=True)
pd.DataFrame(per).to_parquet(os.path.join(MAIN, 'processed/p095/leak_per_mol.parquet'))
ev = os.path.join(ROOT, 'experiments/evidence/p095-leak'); os.makedirs(ev, exist_ok=True)
json.dump(dict(panels=out, n_train_struct=len(g), fp='ECFP4 2048 r2', secs=round(time.time() - T0)), open(os.path.join(ev, 'leak.json'), 'w'), indent=1, ensure_ascii=False)
print('DONE', f'{time.time()-T0:.0f}s')
