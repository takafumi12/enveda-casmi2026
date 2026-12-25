"""PROP-147 段 0 K-seal・K-excl (止める線、CPU)。
K-seal: B の学習の問いの正解の構造 (H の正解 ∪ hx の全問い ∪ R_m の模擬の群の 5,350 構造) を roles.assert_sealed_queries
        (FC1 = final・EV1 = dev の key・塊・Tc ≥ 0.85) に通す + np-examples (np_examples 241・dev_np_c1 250) との key の重なりを数える
        (np 241 は A の学習に既に居る = 新しく足す hx・rm の側だけを止める線に)
K-excl: 前段 up1 (roles_v1) の excl_keys に、構造ごとの側 (H の C2 lane h・hx の C2 = hide h・R_m の全構造) の key が全部居て、
        その構造の train の行が全部 excl != '' (struct / copy / query) か
→ experiments/evidence/p147-s0/k_seal_excl.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/k_seal_excl.py
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
from casmi import roles as CR  # noqa: E402

res = dict(prop='PROP-147', id='p147-s0')
h = pd.read_parquet(os.path.join(PR, 'p136/feat_r/h.parquet'), columns=['molecule_id', 'key', 'smiles', 'y'])
hc = pd.read_parquet(os.path.join(PR, 'p136/feat_r/h_c1.parquet'), columns=['molecule_id', 'key', 'smiles', 'y'])
hxm = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'key', 'hide', 'layer', 'source'])
hxt = pd.read_parquet(os.path.join(PR, 'p133/feat/hx.parquet'), columns=['molecule_id', 'key', 'smiles', 'y'])
rm = pd.read_parquet(os.path.join(PR, 'p136/tab_m/sim_m/queries.parquet'))
rs2 = pd.read_parquet(os.path.join(PR, 'splits/roles_v2/structs.parquet'), columns=['key', 'smiles_orig', 'source', 'role'])
smi = dict(zip(rs2.key, rs2.smiles_orig))
for d in (h[h.y], hc[hc.y], hxt[hxt.y.astype(bool)]):
    smi.update({k: s for k, s in zip(d.key, d.smiles) if k not in smi})
kH = set(h[h.y].key) | set(hc[hc.y].key)
kHX = set(hxm.key)
kRM = set(rm.key)
sets = dict(H=kH, hx=kHX, rm=kRM)
res['n_keys'] = {k: len(v) for k, v in sets.items()}
allk = kH | kHX | kRM
miss_smi = [k for k in allk if k not in smi]
assert not miss_smi, ('SMILES の無い key', len(miss_smi))
res['seal'] = CR.assert_sealed_queries(sorted(allk), where='PROP-147 B の学習の問い (H ∪ hx ∪ rm)', smiles=smi)
npk = {s: set(rs2.key[rs2.source == s]) for s in ('np_examples', 'dev_np_c1')}
res['np_overlap'] = {f'{a}&{s}': len(v & npk[s]) for a, v in sets.items() for s in npk}
assert res['np_overlap']['hx&np_examples'] == 0 and res['np_overlap']['rm&np_examples'] == 0, res['np_overlap']
assert all(v == 0 for k, v in res['np_overlap'].items() if k.endswith('dev_np_c1')), res['np_overlap']
# ---- K-excl (roles_v1)
ek = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/excl_keys.parquet'))
EK = set(ek.key)
s1 = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'key'])
sp = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/spectra.parquet'), columns=['group_id', 'excl'])
g2k = dict(zip(s1.group_id, s1.key))
sp['key'] = sp.group_id.map(g2k)
assert sp.key.notna().all()
side = dict(H_c2=set(h[h.y].key), hx_c2=set(hxm.key[hxm.hide == 'h']), rm=kRM)
ke = {}
for n, ks in side.items():
    rows = sp[sp.key.isin(ks)]
    ke[n] = dict(n_keys=len(ks), not_in_excl_keys=len(ks - EK), why=ek[ek.key.isin(ks)].why.value_counts().to_dict(),
                 train_rows=int(len(rows)), rows_not_excl=int((rows.excl == '').sum()), rows_excl=rows.excl.value_counts().to_dict(),
                 keys_without_rows=len(ks - set(rows.key)))
res['excl'] = ke
# hx の C1 (問いだけの側) は記述: 他の library の行は学ぶ (C1 の設計)
c1k = set(hxm.key[hxm.hide == 'h_c1'])
r1 = sp[sp.key.isin(c1k)]
res['excl_hx_c1_desc'] = dict(n_keys=len(c1k), in_excl_keys=len(c1k & EK), rows=int(len(r1)), rows_excl=r1.excl.value_counts().to_dict())
json.dump(res, open(os.path.join(ROOT, 'experiments/evidence/p147-s0/k_seal_excl.json'), 'w'), indent=1, ensure_ascii=False, default=str)
bad = {n: (v['not_in_excl_keys'], v['rows_not_excl']) for n, v in ke.items() if v['not_in_excl_keys'] or v['rows_not_excl']}
print(json.dumps({k: res[k] for k in ('n_keys', 'np_overlap')}), json.dumps(ke, default=str)[:1500])
assert not bad, ('K-excl: 構造ごとの側で excl から外れた', bad)
print('K-seal・K-excl OK')
