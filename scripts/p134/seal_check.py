"""PROP-134 考察レビュー S4: C (δ@up1)・9c′ の学習の問いを封印の器 (FC1・EV1 を key・塊・Tc ≥ 0.85) に通して数える。worktree の src を先に読む。
使い方: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/seal_check.py experiments/evidence/p134-close/seal_entry_check.json"""
import json, os, pickle, sys
WT = os.getcwd()
sys.path[:0] = [WT + '/src', WT + '/scripts', WT + '/scripts/p134']
import pandas as pd
import casmi.roles as R
assert R.__file__.startswith(WT), R.__file__
PR = os.path.realpath(WT + '/data/processed')
out = {}
tr_h = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
tr_h['molecule_id'] = tr_h.molecule_id.astype(str)
hsm = dict(zip(tr_h.key, tr_h.smiles))
# (1) C (δ@up1) の学習の問い = fit.py の base
import fit as F
X, base, cnt = F.h_table(F.FEAT)
mids = set(X.molecule_id[base])
ck = set(tr_h.key[tr_h.molecule_id.isin(mids)])
print('C', len(mids), len(ck))
# (3) 9c′ の学習の問い
import p103_s2_p2rk as P2K
Q = pd.read_parquet(P2K.QV1); Q = Q[Q['drop'] == '']
e1k = set(Q.truth_key); e1sm = dict(zip(Q.truth_key, Q.truth_smiles))
print('9c', len(Q), len(e1k), Q.panel.value_counts().to_dict())
for name, ks, sm in [('C_delta_up1', ck, hsm), ('e1_9c', e1k, e1sm)]:
    for roles in [('final',), ('dev',)]:
        try:
            r = R.assert_sealed_queries(ks, name, smiles=sm, roles=roles)
            out[f'{name}:{roles[0]}'] = dict(ok=True, **r)
        except R.SealedError as e:
            out[f'{name}:{roles[0]}'] = dict(ok=False, err=str(e))
        print(name, roles, out[f'{name}:{roles[0]}'])
json.dump(out, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
