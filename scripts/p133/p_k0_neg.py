"""PROP-133 段 0 K0 の負の assert (.venv)。司令が main で casmi.roles.ROLES_VERSION を roles_v2 に替え、worktree を rebase した後に回す。
  (1) ROLES_VERSION == roles_v2・RV が roles_v2 を指し meta.json の version と n_fc1 が FC1_N と一致
  (2) final_keys() の数 == FC1_N['roles_v2']、移した構造 (moved_v2) の key で assert_sealed_queries が SealedError
  (3) casmi.lanes の FC1 の登録が roles_v2・n_mol == FC1_N['roles_v2']、CASMI_FC1_READ 無しの eval_set('FC1') は例外
  (4) roles_v1 を指すと FC1 は 712 (roles_v1 の structs を直に数える)
  (5) up1 の学習の行 (train − excl) で assert_upstream_sealed が通る
出力: experiments/evidence/p133-roles2/neg.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/p_k0_neg.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd  # noqa: E402
import casmi.roles as CR  # noqa: E402
import casmi.lanes as CL  # noqa: E402

os.environ.pop('CASMI_FC1_READ', None)
out = {}
assert CR.ROLES_VERSION == 'roles_v2', CR.ROLES_VERSION
assert CR.RV.name == 'roles_v2', CR.RV
meta = json.load(open(CR.RV / 'meta.json'))
n2 = CR.FC1_N['roles_v2']
assert meta['version'] == 'roles_v2' and meta['n_fc1'] == n2, (meta['n_fc1'], n2)
out['fc1_n'] = n2
out['final_keys'] = len(CR.final_keys()); assert out['final_keys'] == n2
S = pd.read_parquet(CR.RV / 'structs.parquet', columns=['key', 'role', 'moved_v2', 'q_excl', 'source'])
mk = S.key[S.moved_v2].tolist(); assert len(mk) == meta['n_moved_sim_to_final']
try:
    CR.assert_sealed_queries(mk, where='k0 neg (moved)'); out['moved_sealed_error'] = False
except CR.SealedError:
    out['moved_sealed_error'] = True
assert out['moved_sealed_error']
e = CL.EVAL_SETS_V3['FC1']
out['lanes_fc1'] = dict(roles=e.get('roles'), n_mol=e['n_mol'], keys=e.get('keys'))
assert e.get('roles') == 'roles_v2' and e['n_mol'] == n2, out['lanes_fc1']
try:
    CL.eval_set('FC1'); out['eval_set_sealed'] = False
except RuntimeError:
    out['eval_set_sealed'] = True
assert out['eval_set_sealed']
S1 = pd.read_parquet(CR.RV.parent / 'roles_v1' / 'structs.parquet', columns=['role'])
out['roles_v1_fc1'] = int((S1.role == 'final').sum()); assert out['roles_v1_fc1'] == CR.FC1_N['roles_v1'] == 712
sp = pd.read_parquet(CR.RV / 'spectra.parquet', columns=['row', 'excl'])
CR.assert_upstream_sealed(rows=sp.row[sp.excl == ''].to_numpy(), where='k0 neg up1 の学習の行')
out['upstream_rows_pass'] = int((sp.excl == '').sum())
ev = os.path.join(ROOT, 'experiments/evidence/p133-roles2'); os.makedirs(ev, exist_ok=True)
json.dump(out, open(os.path.join(ev, 'neg.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
