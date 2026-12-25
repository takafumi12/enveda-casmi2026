"""PROP-099 段 1 の smoke の照合 (規則 ledger `p099-impl-rule`、.venv の公式 key)。入力 data/processed/p099/smoke/<name>/ (scripts/p099_smoke_chain.sh)。
  qz   : 分子ごとの cos(NB の qz, 手元の qz) >= 0.9999 が全分子 (E180 400: qz/e180_400.npz、jnp_c1: qz/jnp_c1_c1.npz)
  枠   : 枠の 25 本の key の集合が手元と一致する分子の割合 >= 0.98 (E180 400: r2pc の ABQ、jnp_c1: c1/frame_M の ABQ、無い分子は none の pc_lists)
  最終 : jnp_c1 の最終 25 本の公式 key の列が p099-c1 の腕 M と違う分子 <= 2%、MRR@25 の差の絶対値 <= 0.001
  時間 : jnp_c1 の cell 4 の秒 − none (p096/c1/none) の cell 4 の秒 → 400 分子・Kaggle (×1.5) に換算
出力 experiments/evidence/p099-impl/smoke.json
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
SM = os.path.join(MAIN, 'processed/p099/smoke')
P99 = os.path.join(MAIN, 'processed/p099')
EV = os.path.join(ROOT, 'experiments/evidence/p099-impl')


def wk(name):
    return os.path.join(SM, name, 'kroot/kaggle/working')


def qz_cmp(name, ref, k=0):
    """NB の qz (分子, head, 512) の head k を、手元の版の npz (ref) と比べる"""
    a = np.load(os.path.join(wk(name), 'p099_qz.npz')); b = np.load(ref)
    za = a['z'] if a['z'].ndim == 3 else a['z'][:, None]
    A = dict(zip(a['molecule_id'].astype(str), za[:, k])); B = dict(zip(b['molecule_id'].astype(str), b['z']))
    common = sorted(set(A) & set(B))
    cos = np.array([float(A[m] @ B[m] / (np.linalg.norm(A[m]) * np.linalg.norm(B[m]))) for m in common])
    return dict(n_nb=len(A), n_ref=len(B), n_common=len(common), only_nb=len(set(A) - set(B)), only_ref=len(set(B) - set(A)),
                cos_min=round(float(cos.min()), 7), pass_=bool(len(common) == len(A) == len(B) and cos.min() >= 0.9999))


def frame_cmp(name, ref):
    PC = json.load(open(os.path.join(wk(name), 'pc_lists.json')))
    same = [set(PC[m].get('pc_keys', [])) == set(ref[m]) for m in ref if m in PC]
    used = sum(bool(v.get('msa_used')) for v in PC.values())
    return dict(n=len(same), same=int(sum(same)), rate=round(float(np.mean(same)), 4), msa_used=used, n_pc=len(PC),
                pass_=bool(len(same) > 0 and np.mean(same) >= 0.98))


def cell_secs(run_json, head):
    R = json.load(open(run_json))
    for c in R['cells']:
        if str(c.get('head', '')).startswith(head):
            return float(c.get('secs', 0))
    return None


def main():
    from casmi.metric import metric_key
    out = {}
    R2 = json.load(open(os.path.join(P99, 'r2pc', 'e180_400.json')))['mol']
    out['e180_400'] = dict(qz=qz_cmp('e180_400', os.path.join(P99, 'qz', 'e180_400.npz')),
                           frame=frame_cmp('e180_400', {m: r['arms']['ABQ'].get('pc_keys', []) for m, r in R2.items()}))
    FM = json.load(open(os.path.join(P99, 'c1', 'frame_M.json')))
    none_pc = json.load(open(os.path.join(MAIN, 'processed/p096/c1/none/kroot/kaggle/working/pc_lists.json')))
    ref = {m: (FM['ABQ'][m]['pc_keys'] if m in FM['ABQ'] else v.get('pc_keys', [])) for m, v in none_pc.items()}
    o = dict(qz=qz_cmp('jnp_c1', os.path.join(P99, 'qz', 'jnp_c1_c1.npz')), frame=frame_cmp('jnp_c1', ref))
    tr = pd.read_parquet(os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
    truth = dict(zip(tr.molecule_id.astype(str), tr.key))
    L = {}
    for nm, d in (('smoke', wk('jnp_c1')), ('M', os.path.join(P99, 'c1/M/kroot/kaggle/working'))):
        sub = pd.read_csv(os.path.join(d, 'submission.csv'))
        L[nm] = dict(zip(sub.molecule_id.astype(str), sub.smiles.fillna('').astype(str)))
    kc = {}

    def keys(x):
        r = []
        for s in x.split(';'):
            if s not in kc:
                kc[s] = metric_key(s)
            if kc[s] and kc[s] not in r:
                r.append(kc[s])
        return r[:25]
    mids = sorted(truth)
    diff = sum(keys(L['smoke'][m]) != keys(L['M'][m]) for m in mids)
    rr = {nm: np.array([1 / (keys(L[nm][m]).index(truth[m]) + 1) if truth[m] in keys(L[nm][m]) else 0.0 for m in mids]) for nm in L}
    o['final'] = dict(n=len(mids), diff_mol=int(diff), diff_rate=round(diff / len(mids), 4), mrr_smoke=round(float(rr['smoke'].mean()), 5),
                      mrr_M=round(float(rr['M'].mean()), 5), pass_=bool(diff / len(mids) <= 0.02 and abs(rr['smoke'].mean() - rr['M'].mean()) <= 0.001))
    c4 = 'V17_PATCH = "'
    t_s = cell_secs(os.path.join(SM, 'jnp_c1', 'run.json'), c4)
    t_n = cell_secs(os.path.join(MAIN, 'processed/p096/c1/none/run.json'), c4)
    o['time'] = dict(cell4_smoke=t_s, cell4_none=t_n, delta_250=None if t_s is None or t_n is None else round(t_s - t_n, 1))
    if o['time']['delta_250'] is not None:
        o['time']['delta_400_kaggle_h'] = round(o['time']['delta_250'] * 400 / 250 * 1.5 / 3600, 3)
        o['time']['hidden_h'] = round(6.1 + o['time']['delta_400_kaggle_h'], 2)
        o['time']['pass_'] = bool(o['time']['hidden_h'] <= 6.8)
    out['jnp_c1'] = o
    out['fault_w0'] = dict(error=(json.load(open(os.path.join(SM, 'fault_w0', 'run.json'))).get('error') or '')[:200])
    vis = json.load(open(os.path.join(wk('visible'), 'p099_digest.json')))
    out['visible'] = dict(n_qz=vis['n_qz'], n_test=vis['n_test'], msa_used=vis['msa_used'], n_pc_qz=vis['n_pc_qz'], n_digest=len(vis['digest']))
    out['pass_all'] = bool(out['e180_400']['qz']['pass_'] and out['e180_400']['frame']['pass_'] and o['qz']['pass_'] and o['frame']['pass_']
                           and o['final']['pass_'] and o['time'].get('pass_', False) and 'msa が付いた分子が足りない' in out['fault_w0']['error'])
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
