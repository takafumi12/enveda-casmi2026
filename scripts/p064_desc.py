"""PROP-064 の記述 (判定に使わない): p064_parts.py の 4 arm (base / fg = 060 / xf = 062 / fg+xf = 064) の MRR@25 と paired Δ、
組み合わせの Δ が単独の Δ の和と一致するか (触る分子が交わらないなら厳密に一致) を panel 別に出す。採点は p060_desc.py と同じ。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p064_desc.py
出力: experiments/evidence/p064-local/{desc_summary.json,per_molecule.csv,parts_meta_<panel>.json}
"""
import json, os, shutil, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok

W = os.path.join(ROOT, 'data/processed/p064/local/{}')
EV = os.path.join(ROOT, 'experiments/evidence/p064-local')
ARMS = ('base', 'fg', 'xf', 'fg+xf')


def main():
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    kc = {}

    def keys_of(s):
        out = []
        for g in dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25):
            if g not in kc:
                kc[g] = metric_key(g)
            out.append(kc[g])
        return out

    summ, per_mol = {}, []
    for panel, parts in (('mb116', ['mb116']), ('e180_all1572', ['e180_400', 'e180_rest1172'])):
        V = pd.concat([pd.read_parquet(os.path.join(W.format(p), 'p064_variants.parquet')) for p in parts])
        for p in parts:
            m = json.load(open(os.path.join(W.format(p), 'p064_meta.json')))
            assert not any(m['identity_control'].values()) and m['overlap']['fg_and_xf'] == 0, (p, m['identity_control'], m['overlap'])
            shutil.copyfile(os.path.join(W.format(p), 'p064_meta.json'), os.path.join(EV, f'parts_meta_{p}.json'))
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        mids = sorted(tk)
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        R = {}
        for a in ARMS:
            L = [keys_of(S[f'{a}:post'][m]) for m in mids]
            R[a] = np.array([(l.index(tk[m]) + 1) if tk[m] in l else 26 for l, m in zip(L, mids)])
        rr = {a: np.where(R[a] <= 25, 1.0 / R[a], 0.0) for a in ARMS}
        res = dict(n_mol=len(mids), mrr25={a: float(rr[a].mean()) for a in ARMS})
        for a in ARMS[1:]:
            d, (lo, hi) = paired_delta_ci(rr['base'], rr[a])
            res[f'delta_{a}'] = dict(delta=float(d), ci95=[float(lo), float(hi)], n_up=int((R[a] < R['base']).sum()),
                                     n_down=int((R[a] > R['base']).sum()), n_list_changed=int(sum(S[f'{a}:post'][m] != S['base:post'][m] for m in mids)))
        res['additivity_gap'] = float((rr['fg+xf'] - rr['base']).sum() - (rr['fg'] - rr['base']).sum() - (rr['xf'] - rr['base']).sum())
        summ[panel] = res
        for i, m in enumerate(mids):
            per_mol.append(dict(panel=panel, molecule_id=m, **{f'rank_{a}': int(R[a][i]) for a in ARMS}))
        print(panel, json.dumps(res), flush=True)
    json.dump(summ, open(os.path.join(EV, 'desc_summary.json'), 'w'), indent=1)
    pd.DataFrame(per_mol).to_csv(os.path.join(EV, 'per_molecule.csv'), index=False)


if __name__ == '__main__':
    main()
