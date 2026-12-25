"""PROP-096 段 2 (c) の基盤の identity (hidden の分岐): 本線 p097 を jnp_c1 で cell 17 を exec した腕 none と、cell 17 を capture から戻した
腕 none_inj が、最終の submission (250/250)・PubChem の枠・合意の表・merge の会計・健全性の値で一致するか。CPU のみ。
出力: experiments/evidence/p096-c1/identity.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p096_c1_identity.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
W = os.path.join(MAIN, 'processed/p096/c1')
EV = os.path.join(ROOT, 'experiments/evidence/p096-c1')


def wk(a):
    return os.path.join(W, a, 'kroot/kaggle/working')


def main():
    a, b = 'none', 'none_inj'
    sa, sb = pd.read_csv(os.path.join(wk(a), 'submission.csv')), pd.read_csv(os.path.join(wk(b), 'submission.csv'))
    m = sa.merge(sb, on='molecule_id', suffixes=('_a', '_b'))
    out = dict(n=len(sa), n_b=len(sb), submission_identical=int((m.smiles_a == m.smiles_b).sum()))
    for f in ('pc_lists.json', 'p086_agree.json', 'run_manifest.json', 'p070_health.json', 'p086_health.json', 'casmi_health.json'):
        A, B = json.load(open(os.path.join(wk(a), f))), json.load(open(os.path.join(wk(b), f)))
        for k in ('secs', 'gpu'):
            if isinstance(A, dict):
                A.pop(k, None); B.pop(k, None)
        out[f] = A == B
        if not out[f] and isinstance(A, dict):
            out[f + '_diff_keys'] = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))[:20]
    rb = json.load(open(os.path.join(W, b, 'run.json')))
    out['soft_fail_b'] = rb.get('soft_fail')
    out['ok'] = out['submission_identical'] == out['n'] == out['n_b'] and all(out[f] for f in ('pc_lists.json', 'p086_agree.json', 'run_manifest.json', 'p070_health.json', 'p086_health.json'))
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    assert out['ok'], out


if __name__ == '__main__':
    main()
