"""PROP-125 rules_add4 R4 (S2′): 最終の submission.csv が C の list (腕) を NB の stereo のセルと同じ式で stereo 除去した物か。
NB と同じ rdkit (2025.03.6) で回すため .venv_fwd で動かす (MolToSmiles の正規形は版で変わりうる)。
  腕の run: submission.csv == destereo(lists.json[腕])、off の run: submission.csv == destereo(submission_alpha_d.csv)。分子ごとの文字列一致を合否
出力: experiments/evidence/p125-smoke/s2prime.json
usage: scripts/run_limited.sh --cores 1 .venv_fwd/bin/python scripts/p125_s2p.py [--runs visible,visible_off,...]
"""
import argparse, json, os, re

import pandas as pd
from rdkit import Chem, RDLogger, __version__ as RDV

RDLogger.DisableLog('rdApp.*')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SM = os.path.join(os.path.realpath(os.path.join(ROOT, 'data/processed')), 'p125/smoke')
EV = os.path.join(ROOT, 'experiments/evidence/p125-smoke')
RUNS = ['visible', 'visible_off', 'visible_cap', 'e180_400', 'mb32_off', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
_STEREO = re.compile(r'[@/\\]')


def destereo(s):
    """NB の cell (PROP-026 stereo 除去) の _destereo の写し"""
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None if _STEREO.search(s) else s
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def destereo_list(lst):
    seen, out = set(), []
    for x in [x for x in lst if x]:
        y = destereo(x)
        if y is None or y in seen:
            continue
        seen.add(y); out.append(y)
    return out[:25]


def sub_lists(f):
    d = pd.read_csv(f)
    return {str(m): [x for x in str(s).split(';') if x] for m, s in zip(d.molecule_id, d.smiles.fillna(''))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=','.join(RUNS))
    a = ap.parse_args()
    rep = dict(rdkit=RDV, runs={})
    for n in a.runs.split(','):
        W = os.path.join(SM, n, 'kroot/kaggle/working')
        if not os.path.exists(os.path.join(W, 'submission.csv')):   # [rules_add5] 健全性で消えた run は記録して続ける
            rep['runs'][n] = dict(arm=None, n_mol=0, removed_by_health=True, pass_=False)
            print('[p125 s2p]', n, 'submission.csv が無い (健全性で消えた)', flush=True)
            continue
        h = json.load(open(os.path.join(W, 'p125_health.json')))
        arm = h['arm']
        sub = sub_lists(os.path.join(W, 'submission.csv'))
        src = sub_lists(os.path.join(W, 'p125/submission_alpha_d.csv')) if arm == 'off' else json.load(open(os.path.join(W, 'p125/lists.json')))[arm]
        bad = [m for m in sub if sub[m] != destereo_list(src.get(m) or [])]
        rep['runs'][n] = dict(arm=arm, n_mol=len(sub), same_mols=set(sub) == set(src), mismatch=len(bad), ex=bad[:5],
                              pass_=bool(set(sub) == set(src) and not bad))
        print('[p125 s2p]', n, json.dumps(rep['runs'][n], ensure_ascii=False), flush=True)
    rep['S2prime_pass'] = all(v['pass_'] for v in rep['runs'].values())
    json.dump(rep, open(os.path.join(EV, 's2prime.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p125 s2p] pass', rep['S2prime_pass'])
    assert rep['S2prime_pass'], 'S2′ が通らない'


if __name__ == '__main__':
    main()
