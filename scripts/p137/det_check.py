"""PROP-137 段 2 線 2 (作り直しの決定性): NP_full と NP_full_det (同じ物の学び直し) の先頭 8 seed の txt の木の部分と予測が一致するか。
→ experiments/evidence/p137-s2/det.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p137/det_check.py
"""
import hashlib, json, os, pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
A = os.path.join(ROOT, 'data/processed/p137/fit/arms')
OUT = os.path.join(ROOT, 'experiments/evidence/p137-s2/det.json')


def trees(p):
    s = open(p).read()
    return s[s.index('Tree=0'):s.index('end of trees')]


def main():
    assert not os.path.exists(OUT), OUT
    ja = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/arms/NP_full.json')))
    jb = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/arms/NP_full_det.json')))
    sb = jb['seeds']
    assert sb == ja['seeds'][:8] and len(sb) == 8, (sb, ja['seeds'])
    per = {}
    for sd in sb:
        a = os.path.join(A, 'NP_full', 'models', f'NP_full_finaltrain_s{sd}.txt')
        b = os.path.join(A, 'NP_full_det', 'models', f'NP_full_det_finaltrain_s{sd}.txt')
        ta, tb = trees(a), trees(b)
        per[sd] = dict(trees_equal=ta == tb, n_tree_a=ta.count('Tree='), n_tree_b=tb.count('Tree='),
                       sha_trees_a=hashlib.sha256(ta.encode()).hexdigest()[:12], sha_trees_b=hashlib.sha256(tb.encode()).hexdigest()[:12])
    pa = pickle.load(open(os.path.join(A, 'NP_full', 'pred.pkl'), 'rb'))
    pb = pickle.load(open(os.path.join(A, 'NP_full_det', 'pred.pkl'), 'rb'))
    dmax = 0.0
    for l in pb['pred']:
        for sd in sb:
            for i in (0, 1):
                dmax = max(dmax, float(np.abs(pa['pred'][l][sd][i] - pb['pred'][l][sd][i]).max()))
    rep = dict(prop='PROP-137', stage='段 2 線 2 (作り直しの決定性)', seeds=sb, n_trees=dict(NP_full=ja['n_trees'], NP_full_det=jb['n_trees'],
               by_fold_a=ja['n_trees_by_fold'], by_fold_b=jb['n_trees_by_fold']), threads=dict(a=ja['threads'], b=jb['threads']),
               per_seed=per, pred_max_abs_7lanes=dmax,
               ok=bool(all(v['trees_equal'] for v in per.values()) and ja['n_trees'] == jb['n_trees'] and dmax == 0.0))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False)
    print('det', rep['ok'], rep['n_trees'], dmax)
    assert rep['ok'], rep


if __name__ == '__main__':
    main()
