"""PROP-099 U5 (記述、p099-impl-rule): jnp_c1 で腕 M (枠に msa) の合意の昇格 +8 が、最終の 1 位を替えなかった仕組みを段の保存物で追う。
段 = submission_pre68.csv (cell 23 の merge・昇格の後) → submission_p68.csv (p068) → submission.csv (最終)。none = p096/c1/none、M = p099/c1/M。
1 位が none と違う分子・正解の順位を段ごとに数える。出力 experiments/evidence/p099-impl/u5.json"""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key
W = {'none': os.path.join(MAIN, 'processed/p096/c1/none/kroot/kaggle/working'), 'M': os.path.join(MAIN, 'processed/p099/c1/M/kroot/kaggle/working')}
tr = pd.read_parquet(os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
truth = dict(zip(tr.molecule_id.astype(str), tr.key))
kc = {}
def k(s):
    if s not in kc:
        kc[s] = metric_key(s)
    return kc[s]
def rank(lst, t):
    seen = []
    for s in lst:
        x = k(s)
        if x and x not in seen:
            seen.append(x)
        if x == t:
            return len(seen)
    return None
out = {}
for f in ('submission_pre68.csv', 'submission_p68.csv', 'submission.csv'):
    L = {a: dict(zip(*[pd.read_csv(os.path.join(W[a], f))[c].astype(str) for c in ('molecule_id', 'smiles')])) for a in W}
    mids = sorted(truth)
    top_diff = [m for m in mids if k(L['M'][m].split(';')[0]) != k(L['none'][m].split(';')[0])]
    r = {a: {m: rank(L[a][m].split(';'), truth[m]) for m in top_diff} for a in W}
    out[f] = dict(top1_diff=len(top_diff), truth_top1_none=sum(r['none'][m] == 1 for m in top_diff), truth_top1_M=sum(r['M'][m] == 1 for m in top_diff),
                  truth_rank_M=[r['M'][m] for m in top_diff], truth_rank_none=[r['none'][m] for m in top_diff])
os.makedirs(os.path.join(ROOT, 'experiments/evidence/p099-impl'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p099-impl/u5.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
