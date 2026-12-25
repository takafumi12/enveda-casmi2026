"""PROP-135 段 ③ (記述): visible の submission の行ごとの一致 (top1・集合・並び) と、腕の対で最初に違う順位。
U2 の線ではなく記述 (線は rules_w9.json の W9d・W9e)。visible は train の抜粋なので統計には使わない (候補を作る 12 分子だけ)。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p135/sub_lists.py <out.json>
"""
import csv, json, sys

P = '/path/to/enveda/data/processed'
S = {'web135': f'{P}/p135/web/submission.csv', 'loc135': f'{P}/p135/smoke/visible/kroot/kaggle/working/submission.csv',
     'weba': f'{P}/p133/web/a/submission.csv', 'loca': f'{P}/p133/smoke/visible_a/kroot/kaggle/working/submission.csv',
     'webd': f'{P}/p133/web/d/submission.csv'}


def load(p):
    rows = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(open(p))}
    assert len(rows) == 400, (p, len(rows))
    return rows


R = {k: load(v) for k, v in S.items()}
ids = sorted(R['web135'])
assert all(sorted(r) == ids for r in R.values())
multi = [i for i in ids if max(len(R[k][i]) for k in R) > 1]
assert len(multi) == 12, len(multi)


def cmp(a, b):
    out = dict(all=dict(same_list=0, same_set=0, same_top1=0), multi=dict(same_list=0, same_set=0, same_top1=0), first_diff=[])
    for i in ids:
        x, y = R[a][i], R[b][i]
        for g in (['all', 'multi'] if i in multi else ['all']):
            out[g]['same_list'] += x == y; out[g]['same_set'] += set(x) == set(y); out[g]['same_top1'] += x[0] == y[0]
        if i in multi:
            out['first_diff'].append(next((k + 1 for k in range(min(len(x), len(y))) if x[k] != y[k]), None))
    return out


res = dict(prop='PROP-135', stage='段 ③ submission-p135-lb の記述 (visible の 12 分子)', n_rows=400, n_multi=12,
           pairs={f'{a}_vs_{b}': cmp(a, b) for a, b in [('loc135', 'web135'), ('weba', 'web135'), ('loca', 'loc135'), ('webd', 'web135'), ('loca', 'weba')]})
res['first_diff_web_a_vs_135_eq_local'] = res['pairs']['weba_vs_web135']['first_diff'] == res['pairs']['loca_vs_loc135']['first_diff']
json.dump(res, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
for k, v in res['pairs'].items():
    print(k, v['multi'], v['first_diff'])
print('web の a→135 の最初の差 = 手元:', res['first_diff_web_a_vs_135_eq_local'])
