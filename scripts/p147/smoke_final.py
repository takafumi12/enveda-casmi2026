"""PROP-147 段 4 の smoke の最後 (欄ごとの smk_final と、5 欄の後の --cross)。
  <欄>    : 区画 (visible・mm2a_0・mm2a_1) ごとに submission.csv を δ_R の smoke (data/processed/p136/smoke_d/<区画>) と分子ごとに比べ (違う分子の数・1 位が
            違う分子の数)、健全性 (p128 の発火・p147 の stk / p145 の pop)・時間を記録 → experiments/evidence/p147-smoke/<欄>/final.json
  --cross : rule p147-rule-lb4 の quota.assert_previous_submission (4): B2 守りなし と B2+守り の答えが 1 分子以上違う・各欄の答えが δ_R と 1 分子以上違う。
            visible は 12 分子で守りの発火が 0 になりうるので、区画ごとの数を並べ、assert は区画の和 (visible + mm2a の 2 区画) で読む
            → experiments/evidence/p147-smoke/cross.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/smoke_final.py <欄> | --cross
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke')
REF = os.path.join(PR, 'p136/smoke_d')
SECT = ('visible', 'mm2a_0', 'mm2a_1')
KS = ('p147b2', 'p147b2o', 'p147b3n', 'p147b3c', 'p147ap')


def sub(d):
    s = pd.read_csv(os.path.join(d, 'kroot/kaggle/working/submission.csv'))
    return dict(zip(s.molecule_id.astype(str), s.smiles.fillna('').astype(str)))


def cmp(a, b):
    assert set(a) == set(b), ('分子の集合が違う', len(a), len(b))
    return dict(n=len(a), diff=sum(a[m] != b[m] for m in a), diff_top1=sum(a[m].split(';')[0] != b[m].split(';')[0] for m in a))


def one(k):
    sm = os.path.join(PR, 'p147/smoke', k)
    res = dict(prop='PROP-147', kernel=k, sections={})
    for s in SECT:
        d = os.path.join(sm, s); wk = os.path.join(d, 'kroot/kaggle/working')
        r = json.load(open(os.path.join(d, 'run.json'))); r0 = json.load(open(os.path.join(REF, s, 'run.json')))
        h8 = json.load(open(os.path.join(wk, 'p128_health.json')))
        hx = json.load(open(os.path.join(wk, 'p145_health.json' if k == 'p147ap' else 'p147_health.json')))
        res['sections'][s] = dict(vs_dR=cmp(sub(d), sub(os.path.join(REF, s))), secs=r.get('secs'), secs_dR=r0.get('secs'), ok=r.get('ok'),
                                  error=(r.get('error') or '')[:200], soft_fail=r.get('soft_fail', []), fire=h8.get('fire', {}).get('n'),
                                  fire_frac=h8.get('fire', {}).get('frac'), used=h8.get('used'), sub=h8.get('sub'), theta_on=h8.get('theta_on'), health=hx)
    os.makedirs(os.path.join(EV, k), exist_ok=True)
    json.dump(res, open(os.path.join(EV, k, 'final.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p147 smoke_final]', k, {s: (v['vs_dR']['diff'], v['fire'], v['secs']) for s, v in res['sections'].items()}, flush=True)


def cross():
    KS = [k for k in globals()['KS'] if os.path.isfile(os.path.join(EV, k, 'final.json'))]   # G3′ の線で出さない欄は smoke しない
    assert 'p147b2' in KS and 'p147b2o' in KS, KS
    S = {k:{s: sub(os.path.join(PR, 'p147/smoke', k, s)) for s in SECT} for k in KS}
    R0 = {s: sub(os.path.join(REF, s)) for s in SECT}
    res = dict(prop='PROP-147', rule='p147-rule-lb4 quota.assert_previous_submission (4)', b2o_vs_b2={s: cmp(S['p147b2o'][s], S['p147b2'][s]) for s in SECT},
               vs_dR={k: {s: cmp(S[k][s], R0[s]) for s in SECT} for k in KS})
    res['pass_'] = dict(b2o_vs_b2=sum(v['diff'] for v in res['b2o_vs_b2'].values()) >= 1,
                        **{f'{k}_vs_dR': sum(v['diff'] for v in res['vs_dR'][k].values()) >= 1 for k in KS})
    res['visible_only'] = dict(b2o_vs_b2=res['b2o_vs_b2']['visible']['diff'] >= 1, **{k: res['vs_dR'][k]['visible']['diff'] >= 1 for k in KS})
    json.dump(res, open(os.path.join(EV, 'cross.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p147 smoke cross]', res['pass_'], 'visible', res['visible_only'], flush=True)
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    a = sys.argv[1]
    cross() if a == '--cross' else one(a)
