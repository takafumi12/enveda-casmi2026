"""PROP-136 S3-6 の smoke (scripts/p136d_smoke_chain.sh) の最後: 区画ごとに δ_R+守りの NB の記録を集め、測る版と並べる (記述、止める線ではない)。

  (a) 守りの発火の割合: p128_health.json の fire.frac (C を使う分子のうち守りが発火した割合) と、測る版 (S3-5 の特徴のずれの検査、
      experiments/evidence/p136-s3/s3_5_skew.json の lanes.<lane>.fire_s = R_s の注入の列 + NP_full@R + θ q50、候補は O の A の集合) を並べる。
      NB の候補は R_s の engine 1 の A の集合なので同じ値にはならない。読みの帯は値の前に決めた: 測る版の 3 lane の幅 0.09〜0.11 に、
      lane の 2 項の SE (√(p(1−p)/n)、n = C を使う分子) の 2 倍を足した内なら「NB の守りは測る版と同じ働き」
  (b) 付加イオンの数が同点の問い: comp の test.parquet で分子ごとの adduct の最頻が 2 種以上で同点の分子の割合
      (engine 1 の `max(set(adducts), key=...)` が PYTHONHASHSEED で替わりうる問い、21 人目の injid の確かめ)。NB は 1 process で固定できないので記述
  (c) engine 1 の健全性 (p136_e1.json)・I2 の入口の行・注入の失敗 (p128_health.json の e1)
出力: experiments/evidence/p136-smoke-d/final.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/smoke_d_final.py <smoke の dir> <comp の dir の json (区画 → dir)>
"""
import json, math, os, re, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
EV = os.path.join(ROOT, 'experiments/evidence/p136-smoke-d')
SKEW = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_5_skew.json')))['lanes']
BAND = (0.09, 0.11)


def tie_frac(comp):
    T = pd.read_parquet(os.path.join(comp, 'test.parquet'), columns=['molecule_id', 'adduct'])
    n = t = 0
    for _m, g in T.groupby('molecule_id', sort=False):
        c = g.adduct.astype(str).value_counts()
        n += 1
        t += int(len(c) >= 2 and c.iloc[0] == c.iloc[1])
    return dict(n_mol=n, n_tie=t, frac=t / max(n, 1))


def main(sm, comps):
    out = {}
    for n in sorted(os.listdir(sm)):
        w = os.path.join(sm, n)
        if not os.path.isfile(os.path.join(w, 'run.json')) or n == 'fault':
            continue
        wk = os.path.join(w, 'kroot/kaggle/working')
        r = json.load(open(os.path.join(w, 'run.json')))
        h = json.load(open(os.path.join(wk, 'p128_health.json')))
        e1 = json.load(open(os.path.join(wk, 'p136_e1.json')))
        log = open(os.path.join(w, 'run.log'), errors='replace').read()
        i2 = sorted(set(re.findall(r'^\[p136\] I2 Rs (\S+) ', log, re.M)))
        fr, used = float(h['fire']['frac']), int(h['used'])
        se = math.sqrt(fr * (1 - fr) / max(used, 1))
        lo, hi = BAND[0] - 2 * se, BAND[1] + 2 * se
        d = dict(ok=r.get('ok'), error=(r.get('error') or '')[:200], secs=round(r.get('secs', 0)), hidden=h.get('hidden'), theta_on=h.get('theta_on'),
                 arm=h.get('arm'), n_trees=h.get('n_trees'), used=used, fire_frac=fr, fire_n=h['fire']['n'], no_e=h.get('no_e'),
                 e1_inject=dict(mols=h['e1']['mols'], ok_mols=h['e1']['ok_mols'], err=h['e1']['err'], err_kind=h['e1']['err_kind'], keyne_frac=h['e1']['keyne_frac']),
                 e1_rows=dict(ok_frac=h['e1_rows']['ok_frac'], allzero=h['e1_rows']['allzero'], allnan=h['e1_rows']['allnan']),
                 why=h.get('why'), g0=h.get('g0'), g3=h.get('g3'), health_bad=h.get('bad'),
                 engine1=dict((k, e1.get(k)) for k in ('bank', 'bank_type', 'n_run', 'n_el0', 'n_el_nonzero', 'base_nonempty', 'bad')), i2_roles=i2)
        if n in SKEW:
            d['fire_measured'] = dict(fire_s=SKEW[n]['fire_s'], fire_m=SKEW[n]['fire_m'], band=list(BAND), se=se, read_band=[lo, hi],
                                      inside=bool(lo <= fr <= hi), note='帯は値の前に決めた (docstring (a))')
        if n in comps:
            d['adduct_tie'] = tie_frac(comps[n])
        out[n] = d
    json.dump(out, open(os.path.join(EV, 'final.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    for n, d in out.items():
        print('[p136d final]', n, 'ok', d['ok'], 'used', d['used'], 'fire', round(d['fire_frac'], 4), d.get('fire_measured', {}).get('inside'),
              'tie', d.get('adduct_tie', {}).get('frac'), 'e1 err', d['e1_inject']['err'], 'I2', len(d['i2_roles']))
    assert all(d['health_bad'] == [] and not d['engine1']['bad'] for d in out.values()), '健全性の bad が空でない区画がある'


if __name__ == '__main__':
    main(sys.argv[1], json.loads(sys.argv[2]))
