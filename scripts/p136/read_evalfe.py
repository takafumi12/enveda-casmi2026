"""PROP-136 段 1 の ranker の (動) の読み (記述、止める線にしない): rules.json の repro.moving_bands_descriptive.ranker_evalfe。

evalfe を Ahmed と同じ設定 (構造 5 割り・300 木・bag 3) で R の行に回した seed 0 (v1_all5_b3) と seed 1 (v1_all5_b3_s1) の
new の MRR を、Ahmed の v1_all5_b3.json (seed 0) と 5 つの cell (ALL の np・nplib・all、c1 の np・nplib) で並べる。
帯 = ± max(0.02, 2 × |seed 0 − seed 1|) (cell ごと)。参考に base (家族の列なし) と d も並べる。
usage: python scripts/p136/read_evalfe.py s|m <out.json>
"""
import json
import math
import os
import sys

D = '/path/to/enveda/data/processed/p136'
AHMED = f'{D}/ahmed_pkg/v1fe_sim1x/eval/v1_all5_b3.json'
CELLS = [('np', 'ALL'), ('nplib', 'ALL'), ('all', 'ALL'), ('np', 'c1'), ('nplib', 'c1')]
AHMED_NEW = {('np', 'ALL'): 0.8781, ('nplib', 'ALL'): 0.9068, ('all', 'ALL'): 0.9171, ('np', 'c1'): 0.8938, ('nplib', 'c1'): 0.9447}


def tab(p):
    d = json.load(open(p))
    return d, {(r['fold'], r['regime']): r for r in d['table']}


def main():
    name, out = sys.argv[1], sys.argv[2]
    ev = f'{D}/tab_{name}/work/analysis/v1fe/sim1x/eval'
    da, A = tab(AHMED)
    d0, T0 = tab(f'{ev}/v1_all5_b3.json')
    d1, T1 = tab(f'{ev}/v1_all5_b3_s1.json')
    assert d0['seed'] == 0 and d1['seed'] == 1 and d0['bag'] == d1['bag'] == da['bag'] == 3 and d0['rounds'] == da['rounds'] == 300
    assert set(d0['new_feats']) == set(da['new_feats']) == set(d1['new_feats']), '新しい列の集合が Ahmed と違う'
    rows, missing = [], []
    cells = CELLS if name == 's' else CELLS + [('all', 'c1'), ('all', 'c2'), ('all', 'c3')]
    for c in cells:
        a, r0, r1 = A[c], T0.get(c), T1.get(c)
        if c in AHMED_NEW:
            assert abs(a['new'] - AHMED_NEW[c]) < 5e-5, (c, a['new'])
        if name == 'm' and (r0 is None or r0['n'] == 0 or math.isnan(r0['new'])):
            missing.append('%s/%s' % c)   # R_m の問いは fold が excl だけ (np・nplib の割りが無い) → all の cell だけ並べる
            continue
        assert r0['n'] > 0 and not math.isnan(r0['new']), c
        band = max(0.02, 2 * abs(r0['new'] - r1['new']))
        diff = r0['new'] - a['new']
        rows.append(dict(fold=c[0], regime=c[1], n_R=r0['n'], n_ahmed=a['n'], new_R_s0=round(r0['new'], 4), new_R_s1=round(r1['new'], 4),
                         new_ahmed=round(a['new'], 4), diff_s0=round(diff, 4), band=round(band, 4), inside=abs(diff) <= band,
                         base_R=round(r0['base'], 4), base_ahmed=round(a['base'], 4), d_R=round(r0['d'], 4), d_ahmed=round(a['d'], 4)))
    doc = dict(rule='rules.json repro.moving_bands_descriptive.ranker_evalfe (記述、止める線にしない)', arm=name,
               n_groups=dict(R=d0['n_groups'], ahmed=da['n_groups']), p136_no_g=d0.get('p136_no_g'),
               time_s=dict(s0=round(d0['time_s']), s1=round(d1['time_s'])), rows=rows, missing_cells=missing,
               note=('R_m は問いが違う (練習問題の構造ごと外した側、§2.5) ので Ahmed との差は記述' if name == 'm' else None),
               n_inside=sum(r['inside'] for r in rows), n_cells=len(rows))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(doc, open(out, 'w'), indent=1, ensure_ascii=False)
    for r in rows:
        print(f"{r['fold']:6s} {r['regime']:4s} n {r['n_R']:5d}/{r['n_ahmed']:5d}  R s0 {r['new_R_s0']:.4f} s1 {r['new_R_s1']:.4f}  Ahmed {r['new_ahmed']:.4f}"
              f"  差 {r['diff_s0']:+.4f} 帯 ±{r['band']:.4f} {'内' if r['inside'] else '外'}  (base R {r['base_R']:.4f} / A {r['base_ahmed']:.4f})")
    print(f"帯の内 {doc['n_inside']}/{doc['n_cells']}")


if __name__ == '__main__':
    main()
