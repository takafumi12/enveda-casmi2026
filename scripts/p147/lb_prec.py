"""PROP-147 考察レビュー 2 巡目 P3: 11-04 以降に値の前の中心で読んだ C・δ 系の LB を並べ、中心の上に出た物があるかと、
手元の得が C2a に偏っていたか (C2a 抜きの中心 / 中心) で分けた中心との差を数える (記述、判定に使わない)。

ledger (main の experiments/ledger.jsonl) の submission-*-lb の metric の miss_vs_center・center を読む。C2a 抜きの中心は
metric に列がある物はそこから、無い物は ledger の forecast の note・PROP の記述の値を下の C2A_OUT に写した (出典を併記)。
「C2a に偏る」= C2a 抜きの中心 / 中心 ≤ 1/3 (値の後に置いた記述の線。数を数える器で、判定の線ではない)。
出力: experiments/evidence/submission-p147-lb/lb_precedents.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p147/lb_prec.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN_LEDGER = '/path/to/enveda/experiments/ledger.jsonl'
OUT = os.path.join(ROOT, 'experiments/evidence/submission-p147-lb/lb_precedents.json')

# id → (中心, C2a 抜きの中心, 出典)。中心が metric に無い・2 つある物はここで固定する
C2A_OUT = {
    'submission-p125b-lb': (0.0075, 0.0004, 'metric.forecast.note (ρ 0.35 × D3_tt、C2a 抜き +0.0004)'),
    'submission-p125d-lb': (0.0092, 0.0018, 'metric.forecast.note (C2a 抜き +0.0018)'),
    'submission-p127-lb': (0.0097, 0.007, 'metric.forecast.note (C2a 抜き +0.007)'),
    'submission-p128d-lb': (0.0102, 0.0151, 'metric.c2a_excluded_center'),
    'submission-p128g-lb': (0.0194, 0.0165, 'metric.c2a_excluded_center'),
    'submission-p143-lb': (0.0031, -0.0001, 'metric.center_noC2a'),
    'submission-p145-lb': (0.00223, None, 'C2a 抜きの中心は無い。手元の D の内訳 C1 +0.0107・C2a +0.0102・C2b +0.0039 (PROP-145 §6) から C2a 抜き/D = 0.52'),
}
C2A_FLAG_MANUAL = {
    'submission-p145-lb': (False, 'C2a 抜き / D = (0.2·0.0107 + 0.3·0.0039) / 0.0064 = 0.52'),
    'submission-p135-lb': (True, 'p147-rule-lb4 の center_rule が「C2a に偏る得」の前例に挙げる (値は ledger に無い)'),
}
# PROP-147 の 4 欄 (lb.json、相関して実効 ~1 回)
P147 = os.path.join(ROOT, 'experiments/evidence/submission-p147-lb/lb.json')


def main():
    rows = [json.loads(l) for l in open(MAIN_LEDGER)]
    out = []
    for r in rows:
        i = r.get('id', '')
        if not (i.startswith('submission-') and i.endswith('-lb') and str(r.get('date', '')) >= '2026-11-04'):
            continue
        m = r.get('metric', {})
        if r.get('verdict') == 'invalid' or i == 'submission-p149-lb2' or i == 'submission-p147-lb':
            continue  # p149 は C 系でない (He の分子の配線の確かめ)、147 は下で lb.json から
        lbd = m.get('delta1', m.get('delta'))
        if i == 'submission-p130-lb':
            cen, miss = m['forecast']['delta_lb'], lbd - m['forecast']['delta_lb']
            note = '中心 2 つ (A −0.0013・B −0.0107) の中点'
        elif i == 'submission-p136a-lb':
            cen, miss, note = m['d_a']['center'], m['d_a']['miss_vs_center'], 'd_a (中心は assumed)'
        else:
            cen = m.get('center', (m.get('forecast') or {}).get('delta_lb'))
            miss = m.get('miss_vs_center', None if cen is None else lbd - cen)
            note = (m.get('forecast') or {}).get('source', '')
        assert lbd is not None and cen is not None and miss is not None, i
        c2o = C2A_OUT.get(i)
        flag, why = None, '記録なし'
        if c2o and c2o[1] is not None:
            flag, why = (c2o[1] / c2o[0]) <= 1 / 3, f'C2a 抜き {c2o[1]} / 中心 {c2o[0]} ({c2o[2]})'
        if i in C2A_FLAG_MANUAL:
            flag, why = C2A_FLAG_MANUAL[i]
        out.append(dict(id=i, prop=r.get('prop'), era_ev1=str(r.get('date', '')) >= '2026-11-09', lb_delta=lbd, center=cen, miss_vs_center=round(miss, 4), above=bool(miss > 0),
                        c2a_concentrated=flag, c2a_why=why, center_note=note))
    L = json.load(open(P147))
    e = L['entries']
    miss147 = [e[k]['resid_vs_center'] for k in e]
    out.append(dict(id='submission-p147-lb (4 欄の平均)', prop='PROP-147', era_ev1=True, lb_delta=round(sum(e[k]['delta'] for k in e) / len(e), 4),
                    center=round(sum(e[k]['center'] for k in e) / len(e), 4), miss_vs_center=round(sum(miss147) / len(miss147), 4),
                    above=False, c2a_concentrated=True, c2a_why='H_out / H_w: B2+守り −0.0003 / +0.0062 など (lb.json)', center_note='4 欄は相関して実効 ~1 回'))
    assert all(not x['above'] for x in out if x['prop'] == 'PROP-147')
    grp = {}
    for x in out:
        k = {True: 'c2a', False: 'not_c2a', None: 'unknown'}[x['c2a_concentrated']]
        for kk in ('all', k) + (('ev1_era_' + ('c2a' if x['c2a_concentrated'] else 'other'),) if x['era_ev1'] else ()):
            g = grp.setdefault(kk, dict(n=0, n_above=0, miss=[]))
            g['n'] += 1; g['n_above'] += int(x['above']); g['miss'].append(x['miss_vs_center'])
        continue
    for g in grp.values():
        g['mean_miss'] = round(sum(g['miss']) / len(g['miss']), 4); del g['miss']
    rep = dict(prop='PROP-147', id='p147-review2 (P3 の分母)', source=MAIN_LEDGER, rows=out, groups=grp,
               n_total=len(out), n_above=sum(x['above'] for x in out),
               era_note='ev1_era = 2026-11-09 以降 (PROP-133 から、EV1・A′ の器の中心)。それより前 (125〜130) は旧の D3 (MB32 が得の多くを作る) の中心',
               note='記述だけ。前例は土台・相手・C の系列を共有して強く相関する (125b・125d・127・128d・128g は同じ α_d の相手と C の系列、'
                    '129・129d・130 は δ の系列、133・135・137 は A′ の相手)。C2a に偏るかの線 1/3 は値の後に置いた数える器で判定の線ではない')
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(n_total=rep['n_total'], n_above=rep['n_above'], groups=grp), ensure_ascii=False))
    for x in out:
        print(x['id'], x['lb_delta'], x['center'], x['miss_vs_center'], x['c2a_concentrated'])


if __name__ == '__main__':
    main()
