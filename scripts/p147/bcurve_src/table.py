import json, sys, numpy as np
D = '/tmp/claude-1000/-home-ubuntu-kaneko-work-space-enveda/42532971-cc77-4a42-9049-c4594c5d680c/scratchpad/bcurve'
cols = sys.argv[1]
R = json.load(open(f'{D}/score_{cols}.json'))
P = R['points']
LAY = ['C1', 'C2a', 'C2b', 'D_EV1']
fr = sorted({p['frac'] for p in P.values()})
for v in ('on', 'off'):
    print(f'== {v} 水準 (mean [min,max] over reps)')
    for f in fr:
        ps = [p for p in P.values() if p['frac'] == f]
        row = []
        for c in LAY:
            x = [p['lv'][v][c] for p in ps]
            row.append(f'{np.mean(x):.4f} [{min(x):.4f},{max(x):.4f}]')
        print(f, len(ps), ' | '.join(row))
    print(f'-- {v} d_vs_full (pt [lo,hi]) per point')
    for k, p in P.items():
        if p['d_vs_full'] is None: continue
        d = p['d_vs_full'][v]
        print(k, ' | '.join(f"{c}:{d[c]['pt']:+.4f}[{d[c]['lo']:+.4f},{d[c]['hi']:+.4f}]" for c in ('C1','C2a','C2b','D_EV1x')))
    # 傾き: rep ごとの最小二乗 (rep の 1× は base seeds0 を共有)
    for c in LAY:
        sl_all, sl_hf = [], []
        reps = sorted({p['rep'] for p in P.values() if isinstance(p['rep'], int)})
        base = P['1|b0']['lv'][v][c]
        for r in reps:
            xs = [np.log2(p['frac']) for p in P.values() if p['rep'] == r and p['frac'] < 1] + [0.0]
            ys = [p['lv'][v][c] for p in P.values() if p['rep'] == r and p['frac'] < 1] + [base]
            sl_all.append(np.polyfit(xs, ys, 1)[0])
            h = [p['lv'][v][c] for p in P.values() if p['rep'] == r and p['frac'] == 0.5]
            if h: sl_hf.append(base - h[0])
        print(f'slope {v} {c}: all {np.mean(sl_all):+.4f} [{min(sl_all):+.4f},{max(sl_all):+.4f}]  half→full {np.mean(sl_hf):+.4f} [{min(sl_hf):+.4f},{max(sl_hf):+.4f}]')
