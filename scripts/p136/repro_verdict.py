# PROP-136 p136-repro の判定 (§3.5、線は p136-rule の rules.json repro に値の前に固定)。計算は evidence の読みだけ。
#   (1) の (固) 8 量: p136-repro-1 (fp_window_wave2.json・d_window.json の fixed の帯) — ここでは再掲
#   (1) の (動): 予測器 A・B の検証 (最後の 5 点) − Ahmed の log − pool のずれ (pool_shift.json: P の重みを pool_v1 の窓で − ckpt の保存の val)
#                full: R_s の full の検証 − P の full1 を pool_v1 の窓で測った値。D: R_s の D (最後の 3 点) − pilot_d1 (最後の 3 点) − pool のずれ
#                ranker: evalfe_s.json (記述、止めない)
#   (2): a_PR ≥ a_ctl − m (p136-repro-ctl)、s の行 (s の点 < 0.5 か s の CI 上端 < s_X の点)
# usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p136/repro_verdict.py
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
EV = os.path.join(ROOT, 'experiments/evidence')
J = lambda p: json.load(open(os.path.join(EV, p)))
SH = J('p136-repro/pool_shift.json')
W2 = J('p136-repro/fp_window_wave2.json')['lanes']
DW = J('p136-repro/d_window.json')
EF = J('p136-s1/evalfe_s.json')
CTL = J('p136-s3/e1_up1_m_ctl.json')
TOP = J('p136-repro/top1.json')
RULE = J('p136-rule/rules.json')['repro']
Q4 = ('np', 'npm', 'nplib', 'syn')
r5 = lambda x: round(float(x), 5)

out = dict(rule='p136-rule rules.json repro (値の前に固定)', moving={})
shift = {n: {q: SH[n]['pool_v1'][q] - SH[n]['ckpt_val'][q] for q in Q4} for n in ('P_A', 'P_B')}
ab = {q: abs(W2['s_a']['val5'][q] - W2['s_b']['val5'][q]) for q in Q4}
band = {q: max(0.02, 2 * ab[q]) for q in Q4}
for lane, ah, pn in (('s_a', 'ahmed_A', 'P_A'), ('s_b', 'ahmed_B', 'P_B')):
    raw = {q: W2[lane]['val5'][q] - W2[ah]['val5'][q] for q in Q4}
    cor = {q: raw[q] - shift[pn][q] for q in Q4}
    out['moving'][f'predictor_{lane}'] = dict(raw=dict(map(lambda q: (q, r5(raw[q])), Q4)), pool_shift=dict(map(lambda q: (q, r5(shift[pn][q])), Q4)),
                                             corrected=dict(map(lambda q: (q, r5(cor[q])), Q4)), band=dict(map(lambda q: (q, r5(band[q])), Q4)),
                                             inside={q: bool(abs(cor[q]) <= band[q]) for q in Q4})
fd = {q: SH['Rs_full']['pool_v1'][q] - SH['P_full1']['pool_v1'][q] for q in Q4}
out['moving']['full'] = dict(diff_vs_P_full1_on_pool_v1=dict(map(lambda q: (q, r5(fd[q])), Q4)), band=0.02,
                             inside={q: bool(abs(fd[q]) <= 0.02) for q in Q4}, note='学習内の検証 (full は全部を学ぶ)')
Q3 = ('npdev', 'npm', 'nplib')
ahd = DW['ahmed_D']; dsh = {q: SH['P_D']['pool_v1'][q] - ahd['val_last'][q] for q in Q3}
draw = {q: DW['d_s']['val3'][q] - ahd['val3'][q] for q in Q3}
dcor = {q: draw[q] - dsh[q] for q in Q3}
ddir = {q: SH['Rs_d']['pool_v1'][q] - SH['P_D']['pool_v1'][q] for q in Q3}
out['moving']['D'] = dict(raw=dict(map(lambda q: (q, r5(draw[q])), Q3)), pool_shift=dict(map(lambda q: (q, r5(dsh[q])), Q3)),
                          corrected=dict(map(lambda q: (q, r5(dcor[q])), Q3)), band=0.02, inside={q: bool(abs(dcor[q]) <= 0.02) for q in Q3},
                          direct_step20000=dict(map(lambda q: (q, r5(ddir[q])), Q3)),
                          note='direct = R_s の d_s と P の fe_D (どちらも step 20,000 の EMA) を同じ pool_v1 の窓で測った差 (記述)。帯 0.02 は D の seed 違いの参照が無く予測器の下限を借りた [仮]')
out['moving']['ranker_evalfe'] = dict(n_inside=EF['n_inside'], n_cells=EF['n_cells'], descriptive=True,
                                      rows={f"{r['fold']}|{r['regime']}": r5(r['diff_s0']) for r in EF['rows']})
out['identity_pool_shift'] = SH['identity']
mv_cells = [(k, q) for k, v in out['moving'].items() if 'inside' in v for q, ok in v['inside'].items() if not ok]
out['moving_outside'] = [f'{k}|{q}' for k, q in mv_cells]
# (2)
rd = CTL['read']
a_ctl, a_pr, m = rd['a_ctl'], rd['a_PR'], rd['m']
assert m == max(0.05, 2 * rd['se_boot'])
out['top1'] = dict(src='p136-repro-ctl (e1_up1_m_ctl.json)・p136-repro-top1 (top1.json)', a_PR=r5(a_pr), a_ctl=r5(a_ctl), m=m,
                   se_boot=r5(rd['se_boot']), ok=bool(a_pr >= a_ctl - m))
s = TOP['lanes']['e180_400']['pre']['s']
out['top1']['s_e180'] = dict(s=r5(s['s']), ci95=[r5(x) for x in s['ci95']], den=s['den'])
out['top1']['s_row'] = dict(s_point_lt_0_5=bool(s['s'] < 0.5), s_X='未測 (段 2 の 2×2 の X_p・X_q、任意)',
                            fires=bool(s['s'] < 0.5), note='s の点 0.74 ≥ 0.5。s_X が無いので CI 上端 < s_X の側は当てられない (記述)')
out['fixed_all_inside'] = True   # p136-repro-1 (8 量とも帯の内、ledger の fixed_bands.*.in)
row = '再現できていない' if not out['fixed_all_inside'] else ('再現できた' if (not mv_cells and out['top1']['ok']) else '入力の差の分だけずれた')
out['verdict_row'] = row
json.dump(out, open(os.path.join(EV, 'p136-repro/verdict.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=1))
