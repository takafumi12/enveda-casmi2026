"""PROP-056 段 1 の採点と線 (線は p056-prereg で固定、PROP-056 §3.2)。

採点の本体は p054_score (読むだけ、import して module の REP・OUT・ARMS・MAIN・CTRL を差し替える。stereo 除去 + casmi.metric の key)。
  主:     REP = data/processed/p056/replay、arm = P⊥ (主) / C-shuf⊥ (G1-c) / C-pop・P-coef・S3 (記述) → experiments/evidence/p056-g0/
  noGL15: REP = data/processed/p056/replay_noGL15、arm = P⊥ → experiments/evidence/p056-g0/noGL15/ (記述: GL との二重計上)
線 (点推定): R0-a identity (base vs p042: MB116 116/116・E180 ≥ 99%) / R0-b (再生の meta の r0b が base・P⊥ で一致) /
  G1: P⊥ で D(0.40) > 0 ∧ D(0.52) > 0 ∧ D′(0.52) > 0 / G1-c: ΔE180-MH(P⊥) − ΔE180-MH(C-shuf⊥) > 0 / 動いた分子 (P⊥) ≥ 8
  G1-c 不通過は「mf の行の整合を調べる」(閉じる前に配線の確認)
記述: panel ごとの正解の pop (list に正解がある分子) の中央値・四分位と基準の MRR、二重計上 = Δ(P⊥−base | GL) − Δ(P⊥−base | noGL15)、
  P⊥ と S3 の最終 1 位が違う分子数
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p056_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p054_score as S                                       # noqa: E402

ROOT = os.path.dirname(HERE)
REP_MAIN = os.path.join(ROOT, 'data/processed/p056/replay')
REP_NOGL = os.path.join(ROOT, 'data/processed/p056/replay_noGL15')
EV = os.path.join(ROOT, 'experiments/evidence/p056-g0')
MAIN, SHUF = 'P⊥', 'C-shuf⊥'
DESCR = ['C-pop', 'P-coef', 'S3']


def run(rep, out, arms, ctrl):
    S.REP, S.OUT, S.ARMS, S.MAIN, S.CTRL, S.SHUF = rep, out, arms, MAIN, ctrl, ctrl
    os.makedirs(out, exist_ok=True)
    S.main()
    return json.load(open(os.path.join(out, 'g0.json')))


def main():
    g = run(REP_MAIN, EV, [MAIN, SHUF] + DESCR, SHUF)
    meta = {p: json.load(open(os.path.join(REP_MAIN, p, 'p054_replay_meta.json'))) for p in S.SRCS}
    r0b = all(meta[p]['r0b'][a]['match'] for p in S.SRCS for a in ('base', MAIN))
    s = g[MAIN]
    g1 = s['D0.40'] > 0 and s['D0.52'] > 0 and s['Dsibw0.52'] > 0
    g1c_diff = s['dE180_MH'] - g[SHUF]['dE180_MH']
    meas = s['n_moved'] >= S.MIN_MOVED
    lines = dict(R0a_identity=bool(g['identity_ok']), R0b_impl=bool(r0b), G1=bool(g1), G1c_vs_Cshuf=bool(g1c_diff > 0),
                 G1c_diff=float(g1c_diff), measurable=bool(meas), n_moved=int(s['n_moved']))
    if not (g['identity_ok'] and r0b):
        verdict = 'invalid'
    elif not meas:
        verdict = 'closed (測定不能)'
    elif not g1:
        verdict = 'closed-at-stage1 (G1 不通過)'
    elif not g1c_diff > 0:
        verdict = 'hold (G1-c 不通過: mf の行の整合を調べる)'
    else:
        verdict = 'pass-stage1 (段 2 へ)'
    pm = pd.read_parquet(os.path.join(EV, 'per_molecule.parquet')).set_index('molecule_id')
    rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
    know = {}
    for k in ('MB116', 'E180_MH', 'E180_noMH'):
        sub = pm[pm.panel == k]
        tp = sub.truth_pop.dropna()
        know[k] = dict(n=len(sub), n_truth_in_list=len(tp), base_mrr=float(rr(sub.r_base.to_numpy()).mean()),
                       base_top1=float((sub.r_base == 1).mean()),
                       truth_pop_q=[float(x) for x in np.quantile(tp, [0.25, 0.5, 0.75])] if len(tp) else None)
    diff_top1 = {k: int((pm[pm.panel == k][f'r_{MAIN}'].eq(1) != pm[pm.panel == k]['r_S3'].eq(1)).sum()) for k in know}
    res = dict(lines=lines, verdict_stage1=verdict, knowledge_by_panel=know, top1_hit_differs_Pperp_vs_S3=diff_top1,
               r0b={p: meta[p]['r0b'] for p in S.SRCS},
               summary={a: {k: g[a][k] for k in ('D0.40', 'D0.52', 'D0.52_ci', 'Dsibw0.52', 'dE180_MH', 'dE180_MH_sib',
                                                 'dE180_MH_nosib', 'dE180_noMH', 'dPI_MB116', 'n_moved')} for a in [MAIN, SHUF] + DESCR})
    if all(os.path.exists(os.path.join(REP_NOGL, p, 'p054_variants.parquet')) for p in S.SRCS):
        gn = run(REP_NOGL, os.path.join(EV, 'noGL15'), [MAIN], MAIN)
        res['noGL15'] = dict(dE180_MH_noGL=gn[MAIN]['dE180_MH'], dE180_MH_GL=s['dE180_MH'],
                             double_count=float(s['dE180_MH'] - gn[MAIN]['dE180_MH']),
                             dE180_noMH_noGL=gn[MAIN]['dE180_noMH'], base_mrr_noGL=gn['base_mrr'], base_mrr_GL=g['base_mrr'])
    g['lines'], g['verdict_stage1'] = lines, verdict          # p054_score の G1c_vs_Cpop は CTRL = C-shuf⊥ での値なので名前を直す
    g['p056'] = res
    json.dump(g, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    json.dump(res, open(os.path.join(EV, 'stage1.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
