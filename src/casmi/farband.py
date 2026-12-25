"""遠い帯の併記 (PROP-138 段 1、評価プロトコル §4.0.3)。

「遠い帯」= EV1 の分子の正解構造と、前段が学ぶ構造 (roles_v2 の役割 upstream、260,661 構造) との ECFP4 (r2・2048 bit) の
Tanimoto の最大 (同じ key14 を除く) が 0.70 未満の分子。近さは C2 (C2a・C2b) でだけ「学んだ物からの遠さ」を表す
(C1 は構造は upstream に居ないが、同じ構造の別のスペクトルを前段が学んでいる) ので、D_far は C2 だけで取る。

  D_far = 0.3·C2a(遠い帯) + 0.3·C2b(遠い帯)   (D_EV1 と同じ重み、足して 1 に直さない)
  A     = 0.3·C2a(全分子)  + 0.3·C2b(全分子)   (D_EV1 から C1 を除いた量。A + 0.2·C1 = D_EV1)

CI は判定の器 (`judge.boot_cell_v119` → `BootV114`) と同じ塊の bootstrap (層ごとに同じ seed で独立に引いて足す)。遠い帯の平均は
同じ塊の添字で「遠い帯の分子の和 / 遠い帯の分子の数」を取るので、A と D_far は paired。τ (seed の揺れ) を渡せば hi_s の形
(`summ_v117`) で ±1.96·√(SE² + τ²)。

読み (主の量・tie の線・LB へ進める門は替えない、記述と第 2 段の材料):
  遠い帯で得 = D_EV1 が tie かつ D_far の lo_s > 0 かつ点 ≥ LINE_FAR
  遠い帯で損 = D_EV1 が positive かつ D_far の hi_s < 0
  ラベルには、遠い帯に特有か (同じ添字の F − A の CI) を添える (`specificity`、考察レビュー B1)。C1 と C2 の交換で
  D_EV1 が tie / positive になった施策は、C2 全体の得・損だけで「遠い帯で得 / 損」と出る (p133 の D − C)

numpy・pandas だけ (rdkit を import しない)。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from casmi.judge import BootV114, summ_v117

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TC_PATH = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed', 'p138', 'farband_ev1.parquet')
CUT = 0.70
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
W_FAR = {'C2a': 0.3, 'C2b': 0.3}
NB, BSEED = 2000, 20261108                 # 判定の器 (scripts/p134/fit.py) と同じ
N_EV1 = 1571
# 遠い帯の床と線 (p138-s1 で δ@up1 の 16 seed を 8 / 8 に 200 回分けた D_far の差の RMS、rng 20261108)
FLOOR_FAR = 0.001557                        # 実測 0.0015575 (D_EV1 の床 0.0011080 は p134-base と差 0 で再現、比 1.41)
LINE_FAR = 2 * FLOOR_FAR
TAU_D_EV1 = 0.0011                          # 評価プロトコル §4.0 の τ の既定 (基準の床)
BANDS = (0.0, 0.40, 0.55, 0.70, 0.85, 1.0)
BLAB = ('<0.40', '0.40-0.55', '0.55-0.70', '0.70-0.85', '>=0.85')


def load_tc(ids=None, path: str = TC_PATH) -> pd.DataFrame:
    """近さの表 (molecule_id を index)。表が無い・分子が欠ける・NaN・範囲外は assert で落とす"""
    assert os.path.exists(path), f'近さの表が無い: {path} (scripts/p138/build_tc_table.py)'
    T = pd.read_parquet(path)
    assert T.molecule_id.is_unique and len(T) == N_EV1, f'近さの表の分子が {len(T)} (EV1 は {N_EV1})'
    assert T.tc_up.notna().all() and T.tc_up.between(0, 1).all(), '近さに NaN か範囲外'
    T = T.set_index('molecule_id')
    if ids is not None:
        ids = pd.Index(pd.Series(ids).astype(str))
        miss = ids.difference(T.index)
        assert len(miss) == 0, f'近さの表に居ない分子 {len(miss)} (例 {list(miss[:3])})'
        T = T.reindex(ids)
    return T


def band_of(tc, right: bool = False):
    """5 帯の名前。既定は左閉じ ([0.70, 0.85) …、遠い帯 = tc < 0.70 と揃う)。right=True は pd.cut の右閉じ (next-moves §1.3 の数え直し)"""
    tc = np.asarray(tc, float)
    edges = np.array(BANDS[1:-1])
    k = np.searchsorted(edges, tc, side='left' if right else 'right')
    return np.array(BLAB, dtype=object)[k]


def _cell(d, far, cl, nb, seed):
    """1 層: 全分子・遠い帯・近い帯の点と bootstrap の B 本 (同じ塊の添字)"""
    bt = BootV114(cl, nb, seed)
    idx = bt.idx
    out, reps = {}, {}
    for nm, m in (('all', np.ones(len(d), bool)), ('far', far), ('near', ~far)):
        f = m.astype(float)
        S = np.bincount(bt.inv, weights=d * f, minlength=len(bt.u))
        C = np.bincount(bt.inv, weights=f, minlength=len(bt.u))
        n = int(m.sum())
        if n == 0:
            out[nm] = dict(n=0); reps[nm] = None
            continue
        cs = C[idx].sum(-1); ss = S[idx].sum(-1)
        pt = float(d[m].mean())
        b = np.where(cs > 0, ss / np.maximum(cs, 1e-300), pt)
        out[nm] = dict(n=n, n_cl=int(len(set(np.asarray(cl)[m]))), pt=pt, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                       se=float(np.std(b)), n_boot_empty=int((cs == 0).sum()))
        reps[nm] = b
    return out, reps


def _summ(pt, b, tau):
    o = summ_v117(pt, b, tau=tau)
    if tau is None:
        o.update(lo_s=o['lo'], hi_s=o['hi'], s=o['se'])
    return o


def _seed_tau(PA, PB, lay, far, wts):
    """seed ごとの量 (wts の層の遠い帯 / 全分子の平均の重み和) の SD / √k を両腕で二乗和"""
    def q(P):
        return np.array([sum(w * P[k][(lay == c) & far].mean() for c, w in wts.items()) for k in range(len(P))])
    ta = float(q(PA).std(ddof=1) / np.sqrt(len(PA))); tb = float(q(PB).std(ddof=1) / np.sqrt(len(PB)))
    return float(np.hypot(ta, tb))


def band_contrast(X: pd.DataFrame, a: str, b: str, cut: float = CUT, tc=None, nb: int = NB, seed: int = BSEED,
                  line: float = LINE_FAR, d_ev1_verdict: str | None = None, seeds: tuple | None = None, bands_right: bool = False,
                  tau_default: bool = True) -> dict:
    """腕 a − 腕 b の遠い帯の併記。

    X: 分子ごとの表 (molecule_id・layer・cl・腕 a・腕 b の列、各腕は seed 平均の RR)。cl が無ければ近さの表の cl
    tc: 近さ (X と同じ順の配列)。None なら load_tc(X.molecule_id).tc_up
    seeds: (PA, PB) = 腕ごとの seed × 分子の RR (X と同じ列の順)。あれば τ を seed から、無ければ tau_default で
           D_EV1 は §4.0 の既定 τ 0.0011、D_far は FLOOR_FAR を τ に置く
    d_ev1_verdict: 主の量の verdict (judge の verdict_of)。None なら D_EV1 を tie の線 0.0022 でここで読む
    """
    X = X.reset_index(drop=True)
    for c in ('molecule_id', 'layer', a, b):
        assert c in X.columns, f'列 {c} が無い'
    if tc is None or 'cl' not in X.columns:
        T = load_tc(X.molecule_id)
        if tc is None:
            tc = T.tc_up.values
        if 'cl' not in X.columns:
            X = X.assign(cl=T.cl.values)
    tc = np.asarray(tc, float)
    assert len(tc) == len(X) and not np.isnan(tc).any()
    lay = X.layer.values
    d = (X[a] - X[b]).values.astype(float)
    assert np.isfinite(d).all(), '差に NaN'
    far = tc < cut
    cells, reps = {}, {}
    for c in ('C1', 'C2a', 'C2b'):
        mk = lay == c
        if not mk.any():
            continue
        cells[c], reps[c] = _cell(d[mk], far[mk], X.cl.values[mk].astype(str), nb, seed)
    assert all(c in cells for c in W_FAR), 'C2a・C2b の分子が無い'
    for c in W_FAR:
        assert cells[c]['far']['n'] >= 10, f'{c} の遠い帯が {cells[c]["far"]["n"]} 分子 (10 未満は読まない)'
    tau_far = tau_A = tau_ev1 = None
    if seeds is not None:
        PA, PB = (np.asarray(p, float) for p in seeds)
        assert PA.shape[1] == len(X) and PB.shape[1] == len(X)
        tau_far = _seed_tau(PA, PB, lay, far, W_FAR)
        tau_A = _seed_tau(PA, PB, lay, np.ones(len(X), bool), W_FAR)
        if 'C1' in cells:
            tau_ev1 = _seed_tau(PA, PB, lay, np.ones(len(X), bool), W)
    elif tau_default:
        tau_far, tau_A, tau_ev1 = FLOOR_FAR, TAU_D_EV1, TAU_D_EV1
    pt_far = sum(w * cells[c]['far']['pt'] for c, w in W_FAR.items())
    b_far = sum(w * reps[c]['far'] for c, w in W_FAR.items())
    pt_A = sum(w * cells[c]['all']['pt'] for c, w in W_FAR.items())
    b_A = sum(w * reps[c]['all'] for c, w in W_FAR.items())
    R = dict(pair=f'{a} − {b}', cut=cut, ref='roles_v2 upstream (同じ key14 を除く)', line_far=line, floor_far=FLOOR_FAR,
             n={c: dict(all=cells[c]['all']['n'], far=cells[c]['far']['n']) for c in cells},
             D_far=_summ(pt_far, b_far, tau_far), A=_summ(pt_A, b_A, tau_A),
             F_minus_A=dict(pt=float(pt_far - pt_A), lo=float(np.percentile(b_far - b_A, 2.5)), hi=float(np.percentile(b_far - b_A, 97.5))),
             cells={c: {k: v for k, v in cells[c].items()} for c in cells},
             tau=dict(D_far=tau_far, A=tau_A, D_EV1=tau_ev1, src='seed' if seeds is not None else ('既定' if tau_default else 'なし')))
    if 'C1' in cells:
        pt_ev1 = pt_A + W['C1'] * cells['C1']['all']['pt']
        R['D_EV1'] = _summ(pt_ev1, b_A + W['C1'] * reps['C1']['all'], tau_ev1)
        R['cells']['C1']['note'] = 'C1 の帯は記述 (構造は upstream に居ないが同じ構造の別のスペクトルを前段が学んでいる)'
    v = d_ev1_verdict
    if v is None and 'D_EV1' in R:
        e = R['D_EV1']
        v = 'positive' if (e['lo_s'] > 0 and e['pt'] >= 0.0022) else ('rejected' if e['hi_s'] < 0 else 'tie')
    f = R['D_far']
    if v == 'tie' and f['lo_s'] > 0 and f['pt'] >= line:
        rd = '遠い帯で得'
    elif v == 'positive' and f['hi_s'] < 0:
        rd = '遠い帯で損'
    else:
        rd = '—'
    R['reading'] = dict(d_ev1_verdict=v, far=rd, rule='得 = D_EV1 tie ∧ D_far の lo_s > 0 ∧ 点 ≥ line_far / 損 = D_EV1 positive ∧ D_far の hi_s < 0。主の量・tie の線・LB へ進める門は替えない',
                        specific=specificity(rd, R['F_minus_A'], R['A']))
    # 5 帯 (記述、CLI の詳細)
    bnd = band_of(tc, right=bands_right)
    t5 = {}
    for c in cells:
        mk = lay == c
        for bl in BLAB:
            m = mk & (bnd == bl)
            if m.any():
                t5[f'{c}|{bl}'] = dict(n=int(m.sum()), lvl_a=float(X[a].values[m].mean()), lvl_b=float(X[b].values[m].mean()),
                                       zero_a=float((X[a].values[m] < 1e-9).mean()), diff=float(d[m].mean()))
    R['bands5'] = dict(right_closed=bands_right, table=t5)
    return R


def specificity(rd: str, fa: dict, A: dict) -> str | None:
    """「遠い帯で得 / 損」が遠い帯に特有かの添え書き (考察レビュー B1、読みの規則は替えない)。
    ラベルは C2 全体の得・損 (C1 との交換で D_EV1 が tie / positive になった型) でも出るので、同じ添字の F − A の CI で確かめる"""
    if rd == '—':
        return None
    up = rd == '遠い帯で得'
    if (fa['lo'] > 0) if up else (fa['hi'] < 0):
        return '遠い帯に偏る (遠い帯 − C2 全体の CI が 0 を除く)'
    if (A['lo_s'] > 0) if up else (A['hi_s'] < 0):
        return 'C2 全体でも同じ向き、遠い帯に偏らない'
    return '遠い帯 − C2 全体の差は 0 と区別できない'


def summary_line(R: dict) -> str:
    f, A = R['D_far'], R['A']
    s = (f"遠い帯 (近さ < {R['cut']:.2f}、C2a {R['n']['C2a']['far']}/{R['n']['C2a']['all']}・C2b {R['n']['C2b']['far']}/{R['n']['C2b']['all']}): "
         f"D_far {f['pt']:+.4f} [{f['lo_s']:+.4f}, {f['hi_s']:+.4f}] / C2 の全体 A {A['pt']:+.4f} [{A['lo_s']:+.4f}, {A['hi_s']:+.4f}]")
    if 'D_EV1' in R:
        e = R['D_EV1']; s += f" / D_EV1 {e['pt']:+.4f} [{e['lo_s']:+.4f}, {e['hi_s']:+.4f}] ({R['reading']['d_ev1_verdict']})"
    fa = R['F_minus_A']
    s += f" / F − A {fa['pt']:+.4f} [{fa['lo']:+.4f}, {fa['hi']:+.4f}]"
    sp = R['reading'].get('specific')
    return s + f" → {R['reading']['far']}" + (f" ({sp})" if sp else '')
