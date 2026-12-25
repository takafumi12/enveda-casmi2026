"""PROP-133 改訂 10 (設計レビュー 9 巡目 S1・S2・S3・n3): 値の前の [計] の数え (CPU、数秒)。`n_rule_power.py` (p133-g8) の器を使う。

(1) S3・S1: 土台を替える規則 4 案 (ε-none / ε-tie = 0.0022 / w_k / ε-flat = 0.0073 全層 / ε-0) の確率を、C1 の SE を 1 倍・1.5 倍で。
    あわせて verdict が positive になる確率と、positive のうち層の条件で土台を替えない割合 (positive の経路にも層の条件を掛けるとき)
(2) S2: 部品の替えの線 (r3・r4) 2 案 = np-examples 241 の段の差の上端 < 0 (明確な損) / 点 < 0 の外す確率を、段の差の SE 0.006〜0.014 で
(3) n3: 練習問題の C1 の作り方を「構造ごと」に戻す確率 (点 < −2w)、np-examples の側の点 ≥ 0 の例外の有無で
(4) 確認レビュー 10 巡目 S1 (`--r34-split`、ledger p133-g9b): (2) の σ を revert() の模型に合わせて r3・r4 で分ける。
    revert() は EV1.C1 全体 (491) の対の SE を 0.006〜0.010 と置き、各側 (241 / 250) を その √2 倍 = 0.0085〜0.014 とする。
    r3 (enveda-180、C1 ~2,130・C2b ~1,840 を足し D − C より多く動かす見込み) は σ 0.0085〜0.014 (感度 0.019)、
    r4 (③、e1 の 2 列を HOLDX の行だけ書き換え、動く分子が少ない段もありうる) は 0.006〜0.014。σ は未測で置いた推定
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p133/o_rule_power2.py [--r34-split]
"""
import json
import os
import sys

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
from n_rule_power import L, SD, TIE, WT, ncl  # noqa: E402

OUT = 'experiments/evidence/p133-g9'
SCEN = {
    'center': dict(C1=0.001, C2a=0.005, C2b=0.004),
    'true0': dict(C1=0.0, C2a=0.0, C2b=0.0),
    'true_m0.005_even': {k: -0.005 / 0.8 for k in L},
    'true_p0.010_even': {k: 0.010 / 0.8 for k in L},
    'C1_m0.020_C2_p0.005': dict(C1=-0.020, C2a=0.005, C2b=0.005),
    'C1_m0.011_rest0': dict(C1=-0.011, C2a=0.0, C2b=0.0),
    'C1_m0.011_C2_p0.005': dict(C1=-0.011, C2a=0.005, C2b=0.005),
    'C2b_m0.010_C1C2a_p0.005': dict(C1=0.005, C2a=0.005, C2b=-0.010),
    'C2a_p0.010_rest0': dict(C1=0.0, C2a=0.010, C2b=0.0),
}
EPS = {
    'eps_none': None,
    'eps_tie': {k: TIE / WT[k] for k in L},
    'eps_flat': {k: 0.0073 for k in L},
    'eps0': {k: 0.0 for k in L},
}


def rule9(se, n_sim=200_000, seed=0):
    rng = np.random.default_rng(seed)
    z = {k: rng.standard_normal(n_sim) for k in L}
    sD = float(np.sqrt(sum((WT[k] * se[k]) ** 2 for k in L)))
    out = {}
    for name, mu in SCEN.items():
        dh = {k: mu[k] + se[k] * z[k] for k in L}
        D = sum(WT[k] * dh[k] for k in L)
        no_up = np.logical_and.reduce([dh[k] + 1.96 * se[k] >= 0 for k in L])
        pos = (D >= TIE) & (D - 1.96 * sD > 0)
        r = dict(D_true=round(sum(WT[k] * mu[k] for k in L), 5), p_positive=round(float(pos.mean()), 3))
        for en, eps in EPS.items():
            lay = no_up if eps is None else no_up & np.logical_and.reduce([dh[k] > -eps[k] for k in L])
            sw_tie_only = (D > 0) & lay  # 改訂 9 の形 (tie のときの規則。positive も D > 0 なので同じ条件で読む)
            r[en] = round(float(sw_tie_only.mean()), 3)
            # positive の経路: positive でも層の条件を満たさなければ土台を替えない、その割合
            r[f'{en}_pos_blocked'] = round(float((pos & ~lay).mean()), 3)
            # 層の条件を positive に掛けないときの土台を替える確率 (positive は無条件 + tie で規則)
            r[f'{en}_pos_free'] = round(float((pos | ((D > 0) & lay)).mean()), 3)
        out[name] = r
    return dict(se={k: round(v, 5) for k, v in se.items()}, sD=round(sD, 5), scen=out)


def r34(sig_list=(0.006, 0.010, 0.014), mus=(0.005, 0.0, -0.005, -0.010, -0.020, -0.030)):
    o = {}
    for s in sig_list:
        for m in mus:
            o[f's{s}_mu{m}'] = dict(up_lt0=round(float(norm.cdf(-1.96 - m / s)), 3), pt_lt0=round(float(norm.cdf(-m / s)), 3))
    return o


def revert(n_sim=400_000, seed=1):
    """D − C の C1 (EV1.C1 全体) を Δ̂ = (241 Δ̂_np + 250 Δ̂_u) / 491、各側の SE = σ_c √2 (独立)、w = σ_c |z_w| (1 回の実現)。"""
    rng = np.random.default_rng(seed)
    o = {}
    for sc in (0.006, 0.010):
        for mu in (0.010, 0.007, 0.0, -0.010, -0.020):
            znp, zu, zw = (rng.standard_normal(n_sim) for _ in range(3))
            dnp = mu + sc * np.sqrt(2) * znp
            du = mu + sc * np.sqrt(2) * zu
            d = (241 * dnp + 250 * du) / 491
            w = sc * np.abs(zw)
            rv_old = d < -2 * w
            rv_new = rv_old & (dnp < 0)
            o[f'sc{sc}_mu{mu}'] = dict(gt_2w=round(float((d > 2 * w).mean()), 3), revert_no_exception=round(float(rv_old.mean()), 3),
                                      revert_with_np_exception=round(float(rv_new.mean()), 3))
    return o


def r34_split():
    mus = (0.005, 0.0, -0.005, -0.010, -0.015, -0.020, -0.030)
    sig = {'r3_enveda180': (0.0085, 0.010, 0.014, 0.019), 'r4_ppm': (0.006, 0.010, 0.014)}
    o = {}
    for part, sl in sig.items():
        o[part] = dict(sigma=list(sl), cells=r34(sl, mus))
        # 範囲 (主の σ の幅、r3 は 0.019 を感度として別に)
        main_sl = [s for s in sl if s <= 0.014]
        rng = {}
        for m in mus:
            up = [norm.cdf(-1.96 - m / s) for s in main_sl]
            pt = [norm.cdf(-m / s) for s in main_sl]
            rng[f'mu{m}'] = dict(up_lt0=[round(min(up), 3), round(max(up), 3)], pt_lt0=[round(min(pt), 3), round(max(pt), 3)],
                                 up_keep=[round(1 - max(up), 3), round(1 - min(up), 3)])
        o[part]['range_main_sigma'] = rng
    return o


def main_split():
    out = 'experiments/evidence/p133-g9b'
    os.makedirs(out, exist_ok=True)
    res = dict(note='確認レビュー 10 巡目 S1: r3・r4 の段の差 (np-examples 241) の σ を revert() の模型 (各側 = 全体の √2 倍) に合わせて分けた。σ は未測で置いた推定',
               r34_split=r34_split())
    with open(f'{out}/r34_split.json', 'w') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    if '--r34-split' in sys.argv:
        return main_split()
    os.makedirs(OUT, exist_ok=True)
    nc = ncl()
    se0 = {k: SD[k] / np.sqrt(nc[k]['n_cl']) for k in L}
    se_D = float(np.sqrt(sum((WT[k] * se0[k]) ** 2 for k in L)))
    res = dict(n_cl=nc, se_layer_base={k: round(v, 5) for k, v in se0.items()}, eps={k: (None if v is None else {a: round(b, 4) for a, b in v.items()}) for k, v in EPS.items()})
    res['rule9'] = {}
    for s_target in (0.0030, 0.0040):
        f = s_target / se_D
        for c1x in (1.0, 1.5):
            se = {k: se0[k] * f * (c1x if k == 'C1' else 1.0) for k in L}
            res['rule9'][f's{s_target}_c1x{c1x}'] = rule9(se)
    res['r34'] = r34()
    res['revert_c1_method'] = revert()
    with open(f'{OUT}/rule_power2.json', 'w') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
