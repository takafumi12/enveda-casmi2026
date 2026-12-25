"""PROP-133 改訂 9 (外部レビュー 11-08 の ④・③・⑥): 値の前の [計] の数え。
(1) 論点 9 の「土台を替える」規則 3 案 (現行 = 層の上端 < 0 だけ / 推奨 = + 層の点 > −ε_k、ε_k = 0.0022 / w_k / ε_k = 0) の、
    真の効き目ごとの土台を替える確率 (層ごとに独立の正規、SE = 層の 1 分子の差の SD / √塊の数 × 倍率 f、roles_alloc の SD と同じ)
(2) 補助の指標 = EV1.C1 の np-examples 241 構造の対の SE の見込み (同じ SD / √np-examples の塊の数)
(3) K7 の門の数 m と各 KS の線 (2 標本 KS の臨界値、α_gate) で、差の無いときに誤って外す確率 (独立の上限 1 − (1 − α)^m) と線の大きさ
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p133/n_rule_power.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

OUT = 'experiments/evidence/p133-g8'
SD = dict(C1=0.208, C2a=0.128, C2b=0.087)  # scripts/p134/roles_alloc.py と同じ (p130-s1 の上側の 1 分子の差の SD)
WT = dict(C1=0.2, C2a=0.3, C2b=0.3)
L = ('C1', 'C2a', 'C2b')
TIE = 0.0022


def ncl():
    d = pd.read_parquet('data/processed/splits/roles_v1/structs.parquet', columns=['role', 'layer0', 'source', 'cluster'])
    dv = d[d.role == 'dev']
    assert len(dv) == 1571, len(dv)
    o = {}
    for lay in L:
        x = dv[dv.layer0 == lay]
        assert len(x) > 0, lay
        o[lay] = dict(n_mol=int(len(x)), n_cl=int(x.cluster.nunique()))
    x = dv[dv.source == 'np_examples']
    o['np_examples'] = dict(n_mol=int(len(x)), n_cl=int(x.cluster.nunique()))
    x = dv[dv.source == 'dev_np_c1']
    o['dev_np_c1'] = dict(n_mol=int(len(x)), n_cl=int(x.cluster.nunique()))
    return o


def rule_power(se, n_sim=200_000, seed=0):
    eps = {k: TIE / WT[k] for k in L}
    scen = {
        'center': dict(C1=0.001, C2a=0.005, C2b=0.004),
        'true0': dict(C1=0.0, C2a=0.0, C2b=0.0),
        'true_m0.005_even': {k: -0.005 / 0.8 for k in L},
        'true_p0.010_even': {k: 0.010 / 0.8 for k in L},
        'C1_m0.020_C2_p0.005': dict(C1=-0.020, C2a=0.005, C2b=0.005),
        'C1_m0.011_rest0': dict(C1=-0.011, C2a=0.0, C2b=0.0),
        'C2b_m0.010_C1C2a_p0.005': dict(C1=0.005, C2a=0.005, C2b=-0.010),
        'C2a_p0.010_rest0': dict(C1=0.0, C2a=0.010, C2b=0.0),
    }
    rng = np.random.default_rng(seed)
    z = {k: rng.standard_normal(n_sim) for k in L}
    out = {}
    for name, mu in scen.items():
        dh = {k: mu[k] + se[k] * z[k] for k in L}
        D = sum(WT[k] * dh[k] for k in L)
        no_up_lt0 = np.logical_and.reduce([dh[k] + 1.96 * se[k] >= 0 for k in L])
        r0 = (D > 0) & no_up_lt0
        r1 = r0 & np.logical_and.reduce([dh[k] > -eps[k] for k in L])
        r2 = r0 & np.logical_and.reduce([dh[k] >= 0 for k in L])
        out[name] = dict(mu=mu, D_true=round(sum(WT[k] * mu[k] for k in L), 5),
                         current=round(float(r0.mean()), 3), eps_tie=round(float(r1.mean()), 3),
                         eps0=round(float(r2.mean()), 3))
    return dict(eps={k: round(v, 4) for k, v in eps.items()}, se={k: round(v, 5) for k, v in se.items()}, scen=out)


def ks_crit(alpha, n1, n2):
    c = np.sqrt(-0.5 * np.log(alpha / 2))
    return float(c * np.sqrt((n1 + n2) / (n1 * n2)))


def main():
    os.makedirs(OUT, exist_ok=True)
    nc = ncl()
    se0 = {k: SD[k] / np.sqrt(nc[k]['n_cl']) for k in L}
    se_D = float(np.sqrt(sum((WT[k] * se0[k]) ** 2 for k in L)))
    res = dict(n_cl=nc, se_layer_base={k: round(v, 5) for k, v in se0.items()}, se_D_base=round(se_D, 5))
    # s 0.0030 / 0.0040 に合わせて層の SE を同じ倍率で上げる (正典 §4.0 の見込み 0.00283 → 腕の s の幅)
    res['rule9'] = {}
    for s_target in (0.0030, 0.0040):
        f = s_target / se_D
        res['rule9'][f's{s_target}'] = rule_power({k: se0[k] * f for k in L})
    # 補助の指標: np-examples 241 の C1 の対の SE (C1 の SD を当てる [推])
    se_np = SD['C1'] / np.sqrt(nc['np_examples']['n_cl'])
    res['aux_np241'] = dict(se_base=round(float(se_np), 4), se_s0040=round(float(se_np * 0.0040 / se_D), 4),
                            detectable_2p8=round(float(2.8 * se_np), 3), detectable_2p8_s0040=round(float(2.8 * se_np * 0.0040 / se_D), 3))
    # K7: 門の数 m・各門の α で、差の無いとき誤って外す確率 (独立の上限) と KS の線 (n_pr, n_ref)
    k7 = {}
    for m in (1, 2, 3, 5):
        for a in (0.01, 0.025, 0.05):
            k7[f'm{m}_a{a}'] = round(1 - (1 - a) ** m, 4)
    lines = {}
    for n1 in (300, 500, 1000):
        for n2 in (900, 1200):
            lines[f'npr{n1}_nref{n2}'] = {f'a{a}': round(ks_crit(a, n1, n2), 4) for a in (0.01, 0.025, 0.05)}
    res['k7'] = dict(false_exclusion_independent_upper=k7, ks_line=lines,
                     note='差の無いとき (pool から外す C2b の正解と H の器の C2b の正解が同じ分布) に、m 個の門のどれかが線を超える確率。指標の相関があれば小さい。方向の条件 (E180 から遠い側だけ発火) を掛けるとおよそ半分')
    with open(f'{OUT}/rule_power.json', 'w') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
