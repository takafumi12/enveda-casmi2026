"""PROP-111 段 0: 線の骨組み p111-rule を A を見る前に固定する (R9) + ユーザーの条件 (§5): S1b・S4 は CI の上端で読み、
仮定した真の効き目 (+0.01/+0.02/+0.03) ごとの「誤って止まる確率」を既存の揺れ (p110-e1 の分子ごとの差の SD) だけで計算する。
A の δ′ の値は読まない (p110 の P・δ・repro の分子ごとの表だけを使う)。
誤って止まる確率 (片側 95% の CI の上端 < 線 で止める、正規近似): P = Φ((線 − μ_B)/SE − 1.96)、μ_B = φ·d (φ = B の OOF が
全 B で学んだ得をどれだけ写すか: 4/5 の行で学ぶ・入れ子で w=0 を選ぶ fold の薄まり)、SE = SD/√n·√deff。SD が小さいほど (μ_B < 線のとき) 確率は上がる
→ SD の格子の最小で線を決める。1 割を超える線は緩める (§5)。
出力: experiments/evidence/p111-rule/rule.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p111_rule.py
"""
import json, os
from math import erf, sqrt

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/p111-rule')


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def p_stop(line, mu, se):
    return Phi((line - mu) / se - 1.96)


def main():
    e = pd.read_parquet(os.path.join(MAIN, 'processed/p110/e1_per_molecule.parquet'))
    A = e[e.panel == 'mm2a']
    src = {}
    for a, b in (('P', 'delta'), ('P', 'repro'), ('repro', 'delta')):
        d = (A[f'rr60_{b}'] - A[f'rr60_{a}']).values
        src[f'{b}_minus_{a}'] = dict(mean=round(float(d.mean()), 4), sd=round(float(d.std(ddof=1)), 4), moved=round(float((np.abs(d) > 1e-12).mean()), 3))
    # 塊の設計効果: p110-e1 の ci_cluster と ci_mol の幅の比 (A 全体 δ − P)
    deff = ((-0.0669 + 0.0919) / (-0.0669 + 0.0918)) ** 2
    # SD の格子: p110 の 2 つ (エンジン・行の大きな差) と、それより小さい変化 (ranker の行だけの変化は動く分子が少ない) を下に
    sds = [0.05, 0.10, 0.15, src['delta_minus_P']['sd'], src['repro_minus_P']['sd']]
    nB, nC = 1180, 3469     # B の draw 0 の分子数 / 今の行の c2・c3 の group の塊 (query) の数
    ds, phis = (0.01, 0.02, 0.03), (1.0, 0.8, 0.6)
    tab = dict(S1b={}, S4_B={}, S4_G={}, S4_B_orig={})
    for sd in sds:
        seB = sd / sqrt(nB) * sqrt(deff); seC = sd / sqrt(nC)
        for d in ds:
            for phi in phis:
                k = f'sd{sd}_d{d}_phi{phi}'
                muB = phi * d
                tab['S4_B_orig'][k] = round(p_stop(0.010, muB, seB), 4)
                tab['S4_B'][k] = round(p_stop(0.005, muB, seB), 4)
                seG = sqrt((0.2 * seB) ** 2 + (0.8 * seC) ** 2)
                tab['S4_G'][k] = round(p_stop(0.0, 0.2 * muB, seG), 4)    # 害なし (Δc23 = 0) の効き目 d
            # S1b: U は B の draw 0 で δ′ の ranker の点から計算 (学習なし、φ なし)。U ≥ d を仮定 (§1.2 の「直りうる上限」)。
            # U の項 x ∈ [0,1] の SD は √(U(1−U)) 以下 → 最悪 (最小の SE) を作るため SD の格子のまま使う
            tab['S1b'][f'sd{sd}_d{d}'] = round(p_stop(0.010, d, sd / sqrt(nB) * sqrt(deff)), 4)
    worst = {k: max(v.values()) for k, v in tab.items()}
    worst_d01 = {k: max(x for kk, x in v.items() if '_d0.01' in kk) for k, v in tab.items()}
    rule = dict(
        rule='p111-rule', prop='PROP-111', registered_before_A=True,
        note='A の δ′ の値は未読。段 2 の後に床・L1 の検出力・SE_E の値だけ追記する (R9)',
        stops=dict(
            S1='段 1: A 全体の δ′ − P の e1 (RR@60) の点推定 > −0.02 かつ CHNO の点推定 > −0.03 → 止める (対象なし)。点推定のまま (ユーザーの条件の対象外)',
            S2='段 1: δ′ の cov60 < 0.9 か e1 が空の分子 > 0 → 配線を調べる (止める)',
            S3='段 2d: identity (a) が全分子で一致しない → 段 3 に進まない',
            S1b='段 2: U = mean over B の draw 0 [(1 − RR60_δ′) × 1(窓の fz の 1 位の候補の metric key = 正解)]、塊単位 bootstrap 10,000 の 95% CI の上端 < +0.010 → 止める (c1028-I へ)',
            S4='段 3: 入れ子の ΔB_nest の 95% CI の上端 < +0.005 → 止める、または G_nest = 0.2·ΔB_nest + 0.8·Δc23_nest の 95% CI の上端 < 0 → 止める (A は封印のまま)。'
               'ΔB は B の draw 0 の塊単位、Δc23 は今の行の query 単位の bootstrap'),
        S4_line_change='ΔB の線を +0.010 → +0.005 に緩めた: CI の上端で +0.010 のままだと、真の A の効き目 +0.01・B の OOF への写り φ 0.8 で SD 0.05〜0.10 のとき誤って止まる確率が 10〜25% (下の表 S4_B_orig)',
        main=dict(
            L1='A 全体の Δe1 (新 − δ′、RR@60) ≥ max(+0.010, 2 × 床) かつ塊単位 paired 95% CI の下端 > 0',
            L2='CHNO の Δe1 ≥ 0 かつ tims300 の Δe1 ≥ 0 (点推定)',
            L3='害の層 (MB32・E180 400・rest1172・jnp_c1 の提出版) の post で「触った分子 ≥ 10 かつ paired 95% CI の上端 < 0」が無い、かつ rest1172 の Δpost ≥ −0.005',
            L4='E = 0.10·Δ_c1 (段 4\' の A の実測 Δpost) + 0.515·Δ_MB32 + 0.385·Δ_rest1172 > −SE_E (SE_E は段 2e の後に登録)'),
        reading={'S1・S1b・S4 で止まる': 'closed-at-gate', 'L1〜L4 全部': 'adopted', 'L3 か L4 で落ちる': 'rejected',
                 'L3・L4 を満たし L1 か L2 で落ちる': 'tie', 'L1・L2 で落ちて段 4\' を回さず L4 が決まらない': 'tie (L3 だけ記述)'},
        select=dict(G='G = 0.2·ΔB + 0.8·Δc23 (対 w=0・c1 を外さない)、f1 = 0.2 固定', grid='w ∈ {0, 0.15, 0.3, 0.6} × k ∈ {1, 2} × 今の c1 を外す {no, yes} (w=0 は 1 つ、計 13〜14)',
                    tie='G の差 < 0.001 は w の小さい側 → k=1 → c1 を外さない側', nest='外 5 fold ごとに内 4 fold で選び外で読む', ood='B は draw 0 だけで読む'),
        misstop=dict(method='P(誤って止まる) = Φ((線 − φ·d)/SE − 1.96)、SE = SD/√n·√deff、正規近似', n_B=nB, n_c23_query=nC, deff=round(deff, 4),
                     sd_grid=sds, sd_sources=src, phi='B の OOF が全 B の得を写す割合 (4/5 の行・入れ子の薄まり) 1.0/0.8/0.6 [仮]',
                     assumption_S1b='U ≥ 真の効き目 d (§1.2: 得は FP の 1 位が正解の分子から来る)。得が FP の 1 位でない分子から来るなら U は上限でない (要確認、段 2 で U と B の OOF の得の分子の重なりを記述)',
                     assumption_S4_G='害なし (Δc23 = 0) の効き目 d で計算。真の害があって G < 0 なら止まるのは設計どおり',
                     table=tab, worst_over_grid=worst, worst_at_d001=worst_d01,
                     pass_le_10pct={k: v <= 0.10 for k, v in worst_d01.items() if k != 'S4_B_orig'}),
    )
    os.makedirs(EV, exist_ok=True)
    json.dump(rule, open(os.path.join(EV, 'rule.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(sd_sources=src, worst_at_d001=worst_d01, worst=worst), ensure_ascii=False))
    for k in ('S4_B_orig', 'S4_B'):
        print(k, {kk: v for kk, v in tab[k].items() if '_d0.01' in kk})


if __name__ == '__main__':
    main()
