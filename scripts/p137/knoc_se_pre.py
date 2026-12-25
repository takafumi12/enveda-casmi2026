"""PROP-137 起案の段の数え直し (設計レビュー 3 巡目 S18・M8)。値の前の見込みを置くための計算で、判定には使わない。

(1) K-noc の s の見込み: 保存済みの分子ごとの RR から、別の経路どうしの対の差
    (δ+守り − 頭の順、δ+守り − engine 1 の順) の D_EV1 の SE を塊の bootstrap で出す。
    守りの対 (δ+守り − δ) は正典の実測 0.0032 との照合用。
(2) K-noc の行の確率を s 2 通りで出す (線 +0.020、CI ±1.96 s)。
(3) K-skew の層の対比 (重なる層 − 重ならない層) の確率を仮の SD で出す (3 巡目の形。4 巡目の数えで h1 の層は 0 分子と分かり、読みには使わない)。
(4) 4 巡目 S23: K-noc の s の上限 = 2 つの並びが無相関のときの √(SE_a² + SE_b²) を、水準の SE (同じ塊の bootstrap) から出す。
(5) 4 巡目 M9・S21: K-skew の「版の差」の行の確率 (写しの無い層 833 分子の d_n、仮の SD 2 通り) と、写しの層 347 との対比の SE。

起動: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p137/knoc_se_pre.py [out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

B = Path('/path/to/enveda/data/processed/p134').resolve()
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}  # 評価プロトコル v3 の D_EV1

G = pd.read_parquet(B / 'fit/pred/ev1_guard_per_mol.parquet')
F = pd.read_parquet(B / 'feat/ev1.parquet', columns=['molecule_id', 'key', 'y', 'A_a_rank'])
E = pd.read_parquet(B / 'e1_up1/ev1_w.parquet')
assert len(G) == 1571 and len(E) == len(F) > 0
assert (E.molecule_id.values == F.molecule_id.values).all() and (E.key.values == F.key.values).all()
F['e1_rank'] = E.e1_rank.values


def rr(col):
    """正解の行 (y、表を作った段で casmi.metric の key で付けた印) の順位 → RR@25。集合に居なければ 0。"""
    t = F[F.y].groupby('molecule_id')[col].min()
    r = G.molecule_id.map(t)
    return np.where(r.notna() & (r <= 25), 1 / r.clip(lower=1), 0.0)


G['head'] = rr('A_a_rank')
G['e1'] = rr('e1_rank')
assert G['head'].sum() > 0 and G['e1'].sum() > 0, '正解の行が 1 つも無い'


def d_ev1(df, c):
    m = df.groupby('layer')[c].mean()
    return float(sum(W[k] * m[k] for k in W))


lev = {c: round(d_ev1(G, c), 4) for c in ['d8', 'g8', 'head', 'e1']}
# 照合: 基準 δ@up1 0.471・δ+守り 0.499 (p134-base)、頭の順の C1 0.859
assert abs(lev['d8'] - 0.471) < 0.001 and abs(lev['g8'] - 0.499) < 0.001, lev
assert abs(G[G.layer == 'C1']['head'].mean() - 0.859) < 0.001

rng = np.random.default_rng(137)
cls = G.cl.unique()
idx = {c: np.flatnonzero(G.cl.values == c) for c in cls}
out = dict(level=lev, n_cl=int(len(cls)), pair={})
for a, b in [('g8', 'head'), ('g8', 'e1'), ('g8', 'd8')]:
    G['x'] = G[a] - G[b]
    bs = []
    for _ in range(2000):
        s = np.concatenate([idx[c] for c in rng.choice(cls, len(cls))])
        bs.append(d_ev1(G.iloc[s], 'x'))
    out['pair'][f'{a}-{b}'] = dict(point=round(d_ev1(G, 'x'), 4), se=round(float(np.std(bs)), 4))

# (4) 水準の SE と、無相関のときの対の差の SE の上限
out['level_se'] = {}
for c in ['g8', 'head', 'e1', 'd8']:
    bs = []
    for _ in range(2000):
        s = np.concatenate([idx[k] for k in rng.choice(cls, len(cls))])
        bs.append(d_ev1(G.iloc[s], c))
    out['level_se'][c] = round(float(np.std(bs)), 4)
out['uncorr_upper'] = {f'g8-{c}': round(float(np.hypot(out['level_se']['g8'], out['level_se'][c])), 4) for c in ['head', 'e1']}

LINE = 0.020
out['knoc_prob'] = {}
for s in (0.010, 0.015):
    for t in (-0.020, 0.0, 0.010, 0.020, 0.030, 0.050):
        rep = norm.cdf((-1.96 * s - t) / s)
        gain = 1 - norm.cdf((1.96 * s - t) / s)
        sw = norm.cdf((LINE - 1.96 * s - t) / s)
        out['knoc_prob'][f's={s} true={t:+.3f}'] = dict(再現=round(rep, 2), 得のまま=round(gain, 2),
                                                    区別できない=round(1 - rep - gain, 2), 起点を替える=round(sw, 2))

# K-skew の層の対比 d_c − d_n の上端 < 0 の確率 (仮: 重なる層の分子ごとの SD 0.3・重ならない層 0.15)
out['kskew_contrast'] = {}
for n_c in (118, 236, 354):
    se = float(np.hypot(0.3 / np.sqrt(n_c), 0.15 / np.sqrt(1180 - n_c)))
    for d in (-0.010, -0.020):
        true = d * 1180 / n_c  # d が重なる層だけで出るときの層の対比
        out['kskew_contrast'][f'n_c={n_c} d={d:+.3f}'] = dict(se=round(se, 4), true=round(true, 3),
                                                             p=round(float(norm.cdf((-1.96 * se - true) / se)), 2))
    out['kskew_contrast'][f'n_c={n_c} 同じ大きさ'] = dict(se=round(se, 4), true=0.0, p=0.02)

# (5) K-skew の「版の差」: 写しの無い層 (n = 833、gate0_overlap_pre.py) の d_n。上から 食う (上端 < 0) → 小さい (下端 > −0.010) → 区別できない
out['kskew_version'] = {}
N_N, N_W, SMALL = 833, 347, -0.010
for sd in (0.17, 0.27):
    se = sd / np.sqrt(N_N)
    for t in (0.0, -0.010, -0.020, -0.030):
        eat = norm.cdf((-1.96 * se - t) / se)
        small = 1 - norm.cdf((SMALL + 1.96 * se - t) / se)
        both = max(0.0, norm.cdf((-1.96 * se - t) / se) - norm.cdf((SMALL + 1.96 * se - t) / se))  # 食う かつ 線の内
        out['kskew_version'][f'sd={sd} true={t:+.3f}'] = dict(se=round(float(se), 4), 食う=round(float(eat), 2),
                                                             小さい=round(float(small - both), 2),
                                                             区別できない=round(float(1 - eat - (small - both)), 2))
    out['kskew_version'][f'sd={sd} 写しの層との対比の SE'] = round(float(np.hypot(sd / np.sqrt(N_W), sd / np.sqrt(N_N))), 4)
# 3 巡目の gate 0 の線 118 分子の由来 (S21): 対比の SE × 2.8 = 上端 < 0 に 0.8 で入る大きさ
out['contrast_power_118'] = round(2.8 * float(np.hypot(0.3 / np.sqrt(118), 0.15 / np.sqrt(1180 - 118))), 3)
print(json.dumps(out, indent=1, ensure_ascii=False))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
