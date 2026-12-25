"""最終選定の方針 (docs/design/final-selection-policy.md) の定数の根拠計算。

LB を新たに見ずに、既に ledger にある攻め系統の単一部品の自前 LB Δ と固定の仮定だけから
縮みの係数 c・選択の罰 P・部品ごとの private 期待 Δ を出す。乱数は seed 固定。
実行: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/final_selection_calc.py [--n-pub 124 --n-priv 276]
既定は 2026-10-16 承認時の n_pub 400 (再現用)。2026-10-28 に public LB = test の 31% ≈ 124 分子と分かったので、
今の値は --n-pub 124 --n-priv 276 で出す (docs/analysis/lb-n124-reread.md)。
"""
import argparse
from math import erf, sqrt

import numpy as np

rng = np.random.default_rng(0)

# 固定の定数 (policy §3、2026-10-16 固定)
C = 0.5          # 縮みの係数
RHO = 0.5        # 同じつまみの候補どうしの public 誤差の相関
_ap = argparse.ArgumentParser()
_ap.add_argument("--n-pub", type=int, default=400, help="public の分子数 (承認時 400、2026-10-28 確認 124)")
_ap.add_argument("--n-priv", type=int, nargs="*", default=None, help="P(private<0) の n_priv (既定 400 100)")
_args = _ap.parse_args()
N_PUB = _args.n_pub      # public の分子数 (承認時は PROP-045 の 400)
N_PRIV = _args.n_priv or [400, 100]
SE_E = {"小": 0.05 / sqrt(N_PUB), "大": 0.10 / sqrt(N_PUB)}  # σ_e = σ_d/√n_pub (承認時 0.0025 / 0.005)
SIGMA_D = {"小": 0.05, "大": 0.10}  # 分子ごとの差の SD の区分
SR = 0.001 / sqrt(6)  # 3 桁に丸めた 2 つの LB の差の丸め誤差の SD


def emax(k: int) -> float:
    """k 個の独立な標準正規の最大の期待値 (モンテカルロ)。"""
    if k == 1:
        return 0.0
    return float(np.mean(np.max(rng.standard_normal((400_000, k)), axis=1)))


def phi(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def penalty(cls: str, k_eff: int) -> float:
    return SIGMA_D[cls] / sqrt(N_PUB) * sqrt(1 - RHO) * EMAX[k_eff]


EMAX = {k: emax(k) for k in range(1, 9)}
print(f"n_pub {N_PUB} / n_priv {N_PRIV} / σ_e 小 {SE_E['小']:.4f} 大 {SE_E['大']:.4f}")
print("E[max_k]:", {k: round(v, 3) for k, v in EMAX.items()})

# 参照集合: 攻め系統で LB に出した単一部品の自前 LB Δ (ledger の submission-*-lb)
small = {"033 p4": 0.007, "042": 0.005, "059": 0.002, "060": 0.0, "062": 0.0, "068": 0.002,
         "049 攻め": -0.003, "053 攻め": -0.005,
         # 2026-10-17 追加 (司令判断、同じ定義に当てはまる): 067 不採用・070・071 採用 (submission-p0{67,70,71}-lb)
         "067": -0.017, "070": 0.004, "071": 0.005,
         # 2026-10-18 追加 (司令判断): 074 不採用 (submission-p074-lb、区分 大)
         "074": -0.001}
all_ = dict(small, **{"029": 0.0185, "032 a1": -0.0005, "032 b1": -0.018, "032 b2": -0.017})
for name, cls in ((f"同系統 {len(small)}", small), (f"全 {len(all_)}", all_)):
    v = np.array(list(cls.values()))
    sd = v.std(ddof=1)
    print(f"{name}: n {len(v)} 平均 {v.mean():+.4f} SD {sd:.4f}")
    for se in sorted({0.002, 0.0025, 0.003, 0.0035, 0.005, round(SE_E["小"], 4), round(SE_E["大"], 4)}):
        tau2 = max(sd**2 - se**2 - SR**2, 0.0)
        c = tau2 / (tau2 + se**2 + SR**2)
        print(f"  sigma_e {se:.4f}: tau {sqrt(tau2):.4f} c {c:.2f}")

v = np.array(list(small.values()))
for se0 in sorted({0.0025, SE_E["小"]}):
    cs = []
    for _ in range(20_000):
        b = rng.choice(v, len(v))
        tau2 = max(b.var(ddof=1) - se0**2 - SR**2, 0.0)
        cs.append(tau2 / (tau2 + se0**2 + SR**2))
    print(f"c の bootstrap (sigma_e {se0:.4f}) p10/p50/p90:", np.round(np.percentile(cs, [10, 50, 90]), 2))
# 区分ごとの σ_e (レビュー R1 の型: 大 = 033 p4・049・053、10-17 に 067、10-18 に 074 を足す。小 0.0025 / 大 0.005)
BIG = {"033 p4", "049 攻め", "053 攻め", "067", "074"}
se_i = np.array([SE_E["大"] if k in BIG else SE_E["小"] for k in small])
tau2 = max(v.var(ddof=1) - float(np.mean(se_i**2)) - SR**2, 0.0)
print("区分ごとの c: 小", round(tau2 / (tau2 + SE_E["小"]**2 + SR**2), 2), "/ 大", round(tau2 / (tau2 + SE_E["大"]**2 + SR**2), 2),
      f"(tau {sqrt(tau2):.4f})")

print("罰 P (k_eff × 区分):")
for k in (1, 2, 3, 4, 6):
    print(f"  k_eff {k}: 小 {penalty('小', k):.4f} / 大 {penalty('大', k):.4f}")


def report(name: str, cls: str, k_eff: int, d_pub: float, p_override: float | None = None) -> None:
    p = penalty(cls, k_eff) if p_override is None else p_override
    d = d_pub - p  # 判定に使う量 (c によらない)
    e = C * d      # 大きさの記録用
    se = SIGMA_D[cls] / sqrt(N_PUB)
    post = C * se**2  # 正規の事前・正規の誤差での事後分散 = c·σ_e²
    pn = [phi(-e / sqrt(post + SIGMA_D[cls] ** 2 / n)) for n in N_PRIV]
    print(f"  {name}: 区分 {cls} k_eff {k_eff} Δpub {d_pub:+.3f} 罰 {p:.4f} D {d:+.4f} E {e:+.5f}"
          " P(private<0) " + " / ".join(f"n_priv{n} {x:.2f}" for n, x in zip(N_PRIV, pn)))


print("採用済みの部品 (r2: 060 は試行数不明で k_eff 2、042 は区分 大):")
for row in (("033 p4", "大", 2, 0.007), ("042", "大", 2, 0.005), ("059", "小", 1, 0.002),
            ("060", "小", 2, 0.0), ("062", "小", 1, 0.0), ("068", "小", 2, 0.002),
            ("071", "小", 1, 0.005), ("071 感度 k_eff 2", "小", 2, 0.005)):
    report(*row)
# 2026-10-28 追加 (lb-n124-reread): §7 の表に無い 10-19 以降の攻めの部品。区分・k_eff は rule 行の selection_risk
# (submission-p084-rule: 大・2 / submission-p097-rule: 小・2)。086 は自前の部品で公開の対なし → k_eff 1 と置く (rule 行なし、要確認)
print("10-19 以降の攻めの部品 (§7 の表の外、rule 行の selection_risk):")
for row in (("084", "大", 2, 0.003), ("086", "小", 1, 0.002), ("097", "小", 2, 0.007)):
    report(*row)
print("不採用 (参照集合の記録): 049 攻め −0.003 / 053 攻め −0.005 は本線に入っていない")

# 070: 土台の 250 自身が掃引の候補 → 式の値 × k/(k−1)。模擬 (sim_b1b2.json) の条件付きの楽観
# (MB116 全体、f 0.52、400/400) と比べて大きい方を罰にする (policy §3.3)
P070_FORMULA = penalty("小", 3) * 3 / 2
# sim_b1b2.json: mb116_f0.52_400/400 の shrink_r150_given_selected。n_pub 124 は lb-n124-reread/sim070_n124.json (124/276)
P070_SIM = {400: 0.0026836700804397434}.get(N_PUB)
if P070_SIM is None:
    import json
    from pathlib import Path
    _sj = Path(__file__).resolve().parents[1] / f"experiments/evidence/lb-n124-reread/sim070_n{N_PUB}.json"
    P070_SIM = json.loads(_sj.read_text())["shrink"][f"mb116_f0.52_{N_PUB}/{400 - N_PUB}"]["shrink_r150_given_selected"]
P070 = max(P070_FORMULA, P070_SIM)
print(f"070 の罰: 式 × k/(k−1) {P070_FORMULA:.4f} / 模擬 f0.52 {P070_SIM:.4f} → {P070:.4f}")
for dp in (0.001, 0.002, 0.003, 0.004, 0.005):
    report("070", "小", 3, dp, P070)

# 照合: 入れ子の閾値の候補どうしの誤差の相関 (p070-gate0 の分子ごとの再生、r250 を基準に)
try:
    import pandas as pd

    pm = pd.read_parquet("experiments/evidence/p070-gate0/per_molecule.parquet")

    def rr(col):
        r = pm[col]
        return np.where((r > 0) & (r <= 25), 1.0 / r.clip(lower=1), 0.0)

    a, b, c3 = rr("rank_r250_post"), rr("rank_r150_post"), rr("rank_r100_post")
    print("照合 ρ (d150 と d100 の相関、触った 515 分子):", round(float(np.corrcoef(b - a, c3 - a)[0, 1]), 2))
    # §9: T4 の代理 (3 点の等重みの平均) が今の 150 の上振れを引き継ぐ割合 β_nc
    d150, d_avg = b - a, ((b - a) + (c3 - a)) / 3
    beta = float(np.cov(d_avg, d150)[0, 1] / d150.var(ddof=1))
    print(f"§9 T4 代理: β_nc {beta:.2f} (相関 {np.corrcoef(d_avg, d150)[0, 1]:.2f})"
          f" → 罰の減り (1−β)·P_070 {(1 - beta) * P070:.4f}")
    # 案 a の D の試算: 公開の掃引で Δ100 = Δ150 − 0.002 (E006+rank2) と置き、3 点の等重みの public Δ = (2x − 0.002)/3
    for x in (0.003, 0.004):
        d_now = x - P070
        d_a = (2 * x - 0.002) / 3 - beta * P070
        print(f"  案 a: Δ1(そのまま) {x:+.3f} → D そのまま {d_now:+.4f} / 案 a {d_a:+.4f}")
except ImportError:
    print("照合 ρ: pandas が無いので省略")
