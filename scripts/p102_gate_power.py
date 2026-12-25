"""PROP-102 §0・§3 の数字を計算する [計 + 仮定] (設計レビュー 1 巡目 B2・B3・B4・B6・R10 の反映後)。

予報 Pc = f1·Δ_c1 + (1 − f1 − f_out)·Δ_MB + f_out·Δ_E180 (test の class 1 / 2 / 3 の割合で 3 panel を混ぜる)。
  主: f1 = 0.10 (eval-protocol §6・PROP-014 の LB probe)、f_out = 0.385 (PROP-096 §1.3 の帯の中点)、
      Δ_MB = MB116 非ペプチド 32 分子 (test のペプチド率で重み直すと実質これ、B3)。
  感度: f1 ∈ {0.10, 0.30} × MB の構成 {非ペプチド, 全体}。
  SE (PROP-100 の観測 p100-g0 の CI 幅から): Δ_c1 0.0128・Δ_MB 非ペプチド 0.031 / 全体 0.019・Δ_E180 0.0015。panel は独立。
線は点推定で読む (B6): 止める = Pc < −0.050 (2 巡目 B7 で模型から導出、旧 −0.040)、P_keep = 0.5 の点 = Pc ≥ −0.023 (記述)。
  1 回の見での発火率と、4 回 (段 0・1・2・3) の累積 (同じ panel を見るので相関が高い: 相関 1 = 1 回と同じ、独立 = 上限) (R10)。
保険の価値 (B4、メダル優先の 1 つの場面): host が engine 1 系の重みを除外したとき (確率 p)、δ がメダル圏に残る確率
  P_keep(g) = Φ((g* − g)/σ)、g* = 本線 0.463 − メダル圏 ~0.440 = 0.023 [daily 10-23]、σ = 予報 + LB の揺れ 0.020 [仮]。
  除外されないときの 2 本目の枠の費用は final-selection §4 の (a) の R の効き (1 分子前後) で小さく、ここでは 0 と置く。
設計レビュー 2 巡目の反映 (B7 (A)・B4・R13・R16・R17、B8 の切り分けを見る前に固定):
  止める線を機会費用の模型から導く。続ける価値 = p_max · P_keep(g) (除外の世界でメダル圏に残る確率の増分)、
  続ける費用 = 残りのエージェント日数 D_rem × r、r = 他の候補の 1 日あたりの期待の LB の得 e_day × dP/dLB × (1 − p_max)。
  dP/dLB = φ(g_main/σ)/σ (除外しない世界で本線 0.463 がメダル圏 ~0.440 の上 g_main 0.023 にいるときの、LB 1 あたりのメダルの確率)。
  e_day = +0.0003/日 [仮: candidates.yaml の stock の上位 (c1023-D +0.001 で 4〜6 日、c1021-B・N・O +0.0005 で 1〜3 日、
  c1023-E・F +0.001〜0.0015 は c1023-B の後でしか始まらない) の中心 +0.001 / 3 日]、感度 0.00015・0.0007。
  止める ⇔ p_max · P_keep(−(Pc + adj)) < D_rem · r。段 0: D_rem 6 日 (段 1-4)、adj = 段 0 → 段 3 の D・表の −0.002 [仮]。
  段 3: D_rem 2.5 日 (段 4)、adj 0。g* (除外の世界のメダル圏との差) は 0.023 に固定 (R13、感度 0.013・0.040 は記述)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_gate_power.py
"""
import json
import math

import numpy as np

F_OUT = 0.385
SE = dict(c1=0.0128, mb_np=0.031, mb_all=0.019, e=0.0015)
STOP, VALUE, N = -0.050, -0.023, 400000  # 2 巡目: STOP は下の b7_derive の段 0 の主の線、VALUE は P_keep = 0.5 の点 (記述)
P100 = {  # p100-g0 の最終の paired 差 (jnp_c1・MB116 非ペプチド・MB116 全体・E180 400)
    "own-D": dict(c1=-0.0798, mb_np=-0.054, mb_all=-0.0124, e=0.0003),
    "own-noD": dict(c1=-0.0938, mb_np=-0.083, mb_all=0.0013, e=0.0012),
}


def pc(d: dict, f1: float, mb: str) -> float:
    return f1 * d["c1"] + (1 - f1 - F_OUT) * d[mb] + F_OUT * d["e"]


def pc_se(f1: float = 0.10, mb: str = "mb_np") -> float:
    return math.sqrt((f1 * SE["c1"]) ** 2 + ((1 - f1 - F_OUT) * SE[mb]) ** 2 + (F_OUT * SE["e"]) ** 2)


def Phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


rng = np.random.default_rng(102)
se = pc_se()
out = dict(pc_se_main=round(se, 4), pc_se_mball=round(pc_se(mb="mb_all"), 4))
out["p100_pc"] = {a: {f"f1={f1}_{mb}": round(pc(d, f1, mb), 4) for f1 in (0.10, 0.30) for mb in ("mb_np", "mb_all")}
                  for a, d in P100.items()}
out["p100_pc_no_c1"] = {a: round((1 - 0.10 - F_OUT) * d["mb_np"] + F_OUT * d["e"], 4) for a, d in P100.items()}
stop = {}
for t in (0.0, -0.010, -0.020, -0.030, -0.040, -0.050):
    one = float((t + se * rng.standard_normal(N) < STOP).mean())
    val = float((t + se * rng.standard_normal(N) >= VALUE).mean())
    stop[str(t)] = dict(stop_1look=round(one, 3), stop_4look_indep=round(1 - (1 - one) ** 4, 3), value_pass=round(val, 3))
out["lines"] = stop
out["p_keep_medal"] = {f"g{g}": round(Phi((0.023 - g) / 0.020), 3) for g in (0.0, 0.01, 0.02, 0.025, 0.03, 0.04, 0.05)}
out["ev_medal"] = {f"p{p}": {f"g{g}": round(p * Phi((0.023 - g) / 0.020), 4) for g in (0.01, 0.02, 0.03, 0.04)}
                   for p in (0.05, 0.10, 0.20)}


# ---- B7 (A): 機会費用の模型から線を導く (B8 の切り分けの前に固定) ----
SIG, G_MAIN, P_MAX = 0.020, 0.023, 0.20
E_DAY = dict(lo=0.00015, mid=0.0003, hi=0.0007)
STAGE = {"stage0": dict(d_rem=6.0, adj=-0.002), "probe": dict(d_rem=3.5, adj=-0.002), "stage3": dict(d_rem=2.5, adj=0.0)}


def phi(z: float) -> float:
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def Phi_inv(q: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if Phi(mid) < q else (lo, mid)
    return (lo + hi) / 2


DPDLB = phi(G_MAIN / SIG) / SIG


def stop_line(d_rem: float, adj: float, p: float, e_day: float, g_star: float) -> float:
    """p · Φ((g* − g)/σ) = d_rem · e_day · dP/dLB · (1 − p) を解いた Pc (これより下で止める)。"""
    cost = d_rem * e_day * DPDLB * (1 - p)
    q = cost / p
    if q >= 1:
        return float("nan")  # どの Pc でも続ける価値が費用を下回る
    g = g_star - SIG * Phi_inv(q)
    return -(g) - adj


derive = dict(dp_dlb=round(DPDLB, 2), r_per_day={k: round(v * DPDLB * (1 - P_MAX), 4) for k, v in E_DAY.items()})
derive["line_main"] = {st: round(stop_line(c["d_rem"], c["adj"], P_MAX, E_DAY["mid"], 0.023), 4) for st, c in STAGE.items()}
derive["line_sens"] = {st: {f"p{p}_e{k}": round(stop_line(c["d_rem"], c["adj"], p, e, 0.023), 4)
                            for p in (0.05, 0.10, 0.20) for k, e in E_DAY.items()} for st, c in STAGE.items()}
derive["line_gstar"] = {st: {f"g*{g}": round(stop_line(c["d_rem"], c["adj"], P_MAX, E_DAY["mid"], g), 4)
                             for g in (0.013, 0.023, 0.040)} for st, c in STAGE.items()}
# 全体を始める価値と費用 (B4 の機会費用との比較): 出発点 g 0.034、全 8.5 日
derive["whole"] = {f"p{p}": dict(value=round(p * Phi((0.023 - 0.034) / SIG), 4),
                                 cost=round(8.5 * E_DAY["mid"] * DPDLB * (1 - p), 4),
                                 cost_lo=round(8.5 * E_DAY["lo"] * DPDLB * (1 - p), 4),
                                 cost_hi=round(8.5 * E_DAY["hi"] * DPDLB * (1 - p), 4)) for p in (0.05, 0.10, 0.20)}
derive["p_keep_g034_by_gstar"] = {f"g*{g}": round(Phi((g - 0.034) / SIG), 3) for g in (0.013, 0.023, 0.040)}
# R17: 出発点を条件にした段 0 の Pc の分布 (行を替える床 0.003〜0.005 が揺れの大きさ) で、主の線を下回る確率
L0 = derive["line_main"]["stage0"]
derive["stage0_stop_given_start"] = {f"floor{f}": round(Phi((L0 - (-0.036 + 0.002)) / f), 4) for f in (0.003, 0.005, 0.010)}
derive["stage0_stop_true_unc"] = {f"true{t}": round(Phi((L0 - t) / se), 3) for t in (-0.020, -0.034, -0.040, -0.050)}
out["b7_derive"] = derive
print(json.dumps(out, ensure_ascii=False))
