"""PROP-100 §3 の線の判別力 (設計レビュー B4): 真の Δ ごとの P(届かない / 同等 / 間) を正規近似の Monte Carlo で [計 + 仮定]。
仮定: Δ_MB (全段、MB116) = Δ、Δ_E180 = 0.2·Δ (E180 は engine 1 の pool の外)、L1 (MB116 の engine 1 単独) = 1.5·Δ、
SE は (MB 全段, E180 全段, L1) = 低 (0.012, 0.004, 0.015) / 高 (0.020, 0.006, 0.025)、L1 と MB 全段の相関 0.7。
線 (§3): 届かない = L1 ≤ −0.040、または帯のどこかの f で D̂(f) < −b かつ CI 上端 < 0 / 同等 = 帯の全 f で D̂(f) ≥ −b (届かないでない) / 間 = それ以外。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p100_gate_power.py
"""
import json
import numpy as np

F, B, N = (0.48, 0.75), 0.010, 200000


def run(delta, se_mb, se_e, se_l1, rng):
    z = rng.standard_normal((N, 3))
    mb = delta + se_mb * z[:, 0]
    l1 = 1.5 * delta + se_l1 * (0.7 * z[:, 0] + np.sqrt(1 - 0.49) * z[:, 1])
    e = 0.2 * delta + se_e * z[:, 2]
    fail = l1 <= -0.040
    ok = np.ones(N, bool)
    for f in F:
        d = f * mb + (1 - f) * e
        se = np.sqrt((f * se_mb) ** 2 + ((1 - f) * se_e) ** 2)
        fail |= (d < -B) & (d + 1.96 * se < 0)
        ok &= d >= -B
    ok &= ~fail
    return dict(fail=round(float(fail.mean()), 3), eq=round(float(ok.mean()), 3), mid=round(float((~fail & ~ok).mean()), 3))


rng = np.random.default_rng(100)
out = {}
for name, se in (('se_low', (0.012, 0.004, 0.015)), ('se_high', (0.020, 0.006, 0.025))):
    out[name] = {str(d): run(d, *se, rng) for d in (0.0, -0.005, -0.010, -0.015, -0.020, -0.030)}
print(json.dumps(out))
