"""PROP-045: public の分子数 n ごとの LB の読み (1 分子の重み・public→private の SE・帯の誤採用率) の表。

モデル: 2 本の提出の分子ごとの差 d_i は平均 δ・SD σ_d。public n_pub / private n_priv 分子 (重ならない)。
  Δ_pub ~ N(δ, σ²/n)、Δ_priv ~ N(δ, σ²/n_priv) (独立)
  public→private の SE = σ·√(1/n_pub + 1/n_priv)  (平坦事前で Δ_priv | Δ_pub ~ N(Δ_pub, SE²))
σ_d = 0.09〜0.13 は submission-p033-a4-r2-lb-erratum の panel の分子ごとの差の SD。

使い方: .venv/bin/python scripts/p045_se.py → experiments/evidence/p045/se_table.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/evidence/p045/se_table.json"
N_TOTAL = 400


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def main():
    rows = []
    # (n_pub, n_priv): 748068 の 130 / 半々 / 格子が指す ~397 に private 100・200・400 (private の大きさは未知)
    for n, n_priv in [(130, 270), (200, 200), (397, 100), (397, 200), (397, 400)]:
        for sd in [0.09, 0.13]:
            se_pub = sd / math.sqrt(n)
            se_pp = sd * math.sqrt(1 / n + 1 / n_priv)
            rows.append({
                "n_pub": n, "n_priv": n_priv, "sigma_d": sd,
                "one_molecule": round(1 / n, 4),
                "se_pub": round(se_pub, 4),
                "se_pub_to_priv": round(se_pp, 4),
                "p_adopt_rule_+0.003_if_delta0": round(1 - phi(0.003 / se_pub), 3),
                "p_adopt_rule_+0.003_if_delta+0.004": round(1 - phi((0.003 - 0.004) / se_pub), 3),
                "p_outside_band_0.010_if_delta0": round(2 * (1 - phi(0.010 / se_pub)), 3),
                "p_priv_pos_given_pub_+0.003": round(phi(0.003 / se_pp), 3),
                "p_priv_pos_given_pub_+0.010": round(phi(0.010 / se_pp), 3),
            })
    # 旧来の読み (n = 400 を public とみなし、private の標本を無視): SE = σ/√400
    old = [{"sigma_d": sd, "se_old_n400": round(sd / 20, 4), "se_old_n100": round(sd / 10, 4)} for sd in [0.09, 0.13]]
    OUT.write_text(json.dumps({"N_total": N_TOTAL, "rows": rows, "old_reading": old}, ensure_ascii=False, indent=1))
    keys = ["n_pub", "n_priv", "sigma_d", "one_molecule", "se_pub", "se_pub_to_priv", "p_adopt_rule_+0.003_if_delta0",
            "p_adopt_rule_+0.003_if_delta+0.004", "p_outside_band_0.010_if_delta0", "p_priv_pos_given_pub_+0.003",
            "p_priv_pos_given_pub_+0.010"]
    print("\t".join(keys))
    for r in rows:
        print("\t".join(str(r[k]) for k in keys))
    print(old)


if __name__ == "__main__":
    main()
