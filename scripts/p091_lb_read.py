"""PROP-091 の LB (Δ1 = −0.004) を機序の側から読む算術 (新しい計算は算術だけ、データは起案時の数え上げ)。

入力: experiments/evidence/p091-prep/{prep,review}.json・p091-prereg/rules.json (登録した予測)
出力: experiments/evidence/submission-p091-lb/lb_read.json

読むこと:
  1. 登録した予測 (中心 +0.0046) と観測の距離 (SE だけ / τ 込み)、H_base0 (真の Δ = 0) との尤度比
  2. D(f) = t_g·G·f + t_l·L·(1−f) の格子 (伝わり t_g・損の伝わり t_l・損の置き方 L・f) で、観測 −0.004 を中心に出す組
     - 登録した予測は損にも伝わり 0.3 を掛けた (t_l = t_g)。損は最終 1 位の直接の入れ替えなので t_l = 1 も並べる
  3. 分子の数で読む: 観測の RR の和 (−0.004 × 400) と、再生の発火あたりの ΔRR (E180 MH・MB116) で f ごとの期待
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "experiments/evidence"
OUT = EV / "submission-p091-lb"

OBS = 0.452 - 0.456          # Δ1
N_PUB = 400                   # public の分子数 (1 分子 ≈ 0.0025)
MH_FRAC = 0.788               # test 側の [M+H]+ ありの割合 (e_adj の慣例)
MB_MH_FRAC = 97 / 116         # MB116 の [M+H]+ ありの割合


def phi(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def main():
    prep = json.load(open(EV / "p091-prep/prep.json"))
    review = json.load(open(EV / "p091-prep/review.json"))
    rules = json.load(open(EV / "p091-prereg/rules.json"))
    fc = rules["lb"]["forecast"]
    center, se, tau = fc["center"], fc["se"], fc["tau"]
    assert abs(center - 0.0046) < 1e-9 and se > 0, "登録した予測が読めない"

    b1 = review["B1_D"]
    G = b1["R0s|sym_central"]["G_eadj"]
    G_sibless = b1["R0s|sibless_gain+sym_central"]["G_eadj"]
    Ls = {"obs": b1["R0s|obs (楽観: 点の欠け)"]["L_adj"],
          "sym_central": b1["R0s|sym_central"]["L_adj"],
          "sym_pess": b1["R0s|sym_pess"]["L_adj"]}
    assert G > 0 and all(v < 0 for v in Ls.values()), "G/L が読めない"

    # 1. 距離と尤度比
    sd_tau = math.sqrt(se ** 2 + tau ** 2)
    dist = {
        "obs": OBS,
        "z_se_only": (OBS - center) / se,
        "z_tau": (OBS - center) / sd_tau,
        "in_band95": abs(OBS - center) <= fc["band95"],
        "lr_H0_vs_forecast_se_only": phi(OBS / se) / phi((OBS - center) / se),
        "lr_H0_vs_forecast_tau": phi(OBS / sd_tau) / phi((OBS - center) / sd_tau),
        "obs_ci95_se_only": [OBS - 1.96 * se, OBS + 1.96 * se],
        "p_obs_le_given_true_ge_line_se_only": 0.5 * math.erfc((0.003 - OBS) / se / math.sqrt(2)),
    }

    # 2. 格子
    grid = []
    for gname, g in (("G", G), ("G_sibless", G_sibless)):
        for tg in (0.1, 0.3, 0.6):
            for tl_name in ("uniform", "loss_1.0"):
                tl = tg if tl_name == "uniform" else 1.0
                for lname, L in Ls.items():
                    row = {"gain": gname, "t_g": tg, "t_l": tl_name, "L": lname, "centers": {}}
                    for f in (0.0, 0.25, 0.40, 0.52):
                        c = tg * g * f + tl * L * (1 - f)
                        row["centers"][str(f)] = round(c, 4)
                    # 観測を中心に出す f (0-1 の中に無ければ None)
                    den = tg * g - tl * L
                    f_star = (OBS - tl * L) / den
                    row["f_implied"] = round(f_star, 3) if 0 <= f_star <= 1 else None
                    row["lr_vs_registered_at_f0.40"] = round(
                        phi((OBS - row["centers"]["0.4"]) / se) / phi((OBS - center) / se), 2)
                    grid.append(row)

    # 3. 分子の数
    r = prep["rules"]["R0s_sameform_gl"]
    e = r["E180_MH"]; m = r["MB116"]
    drr_per_fire_e180 = e["dmrr"] * e["n"] / e["n_fire"]
    drr_per_fire_mb = m["dmrr"] * m["n"] / m["n_fire"]
    fire_rate_e180 = e["n_fire"] / e["n"]                 # [M+H]+ ありの分子あたり
    fire_rate_mb_mh = m["n_fire"] / (m["n"] * MB_MH_FRAC)  # [M+H]+ ありの分子あたり
    counts = {
        "obs_rr_sum_public": round(OBS * N_PUB, 2),
        "replay": {"E180_MH": {"fire": e["n_fire"], "up": e["n_up"], "down": e["n_down"],
                               "drr_per_fire": round(drr_per_fire_e180, 3)},
                   "MB116": {"fire": m["n_fire"], "up": m["n_up"], "down": m["n_down"],
                             "drr_per_fire": round(drr_per_fire_mb, 3)}},
        "by_f_replay_rates": {},
    }
    for f in (0.0, 0.1, 0.25, 0.40):
        n_mh = N_PUB * MH_FRAC
        fires_e = n_mh * f * fire_rate_e180
        fires_m = n_mh * (1 - f) * fire_rate_mb_mh
        counts["by_f_replay_rates"][str(f)] = {
            "fires_e180_type": round(fires_e, 1), "fires_pool_type": round(fires_m, 1),
            "rr_sum_t1": round(fires_e * drr_per_fire_e180 + fires_m * drr_per_fire_mb, 2),
            "rr_sum_gain_t0.3_loss_t1": round(0.3 * fires_e * drr_per_fire_e180 + fires_m * drr_per_fire_mb, 2),
        }
    # 対称モデルの損 (分子あたり) = 0.5·r·p を RR の和に
    counts["sym_central_loss_rr_sum_f0"] = round(Ls["sym_central"] * N_PUB, 2)
    counts["sym_pess_loss_rr_sum_f0"] = round(Ls["sym_pess"] * N_PUB, 2)

    # 4. 同じ連鎖 (E180 MH → e_adj → D(f) × 伝わり) の PROP-086 と同時に読む
    #    086: D(f) は p086-u7/g0.json (線形 D(f) = G·f + L·(1−f) に戻す)、LB Δ1 +0.002 (submission-p086-lb)
    g86 = json.load(open(EV / "p086-u7/g0.json"))
    d25, d52 = g86["D"]["0.25"], g86["D"]["0.52"]
    slope = (d52 - d25) / 0.27
    L86 = d25 - 0.25 * slope
    G86 = L86 + slope
    se86 = g86["forecast"]["se_lb"]
    OBS86 = 0.456 - 0.454
    assert G86 > 0 and L86 < 0 and se86 > 0, "086 の D(f) が読めない"
    def joint_fit(sd91, sd86):
        """f を 0-1 で最尤にした組ごとの尤度比。前提: 086 と 091 で伝わり t を共有する (未検証)"""
        jt = {"sd91": round(sd91, 4), "sd86": round(sd86, 4), "rows": []}
        fs = [i / 100 for i in range(0, 101)]
        for tg in (0.1, 0.3, 0.6):
            for tl_name in ("uniform", "loss_1.0"):
                tl = tg if tl_name == "uniform" else 1.0
                for lname in ("obs", "sym_central", "sym_pess"):
                    L = Ls[lname]
                    best = None
                    for f in fs:
                        c91 = tg * G * f + tl * L * (1 - f)
                        c86 = tg * G86 * f + tl * L86 * (1 - f)
                        ll = math.log(phi((OBS - c91) / sd91)) + math.log(phi((OBS86 - c86) / sd86))
                        if best is None or ll > best[0]:
                            best = (ll, f, c91, c86)
                    jt["rows"].append({"t_g": tg, "t_l": tl_name, "L91": lname, "f_best": best[1],
                                       "c91": round(best[2], 4), "c86": round(best[3], 4),
                                       "eff_gain91": round(tg * G * best[1], 4),
                                       "eff_loss91": round(tl * L * (1 - best[1]), 4),
                                       "loglik": round(best[0], 3)})
        mx = max(r["loglik"] for r in jt["rows"])
        for r_ in jt["rows"]:
            r_["lr_vs_best"] = round(math.exp(r_["loglik"] - mx), 3)
        jt["registered_type_best_f"] = [r_ for r_ in jt["rows"] if r_["t_g"] == 0.3 and r_["t_l"] == "uniform"
                                        and r_["L91"] == "sym_central"][0]
        c91r = 0.3 * G * 0.40 + 0.3 * Ls["sym_central"] * 0.60
        c86r = 0.3 * G86 * 0.40 + 0.3 * L86 * 0.60
        llr = math.log(phi((OBS - c91r) / sd91)) + math.log(phi((OBS86 - c86r) / sd86))
        jt["registered_at_f040"] = {"c91": round(c91r, 4), "c86": round(c86r, 4),
                                    "lr_vs_best": round(math.exp(llr - mx), 3)}
        return jt

    joint = {"p086": {"G": round(G86, 5), "L": round(L86, 5), "se_lb": round(se86, 4), "obs": OBS86},
             "assumptions": "086 と 091 で伝わり t を共有 (未検証、memory component-gain-transfer-not-constant と逆向きの前提)",
             "se_only": joint_fit(se, se86),
             "tau": joint_fit(math.sqrt(se ** 2 + tau ** 2), math.sqrt(se86 ** 2 + tau ** 2))}
    for mode in ("se_only", "tau"):
        print(mode, "登録した型 f=0.40:", joint[mode]["registered_at_f040"],
              "f 最尤:", joint[mode]["registered_type_best_f"])
    # Δ1 は 3 桁の丸めの差
    dist["delta1_interval_rounding"] = [round(0.4515 - 0.4565, 4), round(0.4525 - 0.4555, 4)]
    dist["rr_sum_interval_public"] = [round(dist["delta1_interval_rounding"][0] * N_PUB, 1),
                                      round(dist["delta1_interval_rounding"][1] * N_PUB, 1)]

    OUT.mkdir(parents=True, exist_ok=True)
    out = {"registered": fc, "G": G, "G_sibless": G_sibless, "L": Ls,
           "distance": dist, "grid": grid, "counts": counts, "joint_with_p086": joint}
    for mode in ("se_only", "tau"):
        print(f"086 と同時 ({mode}、f を 0-1 で最尤):")
        for r_ in sorted(joint[mode]["rows"], key=lambda x: -x["loglik"]):
            print("  ", r_)
    (OUT / "lb_read.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    print("距離:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in dist.items()},
                              ensure_ascii=False))
    print("観測を中心に出す f (G・t_g・t_l・L):")
    for row in grid:
        if row["gain"] == "G":
            print(f"  t_g {row['t_g']} t_l {row['t_l']:8s} L {row['L']:11s} f* {row['f_implied']}  "
                  f"中心 f=0/0.25/0.40/0.52 {list(row['centers'].values())}  LR(0.40 対 登録) {row['lr_vs_registered_at_f0.40']}")
    print("分子の数:", json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
