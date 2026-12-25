"""PROP-147 段 4 の LB 4 本を p147-rule-lb4 (rule.json の addenda) の帯で読む。

入力: rule.json の p147-rule-lb4 (値の前に固定した中心・帯・読み方) と、下の LB の値
(scripts/kg.sh competitions submissions と KaggleApi の total_bytes、2026-11-18 取得)。
出力: experiments/evidence/submission-p147-lb/lb.json

読み方 (rule の reading・guard_off_issue・b2_vs_b3mn・quota) をそのまま当てる。新しい線は足さない。
LB は 3 桁表示なので差は ±0.001 の丸めの幅を持つ (片側 ±0.0005)。
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "experiments/evidence/p147-rule/rule.json"
OUT = ROOT / "experiments/evidence/submission-p147-lb/lb.json"

PARTNER = {"ref": 58263027, "lb": 0.401, "total_bytes": 515665, "desc": "δ_R+守り (casmi26-p136d-src 版 2)"}
# total_bytes は KaggleApi.competition_submissions の値 (採点された file の大きさ)
LB = {
    "B2_on": {"ref": 58447825, "lb": 0.399, "total_bytes": 516816, "kernel": "casmi26-p147b2-src", "ver": 3,
              "date_utc": "2026-11-16T23:49", "desc": "b2-guard"},
    "B2_off": {"ref": 58456084, "lb": 0.401, "total_bytes": 516859, "kernel": "casmi26-p147b2o-src", "ver": 2,
               "date_utc": "2026-11-17T04:34", "desc": "b2-noguard"},
    "B3mn_on": {"ref": 58457667, "lb": 0.400, "total_bytes": 516774, "kernel": "casmi26-p147b3n-src", "ver": 2,
                "date_utc": "2026-11-17T05:32", "desc": "b3mn-guard"},
    "B3mc_off": {"ref": 58461548, "lb": 0.403, "total_bytes": 516925, "kernel": "casmi26-p147b3c-src", "ver": 2,
                 "date_utc": "2026-11-17T07:54", "desc": "b3mc-noguard"},
}
# 同じ public の他の提出の大きさ (quota (5): 3 桁で同じ LB のとき file の大きさを比べる)
OTHER_BYTES = {"p149-P1 (0.401)": 515680, "p145 (0.393)": 515843, "p143 (0.384)": 515772}
PAIRS = {"B2off_minus_B2on": ("B2_off", "B2_on"), "B3mn_minus_B2": ("B3mn_on", "B2_on"),
         "B3mcoff_minus_B2on": ("B3mc_off", "B2_on")}
ROUND = 0.0005  # 3 桁表示の片側の丸め


def norm_logpdf(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - math.log(sd)


def read_one(delta, e):
    lo, hi = e["band"]
    sd = e["half_width"] / 1.96
    rng = [round(delta - 2 * ROUND, 4), round(delta + 2 * ROUND, 4)]
    if delta < lo:
        reading = "below"
    elif delta > hi:
        reading = "above"
    else:
        reading = "inside"
    c = e["centers"]
    lr_out_vs_w = math.exp(norm_logpdf(delta, c["H_out"], sd) - norm_logpdf(delta, c["H_w"], sd))
    return {
        "delta": round(delta, 4), "delta_rounding_range": rng, "band": [lo, hi], "center": e["center"],
        "centers": c, "reading": reading,
        "in_band_all_rounding": lo <= rng[0] and rng[1] <= hi,
        "resid_vs_center": round(delta - e["center"], 4),
        "resid_vs_H_out": round(delta - c["H_out"], 4),
        "z_vs_center": round((delta - e["center"]) / sd, 2),
        "lr_H_out_over_H_w": round(lr_out_vs_w, 2),
        "molecule_equiv_public": round(delta * 124, 2),
    }


def main():
    rule = json.loads(RULE.read_text())
    lb4 = next(a for a in rule["addenda"] if a.get("id") == "p147-rule-lb4")
    res = {"rule": "p147-rule-lb4", "partner": PARTNER, "entries": {}, "pairs": {}, "checks": {}}

    # quota (5): 採点された file の大きさが δ_R・他の欄・他の提出と違うこと
    sizes = {k: v["total_bytes"] for k, v in LB.items()}
    allb = list(sizes.values()) + [PARTNER["total_bytes"]] + list(OTHER_BYTES.values())
    assert len(set(allb)) == len(allb), f"採点された file の大きさが重なる: {sizes}"
    res["checks"]["total_bytes_distinct"] = {"entries": sizes, "partner": PARTNER["total_bytes"],
                                             "others": OTHER_BYTES, "pass": True}
    # quota (5) の発火: LB が δ_R と 3 桁で同じ欄
    res["checks"]["same_as_partner_3digit"] = [k for k, v in LB.items() if abs(v["lb"] - PARTNER["lb"]) < 1e-9]

    for k, v in LB.items():
        e = lb4["entries"][k]
        r = read_one(v["lb"] - PARTNER["lb"], e)
        r.update({"lb": v["lb"], "ref": v["ref"], "kernel": v["kernel"], "kernel_version": v["ver"],
                  "total_bytes": v["total_bytes"], "label": e["label"], "lb_abs_band": e["lb_abs"],
                  "detect_noise_only": e["detect_noise_only"]})
        res["entries"][k] = r
    for k, (a, b) in PAIRS.items():
        e = lb4["pairs_between_entries"][k]
        res["pairs"][k] = read_one(LB[a]["lb"] - LB[b]["lb"], e) | {"label": e["label"]}

    # 守りを戻す条件 (11-16 ユーザー決定で外した後): 対が帯の下端より下なら戻す
    p = res["pairs"]["B2off_minus_B2on"]
    res["guard_revert"] = {"user_decision": "2026-11-16 守りを外す (案 A、PROP §5)",
                           "rule": lb4["guard_off_issue"]["revert_condition"],
                           "pair_delta": p["delta"], "lower": p["band"][0],
                           "revert": p["delta"] < p["band"][0],
                           "note_g3p": "B2 守りなしは段 4 の G3′ の d −0.0072 [−0.0121, −0.0023] needs_fix (ii): NB の窓で MM2-A が d だけ下がった形"}
    q = res["pairs"]["B3mn_minus_B2"]
    res["b2_vs_b3mn"] = {"rule": lb4["b2_vs_b3mn"]["rule"], "pair_delta": q["delta"], "band": q["band"],
                         "choice": "B2" if q["reading"] == "inside" or q["reading"] == "below" else "B3mn"}
    # 4 欄の中心との差 (4 欄は共通の土台で強く相関、実効の回数は ~1)
    rs = [res["entries"][k]["resid_vs_center"] for k in LB]
    ro = [res["entries"][k]["resid_vs_H_out"] for k in LB]
    res["summary"] = {"n_inside": sum(r["reading"] == "inside" for r in res["entries"].values()),
                      "all_below_center": all(x < 0 for x in rs),
                      "mean_resid_vs_center": round(sum(rs) / 4, 4),
                      "mean_resid_vs_H_out": round(sum(ro) / 4, 4),
                      "mean_delta": round(sum(v["lb"] - PARTNER["lb"] for v in LB.values()) / 4, 4)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for k, r in res["entries"].items():
        print(k, r["lb"], r["delta"], r["band"], r["center"], r["reading"], r["resid_vs_center"], r["lr_H_out_over_H_w"])
    for k, r in res["pairs"].items():
        print(k, r["delta"], r["band"], r["center"], r["reading"])
    print("revert", res["guard_revert"]["revert"], "| b2_vs_b3mn", res["b2_vs_b3mn"]["choice"], "|", res["summary"])


if __name__ == "__main__":
    main()
