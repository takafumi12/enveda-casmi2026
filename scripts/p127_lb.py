"""PROP-127: LB 1 本 (β″_abs + 守り θ=1 = casmi26-p127-src v2、ref 57984751) を事前の帯と照らす。

読みは LB の前に固定した物だけを使う (submission-p127-rule = experiments/evidence/p127-smoke/band.json、
p127-rule = experiments/evidence/p127-rule/rules.json の unexpected・stage2)。
- U3: Δ1 = LB − 0.393 (α_d NB) が band_vs_alpha_d.delta の内か (丸めの両端でも判定)
- U3 の調べ (rules.json unexpected.U3 の順): (1) 配線 (R4・版) (2) PROP-125 の 2 本の LB と同じ側か
  (3) 中心の感度の表で観測を説明できる組の面 (点として読まない) (4) 守りでは説明しない
- 記述: 中心からの外れ・z・分子換算・対 v5 (i)・対 β′ (ii)・量 × 影響の分け (band.json の層の値。LB の層は見えない)

新しい計算はしない (band.json と LB の 1 行と台帳の PROP-125 の LB の値だけ)。
出力: experiments/evidence/submission-p127-lb/lb.json (集計の数字だけ、分子 id なし)
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LB_CSV = (ROOT / "data/processed/p127/lb/lb_57984751.csv").resolve()
BAND = json.loads((ROOT / "experiments/evidence/p127-smoke/band.json").read_text())
RULES = json.loads((ROOT / "experiments/evidence/p127-rule/rules.json").read_text())

ALPHA_D_LB = 0.393  # submission-p121-lb
V5_LB = 0.399  # submission-p112-lb
REF = "57984751"
N = BAND["fixed"]["n_lb"]
RHO = BAND["fixed"]["rho"]
W = BAND["fixed"]["w"]


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def read_lb():
    rows = list(csv.reader(LB_CSV.open()))
    assert len(rows) == 1, rows
    r = rows[0]
    assert r[0] == REF and r[4] == "SubmissionStatus.COMPLETE", r
    assert "p127-web-check" in r[3], r  # 提出の説明 = submit_cmd の版 2 の行
    lb = float(r[5])
    assert 0.0 < lb < 1.0, lb
    return {"ref": r[0], "date_utc": r[2], "description": r[3], "status": r[4], "lb": lb}


# PROP-125 の 2 本の LB (main の台帳 submission-p125b-lb・submission-p125d-lb の metric から写す。
# この branch は PROP-125 の LB の行を取り込んでいないので値で置く)
P125_LB = {
    "submission-p125b-lb": {"lb": 0.366, "delta1": -0.027, "miss_vs_center": -0.0345},
    "submission-p125d-lb": {"lb": 0.375, "delta1": -0.018, "miss_vs_center": -0.0272},
}


def ledger_lb(lid):
    return P125_LB[lid]


rec = read_lb()
a = BAND["band_vs_alpha_d"]
lo, hi = a["delta"]
se, tau, c, half = a["se"], a["tau"], a["center"], a["half_width"]
d1 = round(rec["lb"] - ALPHA_D_LB, 4)
# LB と 0.393 の両方が 3 桁の丸め → Δ1 は ±0.001 の幅
d1_rng = [round(d1 - 0.001, 4), round(d1 + 0.001, 4)]
in_band = lo <= d1 <= hi
miss = d1 - c

# --- 層ごとの中心への寄与 (ρ × w × 層の Δ)、C3 は 0 ---
L = BAND["sensitivity"]["layer_delta"]  # C − α_d (全分子) + 守り − C (読む半分)
contrib = {"C1": RHO * W["C1"] * L["C1_np"], "C2a": RHO * W["C2a"] * L["C2a"], "C2b": RHO * W["C2b"] * L["C2b"], "C3": 0.0}
assert abs(sum(contrib.values()) - c) < 1e-9, (contrib, c)
# 動いた分子の割合: 主の帯の C1 = 1.0 は α_d を v5 + 定数で置く作り (submission-p127-rule notes) なので
# C1 は対 v5 の moved (記述の帯 (i)) を代わりに使う
mv = {"C1": BAND["desc_vs_v5"]["moved_frac"]["C1"], "C2a": a["moved_frac"]["C2a"], "C2b": a["moved_frac"]["C2b"]}
per_moved = {k: L[{"C1": "C1_np"}.get(k, k)] / mv[k] for k in mv}
mols = {k: W[k] * N for k in W}
contrib_mol = {k: v * N for k, v in contrib.items()}

# --- U3 の調べ (2): PROP-125 の 2 本と同じ側か ---
bp = ledger_lb("submission-p125b-lb")
cr = ledger_lb("submission-p125d-lb")
pb = BAND["desc_vs_beta_prime"]
d_bp = round(rec["lb"] - bp["lb"], 4)
miss_bp_pair = d_bp - pb["center"]
# p127 の中心の式の中で β′ に当たる中心 = 主の中心 − (ii) の中心。観測の β′ の Δ1 と比べた外れ = 共通の部分
bp_center_in_p127 = c - pb["center"]
common_miss = bp["delta1"] - bp_center_in_p127
same_side = {
    "p125b_bp_allow": {"delta1": bp["delta1"], "miss_vs_own_center": bp["miss_vs_center"], "below_center": bp["miss_vs_center"] < 0},
    "p125d_c_rel": {"delta1": cr["delta1"], "miss_vs_own_center": cr["miss_vs_center"], "below_center": cr["miss_vs_center"] < 0},
    "p127": {"delta1": d1, "miss_vs_own_center": round(miss, 4), "below_center": miss < 0},
    "all_same_side": bp["miss_vs_center"] < 0 and cr["miss_vs_center"] < 0 and miss < 0,
    "all_delta1_negative": bp["delta1"] < 0 and cr["delta1"] < 0 and d1 < 0,
    "split_of_miss": {
        "bp_center_in_p127_formula": round(bp_center_in_p127, 4),
        "common_part_bp_obs_minus_center": round(common_miss, 4),
        "pair_part_p127_minus_bp_obs_minus_center": round(miss_bp_pair, 4),
        "sum_check": round(common_miss + miss_bp_pair - miss, 6),
        "common_share": round(common_miss / miss, 3),
        "common_mol": round(common_miss * N, 2),
        "pair_mol": round(miss_bp_pair * N, 2),
        "note": "主の中心 = (β′ に当たる中心) + (ii) の中心 と置いた分け (記述)。β′ の観測は 1 回の引きで、2 本の LB の揺れは強く相関する (§7.2)",
    },
    "rule": "同じ側でも p127 の中心・ρ は変えない (R6)",
}

# --- U3 の調べ (3): 中心の感度の表 (事前の 48 点) で説明できる組の面 ---
grid = BAND["sensitivity"]["grid"]
in_lb_noise = sorted(k for k, v in grid.items() if v - 1.96 * se <= d1)
in_half = sorted(k for k, v in grid.items() if v - half <= d1)
by_rho = {}
for k, v in grid.items():
    r = k.split("rho=")[1]
    by_rho.setdefault(r, []).append(v)
whatif = {
    # 得 (C2a・C2b) が test で出ない
    "C2a_gain_0_on_test": c - contrib["C2a"],
    "C2a_and_C2b_gain_0_on_test": c - contrib["C2a"] - contrib["C2b"],
    "rho_1": a["D3_tt_raw"],
    # 格子の外 (得と損で伝わりが違う): 得の伝わり 0・損の伝わり 1 (PROP-125 考察レビュー B1 と同じ型)
    "gain_tr0_loss_tr1_C1w_0.2": 0.2 * L["C1_np"],
    "gain_tr0_loss_tr1_C1w_0.3": 0.3 * L["C1_np"],
    "gain_tr0_loss_tr1_C1w_0.5": 0.5 * L["C1_np"],
    # C の部分 (守り抜き) の C1 の損だけが伝わる
    "gain_tr0_C_part_C1_loss_tr1_C1w_0.3": 0.3 * a["parts"]["C_minus_alpha_all"]["C1_np"],
    "gain_tr0_C_part_C1_loss_tr1_C1w_0.5": 0.5 * a["parts"]["C_minus_alpha_all"]["C1_np"],
}
sens = {
    "grid_min": round(min(grid.values()), 5),
    "grid_max": round(max(grid.values()), 5),
    "grid_all_above_obs": all(v > d1 for v in grid.values()),
    "n_grid": len(grid),
    "n_within_lb_noise_1.96se": len(in_lb_noise),
    "within_lb_noise_1.96se": in_lb_noise,
    "n_within_band_half": len(in_half),
    "within_band_half": in_half,
    "max_center_by_rho": {r: round(max(v), 5) for r, v in sorted(by_rho.items())},
    "whatif_center": {k: round(v, 4) for k, v in whatif.items()},
    "whatif_z_lb_noise": {k: round((d1 - v) / se, 2) for k, v in whatif.items()},
    "note": "LB の層は見えないので組は面として示し点として読まない (rules.json unexpected.U3 (3))。格子は事前 (p127-rule) の 48 点、層の値は NB (band.json)",
}

# --- U3 の調べ (4): 守りでは説明しない ---
guard = {
    "guard_only_center": round(BAND["sens"]["guard_only_center"], 4),
    "guard_only_mol_pub": round(BAND["sens"]["guard_only_mol_pub"], 2),
    "miss_mol": round(miss * N, 2),
    "rule": "守りでは説明しない (0.09 分子 ≪ 外れ)",
}

out = dict(rec)
out.update(
    {
        "arm": "b2_abs + guard θ=1",
        "kernel": "kanekotakafumi/casmi26-p127-src",
        "version": 2,
        "ledger_id": "submission-p127-lb",
        "baseline_lb": ALPHA_D_LB,
        "delta1": d1,
        "delta1_range_rounding": d1_rng,
        "band_delta": [round(lo, 4), round(hi, 4)],
        "band_lb": [round(x, 3) for x in a["lb"]],
        "in_band": in_band,
        "in_band_any_rounding": d1_rng[1] >= lo and d1_rng[0] <= hi,
        "U3": not in_band,
        "center": round(c, 4),
        "miss_vs_center": round(miss, 4),
        "dist_to_band_low": round(d1 - lo, 4),
        "dist_to_band_low_mol": round((d1 - lo) * N, 2),
        "z_se_only": round(miss / se, 2),
        "z_se_tau": round(miss / math.hypot(se, tau), 2),
        "p_le_obs_se_tau": round(phi(miss / math.hypot(se, tau)), 3),
        "z_band_style": round(miss / math.hypot(se, tau / 1.96), 2),
        "p_le_obs_band_style": round(phi(miss / math.hypot(se, tau / 1.96)), 3),
        "null_rate_U3": RULES["unexpected"]["null_rate"],
        "molecule_equiv_delta1": round(d1 * N, 2),
        "molecule_equiv_miss": round(miss * N, 2),
        "ci95_delta1_lb_noise": [round(d1 - 1.96 * se, 4), round(d1 + 1.96 * se, 4)],
        "c2a_excluded": {"center": round(BAND["sens"]["x2a"], 4), "miss": round(d1 - BAND["sens"]["x2a"], 4)},
        "desc_vs_v5": {
            "delta": round(rec["lb"] - V5_LB, 4),
            "mol": round((rec["lb"] - V5_LB) * N, 2),
            "band_lb": [round(x, 3) for x in BAND["desc_vs_v5"]["lb"]],
            "in_band": BAND["desc_vs_v5"]["lb"][0] <= rec["lb"] <= BAND["desc_vs_v5"]["lb"][1],
            "center_lb": round(BAND["desc_vs_v5"]["lb_center"], 4),
        },
        "desc_vs_beta_prime": {
            "lb_bp": bp["lb"],
            "delta": d_bp,
            "range_rounding": [round(d_bp - 0.001, 4), round(d_bp + 0.001, 4)],
            "mol": round(d_bp * N, 2),
            "band_lb": [round(x, 3) for x in pb["lb"]],
            "band_lb_tau_main": [round(x, 3) for x in pb["lb_tau_main"]],
            "in_band": pb["lb"][0] <= rec["lb"] <= pb["lb"][1],
            "center": round(pb["center"], 4),
            "miss_vs_center": round(miss_bp_pair, 4),
            "z_se_tau": round(miss_bp_pair / math.hypot(pb["se"], pb["tau"]), 2),
            "lb_c_rel": cr["lb"],
        },
        "U3_check": {
            "1_wiring": "R4 p127-web-check 全通過 (W0〜W6・W3e)、提出 = casmi26-p127-src 版 2 (submit_cmd の -v 2、説明に p127-web-check、versions.json の current 2)。hidden の中身は外から見えない",
            "2_same_side_as_p125": same_side,
            "3_sensitivity": sens,
            "4_guard": guard,
        },
        "U5": "判定できない (hidden の出力は外から見えない。発火の割合は Web の visible で 1/12)",
        "decomp": {
            "center_contrib": {k: round(v, 4) for k, v in contrib.items()},
            "center_contrib_mol": {k: round(v, 2) for k, v in contrib_mol.items()},
            "layer_delta": {k: round(v, 4) for k, v in L.items()},
            "layer_parts": {
                "C_minus_alpha_all": {k: round(v, 4) for k, v in a["parts"]["C_minus_alpha_all"].items()},
                "guard_minus_C_read": {k: round(v, 4) for k, v in a["parts"]["guard_minus_C_read"].items()},
            },
            "moved_frac": {k: round(v, 3) for k, v in mv.items()},
            "moved_frac_note": "C1 は対 v5 の moved (主の帯の C1 = 1.0 は α_d を v5 + 定数で置く作りのため使わない)",
            "per_moved_mol_effect": {k: round(v, 3) for k, v in per_moved.items()},
            "test_mols_by_weight": {k: round(v, 1) for k, v in mols.items()},
            "test_moved_mols": {k: round(mols[k] * mv[k], 1) for k in mv},
            "note": "LB の層は見えないので記述 (点として読まない)",
        },
        "U1": False,  # COMPLETE (採点エラーなし)
        "U2": False,  # p127-web-check 全通過
        "verdict": "adopted-info",
        "stage2": "candidate",
        "stage2_rule": RULES["stage2"]["record"],
    }
)
d = ROOT / "experiments/evidence/submission-p127-lb"
d.mkdir(parents=True, exist_ok=True)
(d / "lb.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("lb", "delta1", "delta1_range_rounding", "band_delta", "in_band", "in_band_any_rounding", "U3",
                                      "miss_vs_center", "dist_to_band_low_mol", "z_se_only", "z_se_tau", "z_band_style",
                                      "p_le_obs_band_style", "molecule_equiv_delta1", "molecule_equiv_miss")}, ensure_ascii=False))
print("v5", json.dumps(out["desc_vs_v5"], ensure_ascii=False))
print("bp", json.dumps(out["desc_vs_beta_prime"], ensure_ascii=False))
print("same_side", json.dumps(same_side, ensure_ascii=False))
print("sens", json.dumps({k: v for k, v in sens.items() if not k.startswith("within")}, ensure_ascii=False))
print("within_half", in_half)
print("within_noise", in_lb_noise)
print("decomp", json.dumps(out["decomp"], ensure_ascii=False))
print("c2a_excluded", out["c2a_excluded"])
