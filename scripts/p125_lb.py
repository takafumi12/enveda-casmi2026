"""PROP-125: LB 2 本 (β′ = casmi26-p125b-src v2、C_rel = casmi26-p125d-src v2) を事前の帯と照らす。

読みは LB の前に固定した物だけを使う (submission-p125-rule = band.json、rules.json の unexpected・verdict)。
- U3: 各腕の Δ1 = LB − 0.393 (α_d NB) が band_delta の内か
- U4: LB(C_rel) − LB(β′) が pair の帯の内か
- 記述: 中心からの外れ・z (SE だけ / SE と τ)・分子換算・対 v5 (0.399)・§4.1 (ii) の Δ1 > −0.003・
  量 × 影響の分け (band.json の層の値から。LB の層は見えないので what-if の表で、点としては読まない)

出力: experiments/evidence/submission-p125b-lb/lb.json・submission-p125d-lb/lb.json (集計の数字だけ)
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LBDIR = (ROOT / "data/processed/p125/lb").resolve()
BAND = json.loads((ROOT / "experiments/evidence/p125-smoke/band.json").read_text())
RULES = json.loads((ROOT / "experiments/evidence/p125-rule/rules.json").read_text())

ALPHA_D_LB = 0.393  # submission-p121-lb
V5_LB = 0.399  # submission-p112-lb
N = 124
RHO = BAND["fixed"]["rho"]
W = BAND["fixed"]["w_tt"]

LB_FILES = {
    "bp_allow": ("b", "57966777", "casmi26-p125b-src", "submission-p125b-lb"),
    "c_rel": ("d", "57966807", "casmi26-p125d-src", "submission-p125d-lb"),
}


def read_lb(sub, ref):
    p = LBDIR / sub / f"lb_{ref}.csv"
    rows = list(csv.reader(p.open()))
    assert len(rows) == 1, (p, rows)
    r = rows[0]
    assert r[0] == ref and r[4] == "SubmissionStatus.COMPLETE", r
    lb = float(r[5])
    assert 0.0 < lb < 1.0, lb
    return {"ref": r[0], "date_utc": r[2], "description": r[3], "status": r[4], "lb": lb}


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


out = {}
for arm, (sub, ref, kernel, lid) in LB_FILES.items():
    rec = read_lb(sub, ref)
    a = BAND["arms"][arm]
    d1 = round(rec["lb"] - ALPHA_D_LB, 4)
    lo, hi = a["band_delta"]
    se, tau, c = a["SE"], a["tau"], a["center"]
    miss = d1 - c
    # 層ごとの中心への寄与 (ρ × w × G)。C3 は帯の式で 0 (PROP-121 §3.3 と同じ、正解が候補に無い層)
    contrib = {
        "C1": RHO * W["C1"] * a["C1_np"],
        "C2a": RHO * W["C2a"] * a["G_C2a"],
        "C2b": RHO * W["C2b"] * a["G_C2b"],
        "C3": 0.0,
    }
    assert abs(sum(contrib.values()) - c) < 1e-9, (contrib, c)
    moved_c1 = RULES["band_draft"]["values"][arm]["moved"]["C1"]  # final の band.json に C1 の moved は無い (起案の値、記述)
    per_moved = {
        "C1": a["C1_np"] / moved_c1,
        "C2a": a["G_C2a"] / a["moved"]["C2a"],
        "C2b": a["G_C2b"] / a["moved"]["C2b"],
    }
    # what-if (記述、点として読まない): 中心の式の 1 項ずつを動かしたとき
    whatif = {
        "C2a_gain_0_on_test": c - contrib["C2a"],
        "C2a_and_C2b_gain_0_on_test": c - contrib["C2a"] - contrib["C2b"],
        "rho_1": a["D3_tt"],
        "rho_1_C2_gain_0": W["C1"] * a["C1_np"],
        "rho_1_C1w_0.5_C2w_0.2_each": 0.5 * a["C1_np"] + 0.2 * a["G_C2a"] + 0.2 * a["G_C2b"],
        "sens_min_in_table": min(min(v.values()) for v in a["sens"].values()),
        # 格子の外 (得と損で伝わりが違う): 得の伝わり 0・損の伝わり 1 (考察レビュー B1)
        "gain_tr0_loss_tr1_C1w_0.3": 0.3 * a["C1_np"],
        "gain_tr0_loss_tr1_C1w_0.4": 0.4 * a["C1_np"],
    }
    rec.update(
        {
            "arm": arm,
            "kernel": f"kanekotakafumi/{kernel}",
            "version": 2,
            "ledger_id": lid,
            "baseline_lb": ALPHA_D_LB,
            "delta1": d1,
            "delta1_range_rounding": [round(d1 - 0.001, 4), round(d1 + 0.001, 4)],  # LB と 0.393 の両方が 3 桁の丸め
            "band_delta": [round(lo, 4), round(hi, 4)],
            "band_lb": [round(x, 3) for x in a["band_lb"]],
            "in_band": lo <= d1 <= hi,
            "U3": not (lo <= d1 <= hi),
            "center": round(c, 4),
            "miss_vs_center": round(miss, 4),
            "z_se_only": round(miss / se, 2),
            "z_se_tau": round(miss / math.hypot(se, tau), 2),
            "p_le_obs_se_tau": round(phi(miss / math.hypot(se, tau)), 3),
            # 帯と同じ流儀 (帯 = 中心 ± √((1.96 SE)² + τ²)) の σ = √(SE² + (τ/1.96)²)
            "z_band_style": round(miss / math.hypot(se, tau / 1.96), 2),
            "p_le_obs_band_style": round(phi(miss / math.hypot(se, tau / 1.96)), 3),
            "molecule_equiv_delta1": round(d1 * N, 2),
            "molecule_equiv_miss": round(miss * N, 2),
            "ci95_delta1_lb_noise": [round(d1 - 1.96 * se, 4), round(d1 + 1.96 * se, 4)],
            "dist_to_band_low": round(d1 - lo, 4),
            "dist_to_band_low_mol": round((d1 - lo) * N, 2),
            "desc_vs_v5": {
                "delta": round(rec["lb"] - V5_LB, 4),
                "mol": round((rec["lb"] - V5_LB) * N, 2),
                "P6_center_draft": RULES["predictions"]["P6"],
            },
            "desc_line_m0003_met": d1 > -0.003,
            "decomp": {
                "center_contrib": {k: round(v, 4) for k, v in contrib.items()},
                "layer_G": {"C1_np": round(a["C1_np"], 4), "C2a": round(a["G_C2a"], 4), "C2b": round(a["G_C2b"], 4)},
                "moved_frac": {"C1_draft": round(moved_c1, 3), "C2a": round(a["moved"]["C2a"], 3), "C2b": round(a["moved"]["C2b"], 3)},
                "per_moved_mol_effect": {k: round(v, 3) for k, v in per_moved.items()},
                "test_mols_by_weight_n124": {k: round(v * N, 1) for k, v in W.items()},
                "whatif_center": {k: round(v, 4) for k, v in whatif.items()},
                "note": "LB の層は見えないので what-if は記述 (点として読まない、U3 の (3) と同じ扱い)。C1 の moved は band_draft の値",
            },
        }
    )
    out[arm] = rec

pb = BAND["pair_d_minus_bp"]
pair = round(out["c_rel"]["lb"] - out["bp_allow"]["lb"], 4)
pmiss = pair - pb["center"]
se_tau_p = math.hypot(pb["SE_pair"], pb["tau_pair"])
pair_rec = {
    "lb_d_minus_bp": pair,
    "range_rounding": [round(pair - 0.001, 4), round(pair + 0.001, 4)],
    "band": [round(x, 4) for x in pb["band"]],
    "in_band": pb["band"][0] <= pair <= pb["band"][1],
    "U4": not (pb["band"][0] <= pair <= pb["band"][1]),
    "center": round(pb["center"], 4),
    "miss_vs_center": round(pmiss, 4),
    "z_se_only": round(pmiss / pb["SE_pair"], 2),
    "z_se_tau": round(pmiss / se_tau_p, 2),
    "molecule_equiv": round(pair * N, 2),
    "moved_frac_6lane": pb["moved"],
    "moved_def": "正解の RR が 2 本で違う分子の割合 (C2a・C2b、p125_band.py)。list が違う割合ではない (visible では 12/12 分子で list が違う、webcheck_d W6)",
    # 2 本の LB の相関 (SE と SE_pair から): (SE_b² + SE_d² − SE_pair²) / (2 SE_b SE_d)
    "corr_from_se": round((BAND["arms"]["bp_allow"]["SE"] ** 2 + BAND["arms"]["c_rel"]["SE"] ** 2 - pb["SE_pair"] ** 2)
                          / (2 * BAND["arms"]["bp_allow"]["SE"] * BAND["arms"]["c_rel"]["SE"]), 3),
    "tau_add_w7": 0.0,
    "direction_note": "U4 の向きの読み (δ 上 = np 型 C1 の側) は帯の外のときだけ (rules.json unexpected.U4)。帯の内なので向きは言わない",
}
for arm in out:
    out[arm]["pair"] = pair_rec
    out[arm]["U1"] = False  # 2 本とも COMPLETE (採点エラーなし)
    out[arm]["U2"] = False  # p125-web-check で W0〜W7 全通過
    out[arm]["verdict"] = "adopted-info" if not out[arm]["U1"] and not out[arm]["U2"] else "info"
    lid = out[arm]["ledger_id"]
    d = ROOT / "experiments/evidence" / lid
    d.mkdir(parents=True, exist_ok=True)
    (d / "lb.json").write_text(json.dumps(out[arm], ensure_ascii=False, indent=1) + "\n")
    print(lid, json.dumps({k: out[arm][k] for k in ("lb", "delta1", "band_delta", "in_band", "miss_vs_center", "z_se_only", "z_se_tau", "molecule_equiv_delta1")}, ensure_ascii=False))
print("pair", json.dumps(pair_rec, ensure_ascii=False))
for arm in out:
    print(arm, json.dumps(out[arm]["decomp"], ensure_ascii=False))
