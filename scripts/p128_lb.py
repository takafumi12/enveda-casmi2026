"""PROP-128: LB 2 本 (δ = casmi26-p128d-src v2 ref 57986422・δ+守り = casmi26-p128g-src v2 ref 58000884) を事前の帯と照らす。

読みは LB の前に固定した物だけを使う (submission-p128-band = experiments/evidence/p128-smoke/band.json の reading):
- 予期せぬ = hidden の失敗 / smoke・R4 の不一致 / LB − 0.393 が band_vs_alpha_d.<腕>.delta の外 / 2 本の差が pair_g_minus_d.delta の外
- 記述 (線でない): 対 v5・対 β′・対 PROP-127 の帯 (LB_127 は 11-05 に着いた 0.362 を式に入れる)、中心からの外れ・z・分子換算、
  C の系列の外れの並び (台帳の値)、中心の層の項と what-if、hidden の経過時間の窓 (提出の時刻と poll の log)

新しい計算はしない (band.json・LB の 2 行・poll の log・台帳の他 PROP の LB の値だけ)。
出力: experiments/evidence/submission-p128d-lb/lb.json・submission-p128g-lb/lb.json (集計の数字だけ、分子 id なし)
"""
import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT / "data").resolve()
BAND = json.loads((ROOT / "experiments/evidence/p128-smoke/band.json").read_text())
LB_CSV = {"d": DATA / "processed/p128/lb/d/lb_57986422.csv", "g": DATA / "processed/p128/lb/g/lb_58000884.csv"}
REF = {"d": "57986422", "g": "58000884"}
POLL = {"d": DATA / "processed/p128/logs/lb_d.log", "g": DATA / "processed/p128/logs/lb_g.log"}

ALPHA_D_LB = 0.393  # submission-p121-lb
V5_LB = 0.399  # submission-p112-lb
BP_LB = 0.366  # submission-p125b-lb
CREL_LB = 0.375  # submission-p125d-lb
P127_LB = 0.362  # submission-p127-lb (11-05 04:26 JST、帯の登録の後に着いた)
# 台帳 (main) の metric.miss_vs_center (各 PROP の事前の中心からの外れ)。同じ型の帯 (対 α_d または対 v5、ρ × D3_tt)
PRIOR_MISS = {
    "submission-p112-lb": -0.007,
    "submission-p121-lb": -0.0115,
    "submission-p125b-lb": -0.0345,
    "submission-p125d-lb": -0.0272,
    "submission-p127-lb": -0.0407,
}
C_SERIES = ("submission-p125b-lb", "submission-p125d-lb", "submission-p127-lb")  # C の段を通した NB
N = BAND["fixed"]["n_lb"]
RHO = BAND["fixed"]["rho"]
W = BAND["fixed"]["w"]


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def read_lb(arm):
    rows = list(csv.reader(LB_CSV[arm].open()))
    assert len(rows) == 1, rows
    r = rows[0]
    assert r[0] == REF[arm] and r[4] == "SubmissionStatus.COMPLETE", r
    assert "PROP-128" in r[3], r
    lb = float(r[5])
    assert 0.0 < lb < 1.0, lb
    return {"ref": r[0], "date_utc": r[2], "description": r[3], "status": r[4], "lb": lb}


def elapsed(arm, date_utc):
    """提出 (UTC) から COMPLETE を見た poll まで (JST の時刻だけの log)。hidden の実行時間の上界 (待ち行列込み)"""
    sub = datetime.strptime(date_utc[:19], "%Y-%m-%d %H:%M:%S") + timedelta(hours=9)
    lines = [ln for ln in POLL[arm].read_text().splitlines() if ln[:2].isdigit() and REF[arm] in ln]
    k = next(i for i, ln in enumerate(lines) if "COMPLETE" in ln)
    assert k >= 1 and "PENDING" in lines[k - 1], lines[k - 1:k + 1]

    def t(ln, base):
        hh, mm, ss = map(int, ln[:8].split(":"))
        x = base.replace(hour=hh, minute=mm, second=ss, microsecond=0)
        while x < base:
            x += timedelta(days=1)
        return x

    first = t(lines[0], sub - timedelta(minutes=1))
    last_pending = t(lines[k - 1], first)
    complete = t(lines[k], last_pending)
    return {
        "submitted_jst": sub.isoformat(),
        "last_pending_jst": last_pending.isoformat(),
        "complete_seen_jst": complete.isoformat(),
        "elapsed_h": [round((last_pending - sub).total_seconds() / 3600, 2), round((complete - sub).total_seconds() / 3600, 2)],
        "note": "提出から COMPLETE までの窓 (poll 15 分)。待ち行列と採点を含むので hidden の実行時間の上界",
    }


def band_read(obs_delta, b, prefix=""):
    lo, hi = b["delta"]
    c, se, tau = b["center"], b["se"], b["tau"]
    miss = obs_delta - c
    rng = [round(obs_delta - 0.001, 4), round(obs_delta + 0.001, 4)]
    return {
        f"{prefix}delta": round(obs_delta, 4),
        f"{prefix}range_rounding": rng,
        f"{prefix}band_delta": [round(lo, 4), round(hi, 4)],
        f"{prefix}in_band": lo <= obs_delta <= hi,
        f"{prefix}in_band_all_rounding": lo <= rng[0] and rng[1] <= hi,
        f"{prefix}center": round(c, 4),
        f"{prefix}miss_vs_center": round(miss, 4),
        f"{prefix}miss_mol": round(miss * N, 2),
        f"{prefix}dist_to_band_low": round(obs_delta - lo, 4),
        f"{prefix}dist_to_band_low_mol": round((obs_delta - lo) * N, 2),
        f"{prefix}z_se_only": round(miss / se, 2),
        f"{prefix}z_se_tau": round(miss / math.hypot(se, tau), 2),
        f"{prefix}z_band_style": round(miss / math.hypot(se, tau / 1.96), 2),
        f"{prefix}p_le_obs_band_style": round(phi(miss / math.hypot(se, tau / 1.96)), 3),
        f"{prefix}se": round(se, 4),
        f"{prefix}tau": round(tau, 4),
    }


rec = {a: read_lb(a) for a in ("d", "g")}
tim = {a: elapsed(a, rec[a]["date_utc"]) for a in ("d", "g")}
out = {}
for a in ("d", "g"):
    lb = rec[a]["lb"]
    main = band_read(round(lb - ALPHA_D_LB, 4), BAND["band_vs_alpha_d"][a])
    v5 = band_read(round(lb - V5_LB, 4), BAND["desc_vs_v5"][a])
    bp = band_read(round(lb - BP_LB, 4), BAND["desc_vs_beta_prime"][a])
    p127 = band_read(round(lb - P127_LB, 4), BAND["desc_vs_p127"][a])
    # 層ごとの中心への寄与 (ρ × w × 層の Δ)、C3 は 0
    L = BAND["sens"][a]["layer_delta"]
    contrib = {"C1": RHO * W["C1"] * L["C1_np"], "C2a": RHO * W["C2a"] * L["C2a"], "C2b": RHO * W["C2b"] * L["C2b"]}
    assert abs(sum(contrib.values()) - BAND["band_vs_alpha_d"][a]["center"]) < 1e-6, (a, contrib)
    grid = BAND["sens"][a]["grid"]
    se = BAND["band_vs_alpha_d"][a]["se"]
    d1 = main["delta"]
    whatif = {
        "C2a_gain_0_on_test": sum(contrib.values()) - contrib["C2a"],
        "C2a_and_C2b_gain_0_on_test": contrib["C1"],
        "gain_tr0_loss_tr1_C1w_0.2": 0.2 * L["C1_np"],
        "gain_tr0_loss_tr1_C1w_0.3": 0.3 * L["C1_np"],
        "c2a_excluded_center": BAND["sens"][a]["x2a"],
        # 事後 (記述だけ): C の系列 3 本の外れの平均を共通のずれとして中心から引く
        "posthoc_center_minus_c_series_mean_miss": BAND["band_vs_alpha_d"][a]["center"]
        + sum(PRIOR_MISS[k] for k in C_SERIES) / len(C_SERIES),
    }
    out[a] = {
        **rec[a],
        "arm": BAND["arms"][a],
        "kernel": f"kanekotakafumi/casmi26-p128{a}-src",
        "version": 2,
        "ledger_id": f"submission-p128{a}-lb",
        "baseline_lb": ALPHA_D_LB,
        "delta1": d1,
        "band_lb": [round(x, 3) for x in BAND["band_vs_alpha_d"][a]["lb"]],
        "lb_center": round(BAND["band_vs_alpha_d"][a]["lb_center"], 4),
        **{k: v for k, v in main.items() if k not in ("delta",)},
        "U1": False,  # COMPLETE (hidden 完走、採点エラーなし)
        "U2": False,  # R4 の配線は全通過 (p128-web-check / -g)、T は線の外 (規約の線、ユーザー決定 (c))
        "U3": not main["in_band"],
        "U5": "判定できない (hidden の出力は外から見えない)",
        "hidden_complete": True,
        "hidden_elapsed": tim[a],
        "forecast": {"delta_lb": round(BAND["band_vs_alpha_d"][a]["center"], 4), "source": "calc",
                     "note": "submission-p128-band の中心 (ρ 0.35 × D3_tt)"},
        "molecule_equiv_delta1": round(d1 * N, 2),
        "ci95_delta1_lb_noise": [round(d1 - 1.96 * se, 4), round(d1 + 1.96 * se, 4)],
        "desc_vs_v5": {"lb_ref": V5_LB, **v5, "band_lb": [round(x, 3) for x in BAND["desc_vs_v5"][a]["lb"]]},
        "desc_vs_beta_prime": {"lb_ref": BP_LB, **bp, "band_lb": [round(x, 3) for x in BAND["desc_vs_beta_prime"][a]["lb"]]},
        "desc_vs_p127": {"lb_ref": P127_LB, **p127,
                         "band_lb": [round(P127_LB + x, 3) for x in BAND["desc_vs_p127"][a]["delta"]],
                         "center_direct": round(BAND["desc_vs_p127"][a]["center_direct"], 4),
                         "note": "LB の前に式 (LB_127 + 中心 ± 幅) で登録 (f70e4c02)、LB_127 は後から着いた値を入れただけ"},
        "decomp": {
            "center_contrib": {k: round(v, 4) for k, v in contrib.items()},
            "center_contrib_mol": {k: round(v * N, 2) for k, v in contrib.items()},
            "layer_delta": {k: round(v, 4) for k, v in L.items()},
            "c2a_share_of_raw": round(BAND["sens"][a]["c2a_share_of_raw"], 3),
            "moved_frac": {k: round(v, 3) for k, v in BAND["band_vs_alpha_d"][a]["moved_frac"].items()},
        },
        "sensitivity": {
            "grid_min": round(min(grid.values()), 5),
            "grid_all_above_obs": all(v > d1 for v in grid.values()),
            "n_grid": len(grid),
            "n_within_lb_noise_1.96se": sum(v - 1.96 * se <= d1 for v in grid.values()),
            "within_lb_noise_1.96se": sorted(k for k, v in grid.items() if v - 1.96 * se <= d1),
            "whatif_center": {k: round(v, 4) for k, v in whatif.items()},
            "whatif_miss": {k: round(d1 - v, 4) for k, v in whatif.items()},
            "whatif_z_lb_noise": {k: round((d1 - v) / se, 2) for k, v in whatif.items()},
            "note": "LB の層は見えないので面として示し点として読まない。posthoc_* は LB の後に置いた事後の what-if (線でない)",
        },
        "verdict": "adopted-info",
    }

# --- 2 本の差 (g − d) ---
pg = BAND["pair_g_minus_d"]
diff = round(rec["g"]["lb"] - rec["d"]["lb"], 4)
pair = band_read(diff, pg)
pair["range_rounding"] = [round(diff - 0.001, 4), round(diff + 0.001, 4)]
pair["mol"] = round(diff * N, 2)
pair["z_vs_zero_se_tau"] = round(diff / math.hypot(pg["se"], pg["tau"]), 2)
pair["note"] = "同じ上流 (R4 の pair: ctab の s̄ 差 0・off の list 一致 1.0)、差は守りの 1 段だけ。守りの採否には使わない (論点 9)"
out["g"]["pair_g_minus_d"] = pair

# --- C の系列の外れの並び (記述、同じ印を何度も数えない) ---
series = dict(PRIOR_MISS)
series["submission-p128d-lb"] = out["d"]["miss_vs_center"]
series["submission-p128g-lb"] = out["g"]["miss_vs_center"]
c_all = [series[k] for k in C_SERIES + ("submission-p128d-lb", "submission-p128g-lb")]
out["g"]["miss_series"] = {
    "miss_vs_center": series,
    "c_series_5": {"n": 5, "n_negative": sum(x < 0 for x in c_all), "mean": round(sum(c_all) / 5, 4),
                   "min": round(min(c_all), 4), "max": round(max(c_all), 4), "mean_mol": round(sum(c_all) / 5 * N, 2)},
    "within_c_pair_misses": {
        "d_vs_p127": out["d"]["desc_vs_p127"]["miss_vs_center"],
        "g_vs_p127": out["g"]["desc_vs_p127"]["miss_vs_center"],
        "g_minus_d": pair["miss_vs_center"],
        "d_vs_beta_prime": out["d"]["desc_vs_beta_prime"]["miss_vs_center"],
        "g_vs_beta_prime": out["g"]["desc_vs_beta_prime"]["miss_vs_center"],
    },
    "note": "C の段を通した NB 5 本 (β′・C_rel・β″_abs+守り・δ・δ+守り) は同じ NB の土台・同じ A・同じ 124 分子で強く相関 (PROP-127 で ≈ 0.86) = ≈ 1 回の引き。本数で校正の根拠にしない",
}
# 比べの時間 (PROP-125・127 の poll の log、同じ作り)
cmp_t = {}
for pid, f, sub_utc in (("p125b", "p125/logs/lb_b.log", "2026-11-04 01:37:10"), ("p125d", "p125/logs/lb_d.log", "2026-11-04 01:38:40"),
                        ("p127", "p127/logs/lb.log", "2026-11-04 12:40:43")):
    POLL[pid] = DATA / "processed" / f
    ln = [x for x in POLL[pid].read_text().splitlines() if x[:2].isdigit() and "COMPLETE" in x][0]
    REF[pid] = ln.split(" ", 1)[1].split(",", 1)[0]
    cmp_t[pid] = elapsed(pid, sub_utc)["elapsed_h"]
out["g"]["hidden_elapsed_compare"] = {"p128d": tim["d"]["elapsed_h"], "p128g": tim["g"]["elapsed_h"], **cmp_t,
                                      "w4_forecast_h": {"p128d": 8.891, "p128g": 8.757},
                                      "note": "窓 = [最後の PENDING, COMPLETE を見た時刻] − 提出。待ち行列を含む上界。W4 は jnp_c1 型の最大の見込み"}

for a in ("d", "g"):
    d = ROOT / f"experiments/evidence/submission-p128{a}-lb"
    d.mkdir(parents=True, exist_ok=True)
    (d / "lb.json").write_text(json.dumps(out[a], ensure_ascii=False, indent=1) + "\n")
    o = out[a]
    print(a, json.dumps({k: o[k] for k in ("lb", "delta1", "band_delta", "in_band", "in_band_all_rounding", "U3", "center",
                                           "miss_vs_center", "miss_mol", "dist_to_band_low_mol", "z_se_tau", "z_band_style",
                                           "p_le_obs_band_style", "molecule_equiv_delta1")}, ensure_ascii=False))
    for k in ("desc_vs_v5", "desc_vs_beta_prime", "desc_vs_p127"):
        print("  ", k, json.dumps({x: o[k][x] for x in ("delta", "band_lb", "in_band", "center", "miss_vs_center", "z_se_tau")}, ensure_ascii=False))
    print("  decomp", json.dumps(o["decomp"], ensure_ascii=False))
    s = o["sensitivity"]
    print("  sens", s["grid_min"], s["grid_all_above_obs"], s["n_within_lb_noise_1.96se"], json.dumps(s["whatif_center"]), json.dumps(s["whatif_z_lb_noise"]))
    print("  time", o["hidden_elapsed"]["elapsed_h"])
print("pair", json.dumps(pair, ensure_ascii=False))
print("series", json.dumps(out["g"]["miss_series"], ensure_ascii=False))
print("time_cmp", json.dumps(out["g"]["hidden_elapsed_compare"], ensure_ascii=False))
