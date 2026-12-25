"""PROP-092 の LB (submission-p092-lb) の読み: 算術と記録の突き合わせだけ (新しい推論はしない)。

出力: experiments/evidence/p092-lb/lb_read.json
  1. Δ1 と丸めの区間、public 400 分子での正味の RR (分子ぶん)
  2. 登録した予測 (submission-p092-rule) からの距離 (SE だけ / τ 込み)
  3. 外れの要因を「対象の分子の量」×「1 分子あたりの影響」で: 観測の Δ1 を出すのに要る 1 分子あたりの損
     (pool 内 / pool 外の側ごと、動く率は probe の実測)
  4. probe (p092-prep) の MB116 の動いた 9 分子と E180 の list の動く率
  5. commit (可視 12) の最終 list の p086 との違い — 配線の確認だけ (可視 test は train の抜粋で統計に使わない)
  6. PCL の差し替えの交絡の検査: commit の log の [p084] PCL 行 + cell 12 の assert が mode で分岐しないこと
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

MAIN = Path("/path/to/enveda")
DP = (ROOT / "data/processed").resolve()
OUT = ROOT / "experiments/evidence/p092-lb"


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r: dict = {}

    # 1. LB
    lb_csv = (DP / "p092/lb/lb_57456420.csv").read_text().strip().splitlines()[-1].split(",")
    lb = float(lb_csv[5])
    assert lb == 0.443, lb_csv
    base = 0.456
    d1 = round(lb - base, 3)
    n_pub = 400
    r["lb"] = {"ref": 57456420, "lb": lb, "base_lb": base, "delta1": d1,
               "delta1_rounding_interval": [round(d1 - 0.001, 3), round(d1 + 0.001, 3)],
               "net_rr_public400": round(d1 * n_pub, 1),
               "reading": "損あり (Δ1 ≤ −0.010、submission-p092-rule の LB の前の線)"}

    # 2. 予測からの距離
    tau, sb = 0.01, 0.0015
    dist = {}
    for tag, c, se in [("move_7.8pct", -0.0007, 0.0030), ("move_14pct", -0.0012, 0.0041)]:
        s_se = math.hypot(se, sb)
        s_tau = math.sqrt(se ** 2 + tau ** 2 + sb ** 2)
        dist[tag] = {"center": c, "z_se_only": round((d1 - c) / s_se, 2), "z_tau": round((d1 - c) / s_tau, 2),
                     "p_le_obs_se_only": round(phi((d1 + 0.0005 - c) / s_se), 4),
                     "p_le_obs_tau": round(phi((d1 + 0.0005 - c) / s_tau), 3),
                     "in_band95": abs(d1 - c) <= 1.96 * s_tau}
    r["distance_from_forecast"] = dist

    # 4. probe の動き (p092-prep の per-molecule)
    d = pd.read_parquet(DP / "p092/probe/probe_per_molecule.parquet")
    b = d[d.arm == "base"].set_index(["panel", "mid"])
    a = d[d.arm == "ab"].set_index(["panel", "mid"])
    x = b[["rank", "rr"]].join(a[["rank", "rr", "top1_same", "j25"]], rsuffix="_ab")
    assert len(x) == 516 and x.rr_ab.notna().all()
    x["drr"] = x.rr_ab - x.rr
    m, e = x.loc["mb116"], x.loc["e180_400"]
    mv = m[m.drr != 0]
    r["probe"] = {
        "mb116": {"n": len(m), "moved_truth_rank": len(mv), "drr_sum": round(mv.drr.sum(), 3),
                  "drr_per_moved": round(mv.drr.mean(), 4),
                  "moved": [{"base_rank": int(t.rank), "ab_rank": int(t.rank_ab), "drr": round(t.drr, 3)}
                            for t in mv.itertuples()],
                  "top1_changed": round(1 - m.top1_same.mean(), 4), "top25_changed": round((m.j25 < 1).mean(), 4)},
        "e180_400": {"n": len(e), "top1_changed": round(1 - e.top1_same.mean(), 4),
                     "top25_changed": round((e.j25 < 1).mean(), 4), "j25_median": round(e.j25.median(), 3),
                     "truth_in_pool": int((e["rank"].notna() & (e["rank"] <= 60)).sum())},
    }

    # 3. 量 × 1 分子あたりの影響: 観測の Δ1 を 1 つの側だけで出すのに要る 1 分子あたりの最終 ΔRR
    f_in = 0.65
    eff_fc = round(0.3 * mv.drr.mean(), 4)  # 予測で置いた 1 分子あたり (伝わり 0.3 × engine 1 単独)
    rows = []
    for side, q, rates in [("pool_in", f_in, {"mb116_type_truth_moved_7.8pct": len(mv) / len(m),
                                               "e180_type_top1_14pct": 1 - e.top1_same.mean()}),
                           ("pool_out", 1 - f_in, {"e180_top1_14pct": 1 - e.top1_same.mean(),
                                                   "e180_top25_84.5pct": (e.j25 < 1).mean()})]:
        for rt, rate in rates.items():
            n_mv = n_pub * q * rate
            rows.append({"side": side, "f": q, "rate": rt, "moved_mol_public": round(n_mv, 1),
                         "need_final_drr_per_moved": round(d1 / (q * rate), 4),
                         "need_vs_forecast_effect": round((d1 / (q * rate)) / eff_fc, 1) if side == "pool_in" else None})
    r["quantity_x_effect"] = {"forecast_effect_per_moved": eff_fc,
                              "forecast_effect_note": "伝わり 0.3 × MB116 の engine 1 単独の動いた分子あたり −0.045",
                              "forecast_pool_out_effect": 0.0, "rows": rows,
                              "ref_effect": {"top1_to_2": -0.5, "mb116_e1only_per_moved": round(mv.drr.mean(), 4)}}

    # 5. commit (可視 12) の最終 list の違い — 配線の確認だけ
    def load(p):
        s = pd.read_csv(p)
        return {mid: [metric_key(t) for t in str(smi).split(";")] for mid, smi in zip(s.molecule_id, s.smiles)}
    s86 = load(MAIN / "data/processed/p086/web_v2/submission.csv")
    s92 = load(DP / "p092/web_v2/submission.csv")
    lg92 = (DP / "p092/web_v2/kernel_log.txt").read_text()
    lg86 = (MAIN / "data/processed/p086/web_v2/kernel_log.txt").read_text()
    te_ids = sorted(set(s86) & set(s92))
    diff1 = [mid for mid in te_ids if s86[mid][:1] != s92[mid][:1]]
    diff25 = [mid for mid in te_ids if set(s86[mid][:25]) != set(s92[mid][:25])]
    ice86 = re.findall(r"ICE_UNION: engine candidates added to ICE input: (\d+)", lg86)
    ice92 = re.findall(r"ICE_UNION: engine candidates added to ICE input: (\d+)", lg92)
    r["commit_visible12_wiring_only"] = {
        "rows": len(te_ids), "final_top1_diff_rows": len(diff1), "final_top25_set_diff_rows": len(diff25),
        "ice_union_engine_cands": {"p086": ice86, "p092": ice92},
        "note": "可視 test は train の抜粋 (sample 400 行のうち te 12)。違いの数は配線の確認だけで統計に使わない"}

    # 6. PCL の差し替え
    pcl = json.loads(re.search(r"^\[p084\] PCL (\{.*\})$", lg92, re.M).group(1))
    assert pcl["pcl_private_copy"] is True and all(pcl["pcl_sha_ok"].values()) and pcl["pcnew_counted"] == 356820
    assert "[p084] PCL_OK []" in lg92
    nb = json.loads((MAIN / "data/processed/kaggle_push/casmi26-p092-src/casmi26-p092.ipynb").read_text())
    c12 = "".join(nb["cells"][12]["source"])
    assert "assert not _bad84, _bad84" in c12 and "IS_RERUN" in c12
    # assert の行は mode (IS_RERUN) の if の下に無い (行頭から始まる)
    assert re.search(r"^assert not _bad84, _bad84$", c12, re.M)
    c10 = "".join(nb["cells"][10]["source"])
    pcl_files = sorted(set(re.findall(r'"(pubchemlite_[a-z]+\.(?:npy|pkl))"', c10)))
    r["pcl_confound"] = {
        "commit_log": {k: pcl[k] for k in ("pcl_fp_paths", "pcl_private_copy", "pcl_sha_ok", "pcnew_counted",
                                             "pcnew_log", "pool_log")},
        "p086_commit_pool_log_same": re.search(r"pool ([0-9,]+) structures", lg86).group(1) == pcl["pool_log"],
        "assert_unconditional_on_mode": True,
        "engine2_reads_files": pcl_files,
        "reading": "engine 2 が読む PCL のファイルは sha256 を assert した 3 本だけ。cell 12 の assert は mode で分岐せず、"
                   "hidden で違えば submission.csv を消して落ちる → 採点された = hidden でも 3 本が公開版と同じ byte"}
    assert pcl_files == sorted(pcl["pcl_sha_ok"]), pcl_files

    (OUT / "lb_read.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__" and "--shift" not in sys.argv and "--review1" not in sys.argv:
    main()


def shift_check() -> dict:
    """D7 の値の水準のずれ: ab の代わりの値が本線 (ABD) の値から分子の中でどれだけ平行にずれるか (記述)。
    ranker は値の閾値で分けるので、順 (Spearman 0.985) が同じでも水準がずれれば点が動く (学び直しで戻る側の損)。"""
    import glob
    import os
    import pickle

    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    import p092_probe as PB
    PB.np = np
    out = {}
    acc = {f: {"shift_over_sd": [], "abs_med_abd": [], "abs_med_ab": []} for f in PB.D7}
    files = sorted(glob.glob(os.path.join(PB.OUT, "*", "c*of*.pkl")))
    assert files, PB.OUT
    for f_ in files:
        d = pickle.load(open(f_, "rb"))
        cols = d["meta"]["cols"]
        pos = {c: i for i, c in enumerate(cols)}
        for _m, r in d["rec"].items():
            M = r["M"]
            if len(M) < 5:
                continue
            X = PB.fill(M, cols, "ab", None)
            for f in PB.D7:
                a, b = M[:, pos[f]], X[:, pos[f]]
                sd = np.std(a)
                if sd > 0:
                    acc[f]["shift_over_sd"].append(float(np.mean(b - a) / sd))
                acc[f]["abs_med_abd"].append(float(np.median(a)))
                acc[f]["abs_med_ab"].append(float(np.median(b)))
    for f, v in acc.items():
        s = np.asarray(v["shift_over_sd"])
        out[f] = {"n_mol": len(s), "shift_over_sd_median": round(float(np.median(s)), 3),
                  "shift_over_sd_q10_q90": [round(float(np.quantile(s, q)), 3) for q in (0.1, 0.9)],
                  "mol_median_abd": round(float(np.median(v["abs_med_abd"])), 3),
                  "mol_median_ab": round(float(np.median(v["abs_med_ab"])), 3)}
    return out


if __name__ == "__main__" and "--shift" in sys.argv:
    res = shift_check()
    p = OUT / "lb_read.json"
    r = json.loads(p.read_text())
    r["d7_level_shift_ab_vs_abd"] = res
    p.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(res, ensure_ascii=False, indent=1))


def review1() -> dict:
    """考察レビュー 1 巡目の反映 (算術だけ): 分子ごとの SD の幅での z・母集団の損の帯・pool 内の得/損の分解・E180 再生の線。"""
    d1, sb = -0.013, 0.0015
    out: dict = {}
    # 2. z を分子ごとの SD の幅で (pool 外を含む SD は未知 → 0.08-0.15)
    out["z_by_sd"] = {}
    for sd in (0.06, 0.08, 0.10, 0.12, 0.15):
        se = sd / math.sqrt(400)
        s = math.hypot(se, sb)
        out["z_by_sd"][f"sd{sd}"] = {c: {"z": round((d1 - cv) / s, 2), "p_le": round(phi((d1 + 0.0005 - cv) / s), 4)}
                                    for c, cv in (("c7.8", -0.0007), ("c14", -0.0012))}
    # 1. 母集団の損の帯: (a) 分子ごとの SD 0.08-0.15 の SE (+σ_base) (b) 過去の LB の対の public → private SE 0.006-0.015
    out["population_band95"] = {}
    for tag, se in [("sd0.08", 0.08 / 20), ("sd0.12", 0.12 / 20), ("sd0.15", 0.15 / 20),
                    ("pub_priv0.006", 0.006), ("pub_priv0.015", 0.015)]:
        s = math.hypot(se, sb) if tag.startswith("sd") else se
        out["population_band95"][tag] = [round(d1 - 1.96 * s, 3), round(d1 + 1.96 * s, 3)]
    # 3. pool 内: MB116 の動いた 9 分子の得と損
    d = pd.read_parquet(DP / "p092/probe/probe_per_molecule.parquet")
    b = d[d.arm == "base"].set_index(["panel", "mid"]).rr
    a = d[d.arm == "ab"].set_index(["panel", "mid"]).rr.reindex(b.index)
    dd = (a - b).xs("mb116", level=0)
    up, dn = dd[dd > 0], dd[dd < 0]
    n_mv = len(up) + len(dn)
    ci_lo = -0.017805585817439268  # p092-prep の MB116 ab の ΔMRR の CI 下端
    out["pool_in_gain_loss_mb116"] = {
        "n": len(dd), "moved": n_mv, "up": len(up), "down": len(dn),
        "gain_sum": round(up.sum(), 3), "loss_sum": round(dn.sum(), 3),
        "gain_per_moved": round(up.sum() / n_mv, 4), "loss_per_moved": round(dn.sum() / n_mv, 4),
        "net_per_moved": round(dd.sum() / n_mv, 4),
        "ci_lo_per_moved": round(ci_lo * len(dd) / n_mv, 4),
        "ci_lo_per_moved_x_transfer": {str(t): round(ci_lo * len(dd) / n_mv * t, 4) for t in (0.1, 0.3, 0.6, 1.0)},
        "need_per_moved": {"rate7.8": round(d1 / (0.65 * n_mv / len(dd)), 4), "rate14": round(d1 / (0.65 * 0.14), 4)},
        "loss_only_x_transfer_rate14": {str(t): round(0.65 * 0.14 * dn.sum() / n_mv * t, 4) for t in (0.3, 0.6, 1.0)},
    }
    # 5. E180 の全段の再生の線
    out["e180_replay_lines"] = {
        "pred_all_pool_out": round(d1 / 0.35, 4), "pred_half_pool_out": round(d1 / 0.35 / 2, 4),
        "mde80_by_sd": {f"sd{sd}": round(2.8 * sd / 20, 4) for sd in (0.08, 0.10, 0.12, 0.15)}}
    # 10. 伝わり 0.3 が pool の薄まりを含む場合 (二重掛け) の中心
    out["transfer_double_count_center"] = {"c7.8": round(-0.0007 / 0.65, 4), "c14": round(-0.0012 / 0.65, 4)}
    return out


if __name__ == "__main__" and "--review1" in sys.argv:
    res = review1()
    p = OUT / "lb_read.json"
    r = json.loads(p.read_text())
    r["review1"] = res
    p.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(res, ensure_ascii=False, indent=1))
