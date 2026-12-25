"""PROP-112 §7.1・§7.2・§6.7 の LB の読み (考察レビュー 1 巡目 B1〜B3 の反映)。.venv / python3 (stdlib のみ)。

(1) 中心の分解 (B1): p112_lbrule.py の center_recomputed_desc と同じ 1 つの式
      中心 = 0.7 × (f1 × 0.028 × 0.85 + (1 − f1) × h)、h = 段 1 の 9c′ の E180 400 + rest1172 の Δpost の平均
    仮説ごとにその中心を置き、Δ1 との z を SE (0.0071、雑音込み) で並べる。損の側は LB が許す h の 95% 範囲。
(2) 事後の平均 (B3): 事前 N(中心 0.003, σ) × LB N(Δ1, SE)。σ は τ 0.0055 を SD とみなす / 95% 半幅とみなす の 2 通り。
(3) 予報の外れの記述 (B2、判定には使わない)。行の採り方を先に固定:
    - ledger の id が submission-*-lb で、forecast.delta_lb があり、actual は metric.actual.delta_lb、無ければ metric.delta_lb
    - 日付の切りなし (全期間)。変種: (a) 全部 (b) 本 LB を除く (c) b から p103 を除く (memory small-panel-component-choice-invisible-on-lb
      で「対の取り違えで数えない」) (d) δ の engine 1 を替えた版の行だけ (DELTA_IDS)
    - 平均・中央・10% 刈り込み平均・符号の数・外れの大きい 5 行の寄与。26 件は同じ public 124 分子を共有し独立でない
出力: experiments/evidence/submission-p112-lb/read.json と forecast_calib.json (後者は (3) の表、一次稿の物を置き換え)
"""
from __future__ import annotations

import json
from math import erf, exp, sqrt
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "experiments/evidence"
OUT = EV / "submission-p112-lb"
se_j = json.loads((EV / "submission-p112-rule/se.json").read_text())

D1 = -0.004            # LB 0.399 − δ′ v4 0.403 (表示 3 桁)
SE = se_j["se"]
TAU = se_j["tau"]
CENTER_REG = se_j["center"]
H = se_j["harm_E180_rest"]["mean"]   # 段 1 の実測の害 (1 分子あたり)
G1 = 0.028 * 0.85                    # class 1 の 1 分子あたりの得 (p112_lbrule と同じ置き値)
DISC = 0.7
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def center(f1=0.2, g=G1, h=H):
    return DISC * (f1 * g + (1 - f1) * h)


c0 = center()
assert abs(c0 - se_j["center_recomputed_desc"]["center"]) < 1e-9, "p112_lbrule の式と一致しない"

hyp = {}
for name, c in [("登録の中心 (+0.003)", CENTER_REG), ("段 1 で計算し直した中心", c0),
                ("得の項 0 (f1 → 0 か 1 分子の得が test で 0)", center(g=0.0)),
                ("f1 0.1", center(f1=0.1)), ("f1 0.3", center(f1=0.3))]:
    z = (D1 - c) / SE
    hyp[name] = {"center": round(c, 5), "z": round(z, 2), "lik_rel": None, "_z": z}
z0 = hyp["段 1 で計算し直した中心"]["_z"]
for v in hyp.values():
    v["lik_rel_vs_recomputed"] = round(exp(-0.5 * (v["_z"] ** 2 - z0 ** 2)), 2)
    del v["_z"], v["lik_rel"]

# 損の側: Δ1 ± 1.96 SE を満たす h (f1 0.2・得は置き値のまま)
lo, hi = D1 - 1.96 * SE, D1 + 1.96 * SE
h_rng = [(x / DISC - 0.2 * G1) / 0.8 for x in (lo, hi)]
harm = {"h_measured": round(H, 5), "h_95_allowed_by_lb": [round(h_rng[0], 4), round(h_rng[1], 4)],
        "h_point_to_hit_d1": round((D1 / DISC - 0.2 * G1) / 0.8, 4),
        "reading": "LB が許す h の範囲は実測の害を広く含み、LB は 1 分子あたりの害について情報を持たない"}

post = {}
for lab, sig in [("tau_as_sd", TAU), ("tau_as_95half", TAU / 1.96)]:
    w = sig ** 2 / (sig ** 2 + SE ** 2)
    m = CENTER_REG + w * (D1 - CENTER_REG)
    sd = sqrt(1 / (1 / sig ** 2 + 1 / SE ** 2))
    post[lab] = {"weight_on_lb": round(w, 3), "mean": round(m, 4), "sd": round(sd, 4), "p_gt0": round(1 - Phi(-m / sd), 3)}

# (3) 予報の外れ
DELTA_IDS = {"submission-p102-probe-lb", "submission-p102-lb", "submission-p104c-lb", "submission-p112-lb"}
rows = []
for l in (ROOT / "experiments/ledger.jsonl").read_text().splitlines():
    r = json.loads(l)
    if not (r["id"].startswith("submission-") and r["id"].endswith("-lb")):
        continue
    m = r.get("metric", {})
    f, a = m.get("forecast"), m.get("actual")
    fv = f.get("delta_lb") if isinstance(f, dict) else None
    av = a.get("delta_lb") if isinstance(a, dict) else None
    if av is None:
        av = m.get("delta_lb")
    if fv is None or av is None:
        continue
    rows.append({"id": r["id"], "date": r["date"], "forecast": fv, "actual": av, "miss": round(av - fv, 4)})


def summ(sel):
    v = sorted(x["miss"] for x in sel)
    k = int(len(v) * 0.1)
    tr = v[k:len(v) - k] if k else v
    tot = sum(v)
    big = sorted(sel, key=lambda x: x["miss"])[:5]
    return {"n": len(v), "mean": round(mean(v), 4), "median": round(median(v), 4), "trim10_mean": round(mean(tr), 4),
            "neg": sum(x < 0 for x in v), "zero": sum(x == 0 for x in v), "pos": sum(x > 0 for x in v),
            "share_of_sum_by_5_largest_neg": round(sum(x["miss"] for x in big) / tot, 2) if tot else None,
            "5_largest_neg": [x["id"] for x in big]}


variants = {"a_all": rows,
            "b_excl_self": [x for x in rows if x["id"] != "submission-p112-lb"],
            "c_excl_self_p103": [x for x in rows if x["id"] not in ("submission-p112-lb", "submission-p103-lb")],
            "d_delta_engine1_versions": [x for x in rows if x["id"] in DELTA_IDS],
            "e_since_1011_excl_self_p103": [x for x in rows if x["date"] >= "2026-10-11"
                                            and x["id"] not in ("submission-p112-lb", "submission-p103-lb")]}
calib = {"rules": __doc__.split("(3)")[1].split("出力")[0].strip(),
         "summary": {k: summ(v) for k, v in variants.items()}, "rows": rows,
         "reading": "記述のみ。系統は大半が攻めの本線、δ の engine 1 の版は 4 行。外れの大きい行の多くは機序が特定済みの害 (p093・p067・p103 など)。"
                    "public 124 分子を共有するので独立でなく、public 固有の構成か予報の偏りかは分けられない。中心の較正には使わない"}

res = {"d1": D1, "se": SE, "tau": TAU, "decomp": {"f1": 0.2, "gain_per_mol": G1, "gain_term": round(0.2 * G1, 5),
       "harm_per_mol": round(H, 5), "harm_term": round(0.8 * H, 5), "disc": DISC, "center": round(c0, 5)},
       "hypotheses": hyp, "harm_side": harm, "posterior": post,
       "hidden_runtime_upper_h": 4.5, "hidden_runtime_note": "提出 10-30 21:08 JST → COMPLETE 確認 10-31 01:39 JST (待ち行列込みの上限)"}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "read.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
(OUT / "forecast_calib.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(calib["summary"], ensure_ascii=False, indent=1))
