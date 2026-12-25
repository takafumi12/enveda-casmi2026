#!/usr/bin/env python3
"""見積もりと実測の記録 (infra-forecast-calibration)。過去の PROP の予測と実際を 1 つの表にし、「実際 ÷ 予測」の比を出す。

入力は 2 つ:
  (1) CURATED: 過去の PROP の本文・台帳から拾った予測と実際 (出典つき。拾った時点で固定した値 — 2026-10-05)
  (2) 台帳の metric.forecast / metric.actual (exp.py が形を検査する): 同じ PROP の最初の forecast と最後の actual を量ごとに対にする
出力: experiments/evidence/infra-forecast-calibration/calibration.json (gen_dashboard.py が「見積もりの当たり具合」の表に読む)

印 (source): calc = 計算 (算術・gate_power 等)、measured = 実測 (別の集合での測定値を転写)、assumed = 仮定 (取り返し率などの置き値)

  .venv/bin/python scripts/forecast_calibration.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments/ledger.jsonl"
OUT = ROOT / "experiments/evidence/infra-forecast-calibration/calibration.json"
QUANT = {"pass_prob", "delta_jalt", "delta_jnp", "delta_jc1", "delta_lb", "runtime_h"}

# (prop, 量, 予測, 印, 実際, 予測の出典, 実際の出典)。実際が未測なら None
CURATED = [
    ("PROP-008", "delta_lb", 0.031, "calc", 0.025, "LB 予測帯 0.27-0.30 の中央 − A 0.254 (J-alt +0.0215 を A の LB に足した値と P1 を上限に)", "submission-p008-own-lb"),
    ("PROP-013", "delta_jnp", 0.02, "assumed", None, "PROP-013 要点 box 期待 Δ J-np +0.01〜+0.03 (取り返し率 10-25% の仮定)。X は gate 0 で中止", "p013-g0 (X 未実施、期待 Δ の出し直し −0.011)"),
    ("PROP-013", "delta_jc1", 0.011, "measured", 0.0072, "PROP-012 G0-4 の J での切替の記録 (θ 0.7、A' 上)", "p013-s (A'₃ 上で正式に判定)"),
    ("PROP-013", "delta_jnp", 0.0, "measured", 0.0, "PROP-012 G0-4 (同構造 271 分子で c2 ±0)", "p013-s"),
    ("PROP-016", "delta_jalt", 0.0127, "calc", 0.0183, "p016-g0 の算術 (T-alt の差し込みの実測 + 基準線の順位分布の希釈)", "p016-judge"),
    ("PROP-016", "delta_jnp", -0.0077, "calc", -0.0077, "p016-g0 の算術", "p016-judge"),
    ("PROP-016", "delta_jc1", -0.0039, "calc", -0.0039, "p016-g0 の算術", "p016-judge"),
    ("PROP-016", "delta_lb", 0.014, "calc", 0.001, "p016-lb-band (点 0.293 − A' 0.279、w = 0.10 の混合・難しい側の縮小は仮定)", "submission-p016-lb"),
    ("PROP-016", "runtime_h", 3.53, "calc", 1.02, "p016-g0 G0-4 の時間規則 (p99 × 400 × 2 + 既存) × 1.5", "p016-kaggle-run (3,665 s)"),
    ("PROP-017", "delta_jalt", 0.0135, "assumed", None, "PROP-017 要点 box: 混ぜ方の側 +0.008〜+0.019 (取り返し率 15-35% は出典の無い仮定) の中央", "未実施"),
    ("PROP-018", "delta_jalt", 0.006, "assumed", None, "PROP-018 要点 box 期待 Δ +0.003〜0.009 の中央", "未実施 (gate 0 で閉じた)"),
    ("PROP-018", "gate_stat_trans", 0.015, "measured", 0.0085, "R-1 予備測定 (T-alt 全体、p3 型だけの足し算)", "p018-g0 (半分 A、p3 と wm の平均。p3 型だけなら +0.012 = 比 0.81)"),
]
NO_FORECAST = {"PROP-010": "要点 box に期待 Δ が無い (gate の閾値のみ)", "PROP-011": "残差 0.022 は上限の目安で見込み効果ではない",
               "PROP-012": "期待 Δ を置かず gate 0 で閉じた",
               "PROP-018 pass_prob": "通過確率の予測が無かった (要点 box の『P(positive) 五分』は本判定のもので gate とは別の事象)。gate_power で後から計算すると予備測定の効果量なら 0.90、観測の効果量なら 0.44"}


def ledger_pairs() -> list[dict]:
    if not LEDGER.exists():
        return []
    rows = [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    fc, ac = {}, {}
    for r in rows:
        m = r.get("metric") or {}
        for k, v in (m.get("forecast") or {}).items():
            if k in QUANT:
                fc.setdefault((r["prop"], k), (v, (m["forecast"] or {}).get("source", "?"), r["id"]))
        for k, v in (m.get("actual") or {}).items():
            if k in QUANT:
                ac[(r["prop"], k)] = (v, r["id"])
    out = []
    for (prop, k), (v, src, fid) in fc.items():
        a = ac.get((prop, k))
        out.append({"prop": prop, "quantity": k, "forecast": v, "source": src, "actual": a[0] if a else None,
                    "forecast_from": fid, "actual_from": a[1] if a else "未測", "origin": "ledger"})
    return out


def main():
    rows = [{"prop": p, "quantity": q, "forecast": f, "source": s, "actual": a, "forecast_from": ff, "actual_from": af,
             "origin": "curated"} for p, q, f, s, a, ff, af in CURATED] + ledger_pairs()
    for r in rows:
        assert r["source"] in {"calc", "measured", "assumed", "?"}, r
        f, a = r["forecast"], r["actual"]
        r["ratio"] = (round(a / f, 3) if (a is not None and f not in (None, 0)) else None)
    by = {}
    for r in rows:
        if r["ratio"] is not None and r["quantity"].startswith("delta"):
            by.setdefault(r["source"], []).append(r["ratio"])
    summ = {s: {"n": len(v), "median_ratio": sorted(v)[len(v) // 2]} for s, v in by.items()}
    res = {"rows": rows, "no_forecast": NO_FORECAST, "summary_by_source_delta": summ,
           "note": "比 = 実際 ÷ 予測。予測 0 の行は比を出さない。CURATED は 2026-10-05 時点の本文・台帳から拾った値"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['prop']:9s} {r['quantity']:16s} 予測 {r['forecast']!s:8s} ({r['source']}) 実際 {r['actual']!s:8s} 比 {r['ratio']}")
    print("印ごとの比の中央 (Δ のみ):", summ)


if __name__ == "__main__":
    main()
