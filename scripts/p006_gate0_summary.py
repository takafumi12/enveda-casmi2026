#!/usr/bin/env python3
"""PROP-006 §2.2 gate 0 の要約: G0-a (被覆の内訳) / G0-b (tuning 側の pubchem_only 数) / G0-c (recall@K) /
G0-d (M2 の上限) / G0-e (1 分子あたりの秒) と R3 (人気度の層)。

G0-d の上限 = (J-alt の pubchem_only の割合) × (別リストでの正解の位置 j から決まる rr の平均)。
  枠の型: v4n = 位置 2, 4, 6, 8, 10 / top = 位置 1-5。j 番目の別リスト候補が j 番目の枠に入る (j ≤ 5)。
  並べ方: fp (FPNet のみ) / mf@K・rs@K (上位 K を MetFrag で並べ替え) / oracle@K (上位 K に入れば 1 番目の枠 — 楽観)
  gate は常に開く・希釈 0 を仮定した上限 (実際の M2 はこれ以下)。
出力: --out/gate0_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006"))
KS = (25, 50, 100, 200)
SLOTS = {"v4n": [2, 4, 6, 8, 10], "top": [1, 2, 3, 4, 5]}
TIE = 0.0030
BUDGET_S = 9 * 3600


def rr_slots(pos: np.ndarray, S) -> np.ndarray:
    S = np.array(S)
    ok = (pos >= 1) & (pos <= len(S))
    return np.where(ok, 1.0 / S[np.clip(pos - 1, 0, len(S) - 1)], 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tp = pd.read_parquet(WORK / "truth_pc.parquet")
    tp["grp"] = np.where(tp["set"] == "train", "train_f" + tp["fold"].astype(str), tp["set"])
    rg = pd.read_parquet(WORK / "rank_gate_pubchem_only_t0.parquet")
    pop = pd.read_parquet(WORK / "popularity" / "popularity.parquet").set_index("cid")
    res = {"G0-a": {}, "G0-c": {}, "G0-d": {}, "G0-e": {}, "R3": {}}
    for g, d in tp.groupby("grp"):
        res["G0-a"][g] = {"n_mol": len(d), "base": float((d["cls"] == "base").mean()),
                          "pubchem_only": float((d["cls"] == "pubchem_only").mean()),
                          "nowhere": float((d["cls"] == "nowhere").mean()),
                          "n_pubchem_only": int((d["cls"] == "pubchem_only").sum()),
                          "pc_in_truth_mass_not_window": int((d["pc_in_truth_mass"] & ~d["pc_in_window"]).sum()),
                          "r7_dropped": int((d["r7_reason"] != "ok").sum()),
                          "r7_reasons": d.loc[d["r7_reason"] != "ok", "r7_reason"].value_counts().to_dict()}
    n_tune = res["G0-a"]["train_f4"]["n_pubchem_only"]
    res["G0-b"] = {"tuning_fold": "train_f4", "n_pubchem_only": n_tune, "threshold": 200, "pass": n_tune >= 200}
    for g, d in rg.groupby("grp"):
        c = {}
        for v in ("main", "h0"):
            col = f"pos_fp_{v}"
            if col in d and d[col].notna().all():
                p = d[col].to_numpy()
                c[f"fp_{v}"] = {K: float(((p >= 1) & (p <= K)).mean()) for K in (1, 5, 10, *KS)}
        res["G0-c"][g] = {"n": len(d), **c}
        tt = d["t_total"]
        res["G0-e"][g] = {"p50": float(tt.median()), "p90": float(tt.quantile(.9)), "p99": float(tt.quantile(.99)),
                          "max": float(tt.max()), "pc_window_median": float(d["pc_window_n"].median()),
                          "parts_median": {k: float(d[k].median()) for k in d.columns if k.startswith("t_")}}
    # G0-d: J-alt
    ja = tp[tp["grp"] == "J-alt"]
    n_j = len(ja)
    d = rg[rg["grp"] == "J-alt"]
    frac_new = len(d) / n_j
    cei = {"n_J-alt": n_j, "n_pubchem_only": len(d), "frac_new": frac_new, "threshold": 2 * TIE}
    for sname, S in SLOTS.items():
        cei[f"fp/{sname}"] = float(rr_slots(d["pos_fp_main"].to_numpy(), S).sum() / n_j)
        for K in KS:
            for kind in ("mf", "rs"):
                cei[f"{kind}@{K}/{sname}"] = float(rr_slots(d[f"pos_{kind}{K}"].to_numpy(), S).sum() / n_j)
            inK = ((d["pos_fp_main"] >= 1) & (d["pos_fp_main"] <= K)).to_numpy()
            cei[f"oracle@{K}/{sname}"] = float(inK.sum() / n_j / S[0])
    best_real = max(v for k, v in cei.items() if "/" in k and not k.startswith("oracle"))
    cei["best_non_oracle"] = best_real
    cei["pass_non_oracle"] = best_real >= 2 * TIE
    res["G0-d"] = cei
    worst_p99 = max(v["p99"] for v in res["G0-e"].values())
    res["G0-e"]["budget"] = {"p99_max_s": worst_p99, "400xp99x2_s": 400 * worst_p99 * 2, "budget_s": BUDGET_S,
                             "pass": 400 * worst_p99 * 2 < BUDGET_S,
                             "note": "このマシン 1 コアでの秒。A 本体の Kaggle 実測 979 s (p002-kaggle-run-v4) は別枠"}
    # R3: J-alt の pubchem_only の人気度 (正解に一致した PubChem 行の CID、stereo 違いは代表 CID のみ)
    jo = ja[ja["cls"] == "pubchem_only"].copy()
    jo["n_sid"] = pop["n_sid"].reindex(jo["pc_cid"]).to_numpy()
    jo["n_pmid"] = pop["n_pmid"].reindex(jo["pc_cid"]).to_numpy()
    res["R3"] = {"n": len(jo), "n_sid_median": float(jo["n_sid"].median()), "n_pmid_median": float(jo["n_pmid"].median()),
                 "frac_pmid_pos": float((jo["n_pmid"] > 0).mean()), "n_cid_missing": int(jo["n_sid"].isna().sum())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "gate0_summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
