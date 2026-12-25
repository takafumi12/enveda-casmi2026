#!/usr/bin/env python3
"""PROP-016 §6.4: LB のずれ (A' 比 +0.001 vs 予測) の算術の分解 (考察レビュー B1-B5・R1-R2)。

- 予測 3 通り: J 平均 (利得 0.9 × 0.0248)、算術の利得 (0.9 × 0.0193、端の分子の上積みを除く — R2)、
  test 寄りの層 (scripts/test_like_weight.py: J-np の層構成、tims_ref × NP_Score / tims_ref だけ / 全部 timsTOF 参照あり)
- (c) 揺れ: LB 差は R0 (決定的 5 本平均) と提出済み A' (OOF ranker seed 0-2) の差 → 分子ごとの差 = 差し込み + ranker の版の churn。
  提出済み A' の分子ごとの rr を p008/own_cands の seed 0-2 (自然被覆: 強制挿入行を除いて順位を詰め直す) から作り、
  R0 の rr (strata p016-judge) との差の分散で SE を出す。seed ごとの rr の平均は score 平均 (bag3) より滑らかなので、
  churn は下側の見積もり。上側は p012-floor-remeasure の 5 本平均の床 (RMS 0.0018) から分子ごとの SD を出して足す
- (d) ranker の版の平均のずれ: ledger の MRR (決定的 5 本平均 − 元の 3 本平均)
- (b) 希釈のシナリオ: J-np 並み / J-alt の被覆内並み × test の被覆率
出力: experiments/evidence/p016-kaggle-run/lb_decomp.json
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p016_lb_decomp.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from test_like_weight import layers, predict  # noqa: E402

from casmi.metric import MAX_RANK  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

P = ROOT / "data/processed"
OUT = ROOT / "experiments/evidence/p016-kaggle-run/lb_decomp.json"
W = 0.10
OBS = 0.280 - 0.279          # A' 比の LB 差 (表示の丸め ±0.001)
GAIN_J, GAIN_ARITH, DIL_JALT, DIL_JC1, DIL_JNP = 0.0248, 0.0193, -0.0065, -0.0039, -0.0077
NPUB = (100, 130, 200, 400)
D_RANKER = {"J-alt": 0.3125 - 0.3115, "J-c1": 0.0}   # infra-lgb-deterministic の bag5 − p012-floor-remeasure の bag3 (J-c1 の bag3 は未記録 = 0 と置く、要確認)
FLOOR_BAG5_RMS = 0.0018                              # p012-floor-remeasure (J-alt、5 本平均どうし)


def aprime_rr(seeds=(0, 1, 2)) -> pd.Series:
    """提出済み A' (OOF ranker) の分子ごとの rr: seed ごとの自然被覆の rr を平均 (J-alt は 3 抽出も平均、J-np・J-c1 は t0)。"""
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    tk = {u: truth_keyset(x) for u, x in q.loc[q["set"].isin(["J-alt", "J-np", "J-c1"]), "truth_smiles"].items()}
    out = {}
    for ex in ("t0", "t101", "t102"):
        for s in seeds:
            c = pd.read_parquet(P / "p008/own_cands" / ex / f"cands_s{s}.parquet")
            c = c[(c["source"] != "forced") & (c["pos"] > 0) & c["qid"].isin(tk)].sort_values(["qid", "pos"])
            c["npos"] = c.groupby("qid").cumcount() + 1
            hit = c[[k in tk[u] for u, k in zip(c["qid"], c["key"])]].groupby("qid")["npos"].min()
            for u in tk:   # 候補が 0 件の分子も rr 0 で数える
                if ex != "t0" and q.loc[u, "set"] != "J-alt":
                    continue
                r = hit.get(u, 0)
                out.setdefault(u, []).append(1.0 / r if 1 <= r <= MAX_RANK else 0.0)
    return pd.Series({u: float(np.mean(v)) for u, v in out.items()})


def main():
    st = json.load(open(ROOT / "experiments/strata/p016-judge.json"))["panels"]
    arm = {p: pd.Series(st[p]["mol"]["rr"], index=st[p]["mol"]["qid"]) for p in ("J-alt", "J-np", "J-c1")}
    d_ins = {p: pd.Series(st[p]["mol"]["d"], index=st[p]["mol"]["qid"]) for p in ("J-alt", "J-np", "J-c1")}
    a5 = aprime_rr((0, 1, 2, 3, 4))
    assert abs(a5.reindex(arm["J-alt"].index).mean() - 0.3091) < 0.001, f"A' (5 本) の J-alt が p008-own-judge と合わない {a5.reindex(arm['J-alt'].index).mean():.4f}"
    a3 = aprime_rr()
    d_tot = {p: arm[p] - a3.reindex(arm[p].index) for p in arm}
    assert all(v.notna().all() for v in d_tot.values()), "A' の rr が無い分子"

    def mix_sd(d):
        a, c = d["J-alt"].to_numpy(), d["J-c1"].to_numpy()
        return float(np.sqrt((1 - W) * a.var() + W * c.var() + W * (1 - W) * (a.mean() - c.mean()) ** 2))

    sd_ins, sd_tot = mix_sd(d_ins), mix_sd(d_tot)
    churn_sd_floor = FLOOR_BAG5_RMS * np.sqrt(1500)
    sd_hi = float(np.sqrt(sd_ins ** 2 + churn_sd_floor ** 2))
    se = {"insert_only": {n: sd_ins / np.sqrt(n) for n in NPUB}, "with_churn_direct": {n: sd_tot / np.sqrt(n) for n in NPUB},
          "with_churn_floor": {n: sd_hi / np.sqrt(n) for n in NPUB}}
    d_rank = (1 - W) * D_RANKER["J-alt"] + W * D_RANKER["J-c1"]
    dil = (1 - W) * DIL_JALT + W * DIL_JC1
    L = layers()
    md = {k: (d_ins[k].index.to_numpy(), d_ins[k].to_numpy()) for k in ("J-alt", "J-c1")}
    tl = {"tims_x_np (J-np 構成)": predict(md, ("tims_ref", "np_cat"), W, L=L),
          "tims (J-np 構成)": predict(md, ("tims_ref",), W, L=L),
          "全部 timsTOF 参照あり (シナリオ)": predict(md, ("tims_ref",), W, L=L, fixed_weights={"timsTOF 参照あり": 1.0})}
    preds = {"J 平均": (1 - W) * GAIN_J + dil, "算術の利得 (端の分子を除く)": (1 - W) * GAIN_ARITH + dil}
    preds.update({f"test 寄り: {k}": v["dlb_test_like"] for k, v in tl.items()})
    rows = {}
    for k, v in preds.items():
        gap = OBS - (v + d_rank)
        rows[k] = {"pred_dlb": round(v, 4), "pred_plus_ranker": round(v + d_rank, 4), "gap": round(gap, 4),
                   "z": {f"n{n}": [round(gap / se["with_churn_floor"][n], 2), round(gap / se["insert_only"][n], 2)] for n in NPUB}}
    f_hat = (OBS - d_rank - dil) / ((1 - W) * GAIN_J)
    f_ci = {f"n{n}": [round(f_hat - 1.96 * se["with_churn_floor"][n] / ((1 - W) * GAIN_J), 2),
                      round(f_hat + 1.96 * se["with_churn_floor"][n] / ((1 - W) * GAIN_J), 2)] for n in NPUB}
    # (b) 希釈のシナリオ: test の被覆率 ≈ A' の LB / J-alt の mrr_given_c (0.3128 / 0.589)
    cov_test = 0.279 / (0.3128 / 0.589)
    dil_cov_jalt = DIL_JALT / 0.589
    scen_b = {"予測 (J-alt・J-c1)": round(dil, 4), "J-np 並み": round((1 - W) * DIL_JNP + W * DIL_JC1, 4),
              "J-alt の被覆内並み × test の被覆率": round((1 - W) * dil_cov_jalt * cov_test + W * DIL_JC1, 4),
              "test の被覆率 (推定)": round(cov_test, 3), "被覆内 1 分子あたり J-alt": round(dil_cov_jalt, 4)}
    res = {"obs_dlb": OBS, "rounding": 0.001, "w": W, "predictions": rows, "test_like": tl,
           "se": {k: {f"n{n}": round(x, 4) for n, x in v.items()} for k, v in se.items()},
           "sd_per_mol": {"insert_only_mix": round(sd_ins, 4), "with_churn_direct_mix": round(sd_tot, 4),
                          "churn_floor_sd": round(churn_sd_floor, 4), "with_churn_floor_mix": round(sd_hi, 4)},
           "d_ranker_mean": {"J-alt": D_RANKER["J-alt"], "J-c1": D_RANKER["J-c1"], "mix": round(d_rank, 4),
                             "direct_seed_avg_rr": {p: round(float(d_tot[p].mean() - d_ins[p].mean()), 4) for p in d_tot},
                             "note": "direct は seed ごとの rr の平均 (単体の水準) と決定的 5 本の score 平均の差で、bag の上積み (+0.003) を含むので平均には使わない"},
           "f_hat_jplain": round(f_hat, 3), "f_ci95_churn_floor": f_ci, "dilution_scenarios": scen_b,
           "hidden_wiring": "NB の assert pubchem_molecules ≥ 0.8 × n_mol を通って採点された → 配線切れで f が下がる分は ≤ 0.2"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("predictions", "se", "sd_per_mol", "d_ranker_mean", "f_hat_jplain", "f_ci95_churn_floor", "dilution_scenarios")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
