#!/usr/bin/env python3
"""PROP-012 §2.4: w (test の class 1 比率) を探る LB probe の事前計算。

  τ: 学習 fold 4 (c1 + c2、正解を含む分子) で「lvmax ≥ τ の分子では library 1 位が正解の割合 ≥ 0.90」を満たす最小の τ
     (2 本目の候補として ≥ 0.95 の τ も)。J は見ない
  arm: A'3 = 提出済み A' (own/ranker s0-2 の score 平均、LB 0.279) / A'5 = s0-4 / probe = A'3 (提出済み A' と同じ 3 本) + lvmax ≥ τ の分子は
       lib_max 降順・同点は score 順 (src/casmi/a_infer.py の lib_priority_tau と同じ並べ方)
  Δ = probe − A'3 (LB が測る差そのもの、違いは切替だけ)。Δc1 = J-c1、Δc2 = J-np (主)・J-alt (参考)。A'5 − A'3 (本数の効果) も記録
  予測: ΔLB(w) = w·Δc1 + (1 − w)·Δc2、w ∈ {0.10, 0.20, 0.35}。LB 差の揺れ ±0.015 (仮置き) での w の区間の幅 = 0.015 / |Δc1 − Δc2|

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p012_probe.py --out experiments/evidence/p012-probe/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import boot_ci, coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import EXTR, P008, CandExporter  # noqa: E402
from p012_common import aprime_score, mol_obs  # noqa: E402

OWN = P008 / "own/ranker"
PANEL_EX = {"J-c1": ["t0"], "J-np": ["t0"], "J-alt": ["t0", "t101", "t102"]}
W = [0.10, 0.20, 0.35]
LB_NOISE = 0.015
LB_APRIME = 0.279


def tau_for(obs: pd.DataFrame, target: float) -> float:
    o = obs[obs["lvmax"] > 0].sort_values("lvmax", ascending=False)
    frac = o["y_lib1_truth"].cumsum().to_numpy() / np.arange(1, len(o) + 1)   # lvmax ≥ その行の値 の分子での正解割合
    ok = np.nonzero(frac >= target)[0]
    assert len(ok), "閾値を満たす τ が無い"
    return float(o["lvmax"].to_numpy()[ok.max()])          # 条件を満たす最も低い lvmax = 最小の τ


def order_score(f: pd.DataFrame, sc: np.ndarray, tau: float | None) -> np.ndarray:
    """分子内の並びを a_infer と同じ規則で作り、−順位 を score として返す (CandExporter の並べ替えに渡す)。"""
    d = f[["qid", "pidx", "lib_max"]].assign(s=sc)
    lv = d.groupby("qid")["lib_max"].transform("max")
    sw = (lv >= tau).to_numpy() if tau is not None else np.zeros(len(d), bool)
    k1 = np.where(sw, d["lib_max"].to_numpy(), 0.0)          # 切替えた分子だけ lib_max を第 1 キーに
    d = d.assign(k1=k1).sort_values(["qid", "k1", "s", "pidx"], ascending=[True, False, False, True])
    d["pos"] = d.groupby("qid").cumcount() + 1
    return -d["pos"].reindex(f.index).to_numpy(float), float(pd.Series(sw).groupby(f["qid"].to_numpy()).first().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ex = CandExporter()
    q = ex.q.set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    res = {}
    # ---- τ (fold 4、J を見ない)
    f = pd.read_parquet(EXTR["t0"] / "features_molecule.parquet")
    f4 = f[f["qid"].map(q["set"]).eq("train") & f["qid"].map(q["fold"]).eq("4")]
    f4 = f4[f4.groupby("qid")["is_truth"].transform("any")]
    obs = mol_obs(f4)
    tau90, tau95 = tau_for(obs, 0.90), tau_for(obs, 0.95)
    res["tau"] = {"tau90": tau90, "tau95": tau95, "n_fold4": int(len(obs)),
                  "frac_switched_fold4": {"tau90": float((obs["lvmax"] >= tau90).mean()), "tau95": float((obs["lvmax"] >= tau95).mean())}}
    print("τ", res["tau"], flush=True)
    # ---- J の arm
    rr = {}
    for p, exs in PANEL_EX.items():
        cover = coverage_keys(srcs, j_keys, p)[0]
        for e in exs:
            fe = pd.read_parquet(EXTR[e] / "features_molecule.parquet")
            fe = fe[fe["qid"].map(q["set"]).eq(p)].sort_values(["qid", "pidx"]).reset_index(drop=True)
            s3 = aprime_score(fe, OWN, "model_s{s}.txt", [0, 1, 2])
            s5 = aprime_score(fe, OWN, "model_s{s}.txt", [0, 1, 2, 3, 4])
            # probe は提出済み A' と同じ 3 本平均 (違いは切替だけ — 司令訂正 2026-10-04)。A5 は本数の効果の記録用
            arms = {"A3": (s3, None), "A5": (s5, None), "probe90": (s3, tau90), "probe95": (s3, tau95),
                    # 参考 (司令の判断材料、§2.4 の τ 規則の外): 固定 τ の感度。PROP-004 の τ grid と同じ値
                    **{f"fixed{int(t * 100)}": (s3, t) for t in (0.6, 0.7, 0.8, 0.9)}}
            for k, (sc, tau) in arms.items():
                osc, fr = order_score(fe, sc, tau)
                c = ex.export(fe, osc, [p])
                t = natural_table(q, ranks_from_candidates(c, q, p, cover, declared), cover, p)
                rr.setdefault(p, {}).setdefault(k, []).append(t["rr"])
                if tau is not None:
                    res.setdefault("frac_switched_J", {})[f"{p}:{e}:{k}"] = fr
    summ = {}
    for p, d in rr.items():
        m = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in d.items()}   # 抽出平均の分子ごとの rr
        summ[p] = {k: float(v.mean()) for k, v in m.items()}
        for k in [k for k in m if k != "A3"]:
            dd = (m[k] - m["A3"]).to_numpy()
            summ[p][f"d_{k}_vs_A3"] = float(dd.mean())
            summ[p][f"d_{k}_vs_A3_ci"] = boot_ci(dd, rng)
    res["J"] = summ
    pred = {}
    for k in [k for k in summ["J-c1"] if k.startswith(("probe", "fixed")) and not k.startswith("d_")]:
        for c2 in ["J-np", "J-alt"]:
            d1, d2 = summ["J-c1"][f"d_{k}_vs_A3"], summ[c2][f"d_{k}_vs_A3"]
            pred[f"{k}:{c2}"] = {"d_c1": d1, "d_c2": d2, "denominator": d1 - d2,
                                 "w_halfwidth_for_lb_noise": LB_NOISE / abs(d1 - d2) if d1 != d2 else None,
                                 "pred_lb_delta": {str(w): w * d1 + (1 - w) * d2 for w in W},
                                 "pred_lb": {str(w): LB_APRIME + w * d1 + (1 - w) * d2 for w in W}}
    res["prediction"] = pred
    res["bag_effect_A5_minus_A3"] = {p: summ[p]["d_A5_vs_A3"] for p in summ}
    print(json.dumps({"J": summ, "prediction": pred}, ensure_ascii=False, default=float, indent=1))
    json.dump(res, open(out / "probe.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
