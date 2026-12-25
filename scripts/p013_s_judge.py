#!/usr/bin/env python3
"""PROP-013 §2.3・§3 S の判定 (1 回だけ): base = A'₃ (5 本平均)、library 切替 (θ 0.7 固定)。

切替の分類器: PROP-012 G0-2 と同じ観測量 (p012_common.OBS) のロジスティック回帰を、fold 4 の学習 c1 分子とその c2 版の対で
fit し直す (目的変数 = library 1 位が正解。base の score は入力に使わないので base ごとの違いは無いが、計画どおり fit し直す)。
確率 ≥ 0.7 の分子だけ library 単独の順位 (lib_max 降順、同点と 0 は A'₃ の score 順) に置き換える。
採点は自然被覆 (eval-protocol v2): 被覆外の分子は 0 点。J-c1 は jc1_reference も被覆に数える。
判定の材料: J-c1 は**未見の抽出 t101 / t102 の平均** (t0 は `p012-g0` G0-4 で見たので記録のみ)、J-np は t0、J-alt は t0/t101/t102 の平均。
規則 (§3): J-c1 の paired 差の CI が 0 を除き ≥ 0.0128、J-np と J-alt が非劣性 (差の CI 下端 > −0.0128 / −0.0036)。w* を併記。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_panels import baseline_sources  # noqa: E402
from p012_common import OBS, aprime_score, c2_version, library_score, mol_obs, truth_rank  # noqa: E402

from casmi.evalv2 import coverage_keys, covered_flags, rr_from_rank  # noqa: E402

P = ROOT / "data/processed"
A3 = P / "p013/ranker_a3"
THETA = 0.7
TIE = {"J-c1": 0.0128, "J-np": 0.0128, "J-alt": 0.0036}
DIRS = {("J-np", "t0"): P / "p008/own", ("J-c1", "t0"): P / "p008/own", ("J-alt", "t0"): P / "p008/own",
        ("J-alt", "t101"): P / "p008/own_rs101", ("J-alt", "t102"): P / "p008/own_rs102",
        ("J-c1", "t101"): P / "p013/jc1_rs101", ("J-c1", "t102"): P / "p013/jc1_rs102"}
JUDGE_EX = {"J-c1": ["t101", "t102"], "J-np": ["t0"], "J-alt": ["t0", "t101", "t102"]}


def a3(f):
    return aprime_score(f, models=A3, pattern="model_s{s}.txt")


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def fit_classifier(q):
    f = pd.read_parquet(P / "p008/own/features_molecule.parquet")
    f["set"] = q["set"].reindex(f["qid"]).to_numpy()
    f["fold"] = q["fold"].reindex(f["qid"]).astype(str).to_numpy()
    f["mode"] = q["mode"].reindex(f["qid"]).to_numpy()
    f4 = f[(f["set"] == "train") & (f["fold"] == "4")]
    f4 = f4[f4.groupby("qid")["is_truth"].transform("any")]
    c1 = f4[f4["mode"] == "c1"].drop(columns=["set", "fold", "mode"])
    pairs = pd.concat([c1, c2_version(c1, q)], ignore_index=True)
    o = mol_obs(pairs)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(o[OBS].to_numpy(float), o["y_lib1_truth"])
    return m, int(len(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    clf, n_fit = fit_classifier(q)
    srcs, j_keys = baseline_sources()
    res = {"theta": THETA, "classifier_fit_rows": n_fit, "base": "A'₃ 5 本平均 (ranker_a3)", "panels": {}}
    per = {}
    for (pnl, ex), d in DIRS.items():
        qq = q[q["set"] == pnl]
        f = pd.read_parquet(d / "features_molecule.parquet")
        f = f[f["qid"].isin(qq.index)].reset_index(drop=True)
        assert f["qid"].nunique() > 0.9 * len(qq), f"{pnl} {ex}: 特徴表の分子が少ない"
        sa = a3(f)
        sl = library_score(f, sa)
        o = mol_obs(f)
        p = pd.Series(clf.predict_proba(o[OBS].to_numpy(float))[:, 1], index=o.index)
        sw = f["qid"].map(p).fillna(0).to_numpy() >= THETA
        ss = np.where(sw, sl, sa)
        ids = np.array(sorted(qq.index))
        cov = covered_flags(q, pnl, coverage_keys(srcs, j_keys, pnl)[0]).reindex(ids).to_numpy()
        ra = rr_from_rank(truth_rank(f, sa, ids).to_numpy()) * cov
        rs = rr_from_rank(truth_rank(f, ss, ids).to_numpy()) * cov
        per[(pnl, ex)] = (ra, rs)
        res["panels"].setdefault(pnl, {})[ex] = {"n": int(len(ids)), "aprime3": float(ra.mean()), "S": float(rs.mean()),
                                                 "diff": float((rs - ra).mean()), "frac_switched": float(p.reindex(ids).fillna(0).ge(THETA).mean())}
        print(pnl, ex, res["panels"][pnl][ex], flush=True)
    j = {}
    for pnl, exs in JUDGE_EX.items():
        ra = np.mean([per[(pnl, e)][0] for e in exs], 0)
        rs = np.mean([per[(pnl, e)][1] for e in exs], 0)
        d = rs - ra
        j[pnl] = {"extractions": exs, "aprime3": float(ra.mean()), "S": float(rs.mean()), "diff": float(d.mean()), "diff_ci": boot(d, rng),
                  "tie": TIE[pnl]}
    g = j["J-c1"]
    gain_ok = g["diff_ci"][0] > 0 and g["diff"] >= TIE["J-c1"]
    ni = {k: j[k]["diff_ci"][0] > -TIE[k] for k in ("J-np", "J-alt")}
    for c2 in ("J-np", "J-alt"):
        loss = max(-j[c2]["diff"], 0)
        j["J-c1"][f"wstar_vs_{c2}"] = (loss / (g["diff"] + loss)) if g["diff"] > 0 else None
    res["judge"] = j
    res["verdict"] = "adopt" if gain_ok and all(ni.values()) else ("rejected" if g["diff_ci"][1] < 0 or not all(ni.values()) else "tie")
    res["conditions"] = {"J-c1_gain": gain_ok, **{f"{k}_noninferior": v for k, v in ni.items()}}
    print(json.dumps({"judge": j, "verdict": res["verdict"], "conditions": res["conditions"]}, ensure_ascii=False, default=float), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / "s_judge.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
