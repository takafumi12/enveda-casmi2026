#!/usr/bin/env python3
"""PROP-012 gate 0 (§2.1): G0-1 H か H' か / G0-2 A' が使っていない情報 / G0-3 分布のずれ / G0-4 J の対。

主集合 = 学習 fold 4 の c1 分子 (A' は fold 4 を早期停止にしか使っていない)。A' = 決定的設定の 5 本平均 (判定方式 v3)。
c2 版は p012_common.c2_version (library 再計算なしで厳密に作れる根拠は同 docstring)。identity:
  (a) lib_rank_gap が既存の lib_max_rk・lib_max_gap を全行で再現、(b) 学習 c2 分子では正解候補の lib_max が全部 0 (c2 規則の検査)、
  (c) c2 版で正解候補の lib_max = 0。

  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p012_gate0.py --out experiments/evidence/p012-g0/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import coverage_keys, natural_table, rr_from_rank  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p012_common import OBS, aprime_score, c2_version, lib_rank_gap, library_score, mol_obs, truth_rank  # noqa: E402

FEAT = ROOT / "data/processed/p008/own/features_molecule.parquet"
GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
NB = 2000


def boot_mean_ci(x, rng):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def switch_eval(rr_a: dict, rr_l: dict, p: pd.Series, c1_ids, _unused, pair_of, rng) -> dict:
    """確率 p ≥ θ の分子を library 単独の順位に切替える。Δc1 (c1 分子)・Δc2 (c2 版) と w* (対の bootstrap)。"""
    out = {}
    for th in GRID:
        sw = p >= th
        d = {u: (rr_l[u] if sw[u] else rr_a[u]) - rr_a[u] for u in p.index}
        d1 = np.array([d[u] for u in c1_ids])
        d2 = np.array([d[pair_of[u]] for u in c1_ids])     # c1 分子と同じ並びで対の c2 版
        g, l = d1.mean(), -d2.mean()

        def ws(gg, ll):
            if gg <= 0:
                return np.nan          # c1 で得をしていない (切替が無意味)
            return max(ll, 0) / (gg + max(ll, 0))
        bs = []
        for _ in range(NB):
            i = rng.integers(0, len(d1), len(d1))
            bs.append(ws(d1[i].mean(), -d2[i].mean()))
        bs = np.array(bs)
        out[str(th)] = {"frac_switched_c1": float(np.mean([sw[u] for u in c1_ids])),
                        "frac_switched_c2": float(np.mean([sw[pair_of[u]] for u in c1_ids])),
                        "d_c1": float(g), "d_c2": float(-l), "wstar": ws(g, l),
                        "wstar_ci": [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))],
                        "frac_boot_defined": float(np.isfinite(bs).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    f = pd.read_parquet(FEAT)
    f["set"] = q["set"].reindex(f["qid"]).to_numpy()
    f["fold"] = q["fold"].reindex(f["qid"]).to_numpy()
    f["mode"] = q["mode"].reindex(f["qid"]).to_numpy()
    res = {"identity": {}}

    # ---- identity (a): lib_rank_gap の再現 (学習行の一部 + J-c1)
    chk = f[f["set"].isin(["J-c1"]) | (f["fold"] == "4")][["qid", "pidx", "lib_max", "lib_max_rk", "lib_max_gap"]].copy()
    rk0, gp0 = chk["lib_max_rk"].to_numpy(), chk["lib_max_gap"].to_numpy()
    chk = lib_rank_gap(chk)
    res["identity"]["lib_rank_gap_mismatch"] = int((np.abs(chk["lib_max_rk"].to_numpy() - rk0) > 1e-9).sum()
                                                   + (np.abs(chk["lib_max_gap"].to_numpy() - gp0) > 1e-6).sum())
    assert res["identity"]["lib_rank_gap_mismatch"] == 0, res["identity"]
    # (b): 学習 c2 分子の正解候補は lib_max = 0
    tc2 = f[(f["set"] == "train") & (f["mode"] == "c2") & f["is_truth"]]
    res["identity"]["train_c2_truth_libmax_pos"] = int((tc2["lib_max"] > 0).sum())
    assert res["identity"]["train_c2_truth_libmax_pos"] == 0

    # ---- fold 4 の c1 分子とその c2 版
    f4 = f[(f["set"] == "train") & (f["fold"] == "4")].copy()
    f4 = f4[f4.groupby("qid")["is_truth"].transform("any")]
    c1 = f4[f4["mode"] == "c1"].drop(columns=["set", "fold", "mode"])
    c2v = c2_version(c1, q)
    res["identity"]["c2v_truth_libmax_pos"] = int((c2v.loc[c2v["is_truth"], "lib_max"] > 0).sum())
    assert res["identity"]["c2v_truth_libmax_pos"] == 0
    c1_ids = np.array(sorted(c1["qid"].unique()))
    pair_of = {u: u + "~c2" for u in c1_ids}
    pairs = pd.concat([c1, c2v], ignore_index=True)
    sa = aprime_score(pairs)
    sl = library_score(pairs, sa)
    ids = np.array(sorted(pairs["qid"].unique()))
    rr_a = pd.Series(rr_from_rank(truth_rank(pairs, sa, ids).to_numpy()), index=ids)
    rr_l = pd.Series(rr_from_rank(truth_rank(pairs, sl, ids).to_numpy()), index=ids)
    obs = mol_obs(pairs)
    obs["is_c1"] = ~obs.index.str.endswith("~c2")
    obs["gid"] = [q.loc[u.replace("~c2", ""), "group_id"] for u in obs.index]
    obs["query_lib"] = [q.loc[u.replace("~c2", ""), "query_lib"] for u in obs.index]
    res["n_pairs_fold4"] = int(len(c1_ids))

    # ---- G0-1: fold 4 の c1 で A' − library 単独、正解参照 cos 層
    oc1 = obs[obs["is_c1"]]
    g01 = {}
    for name, m in {"cos_ge_0.99": oc1["truth_ref_cos"] >= 0.99, "cos_lt_0.99": oc1["truth_ref_cos"] < 0.99,
                    "enveda180": oc1["query_lib"] == "enveda-180", "all": oc1["truth_ref_cos"] > -1}.items():
        u = oc1.index[m]
        d = (rr_a[u] - rr_l[u]).to_numpy()
        g01[name] = {"n": int(len(u)), "aprime": float(rr_a[u].mean()), "library": float(rr_l[u].mean()),
                     "diff": float(d.mean()) if len(d) else None, "ci": boot_mean_ci(d, rng) if len(d) else None}
    # 三分位 (cos < 0.99 の中)
    lo = oc1[oc1["truth_ref_cos"] < 0.99]
    qs = np.quantile(lo["truth_ref_cos"], [1 / 3, 2 / 3])
    for k, (a_, b_) in enumerate([(-1, qs[0]), (qs[0], qs[1]), (qs[1], 0.99)]):
        u = lo.index[(lo["truth_ref_cos"] > a_) & (lo["truth_ref_cos"] <= b_)]
        d = (rr_a[u] - rr_l[u]).to_numpy()
        g01[f"lt99_tercile{k}"] = {"range": [float(max(a_, 0)), float(b_)], "n": int(len(u)), "diff": float(d.mean()),
                                   "ci": boot_mean_ci(d, rng)}
    hi_, lo_ = g01["cos_ge_0.99"], g01["cos_lt_0.99"]
    verdict = ("H'" if lo_["ci"][1] < 0 and hi_["ci"][0] <= 0 <= hi_["ci"][1] else
               "H" if lo_["ci"][1] < 0 and hi_["ci"][1] < 0 else
               "no_loss" if lo_["ci"][0] <= 0 <= lo_["ci"][1] or lo_["ci"][0] > 0 else "other")
    res["g01"] = {"layers": g01, "verdict": verdict}
    print("G0-1", verdict, json.dumps({k: (v["n"], round(v["diff"], 4) if v["diff"] is not None else None) for k, v in g01.items()}), flush=True)

    # ---- G0-2: 対 (c1 / c2 版)、目的変数 = library 1 位が正解
    y = obs["y_lib1_truth"].to_numpy()
    X = obs[OBS].to_numpy(float)
    folds = obs["gid"].to_numpy() % 5           # 構造単位 (対の両モードは同じ fold)
    p_full, p_lv = np.zeros(len(y)), np.zeros(len(y))
    for k in range(5):
        tr, te = folds != k, folds == k
        mf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        p_full[te] = mf.predict_proba(X[te])[:, 1]
        ml = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr][:, :1], y[tr])
        p_lv[te] = ml.predict_proba(X[te][:, :1])[:, 1]
    auc_f, auc_l = roc_auc_score(y, p_full), roc_auc_score(y, p_lv)
    # ΔAUC の CI: 構造 (対) 単位の bootstrap
    gids = np.unique(obs["gid"])
    idx_of = obs.reset_index().groupby("gid").indices
    bs = []
    for _ in range(500):
        sel = np.concatenate([idx_of[g] for g in rng.choice(gids, len(gids))])
        if y[sel].min() == y[sel].max():
            continue
        bs.append(roc_auc_score(y[sel], p_full[sel]) - roc_auc_score(y[sel], p_lv[sel]))
    mode_auc = roc_auc_score(obs["is_c1"].astype(int), obs["lvmax"])
    p = pd.Series(p_full, index=obs.index)
    res["g02"] = {"n_rows": int(len(y)), "frac_y1": float(y.mean()), "auc_full": float(auc_f), "auc_lvmax": float(auc_l),
                  "delta_auc": float(auc_f - auc_l), "delta_auc_ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                  "mode_auc_lvmax_record": float(mode_auc),
                  "aprime_mrr_c1": float(rr_a[c1_ids].mean()), "aprime_mrr_c2v": float(rr_a[[pair_of[u] for u in c1_ids]].mean()),
                  "library_mrr_c1": float(rr_l[c1_ids].mean()), "library_mrr_c2v": float(rr_l[[pair_of[u] for u in c1_ids]].mean()),
                  "switch": switch_eval(rr_a.to_dict(), rr_l.to_dict(), p, c1_ids, None, pair_of, rng)}
    # oracle (記録のみ)
    orc1 = np.maximum(rr_a[c1_ids].to_numpy(), rr_l[c1_ids].to_numpy()).mean()
    res["g02"]["oracle_c1_record"] = float(orc1)
    mid = res["g02"]["switch"]["0.7"]
    lo_ci = res["g02"]["delta_auc_ci"][0]
    # 全点で w* ≥ 0.75 (c1 で得をしない点 = w* 未定義も「足す分が無い」に数える)
    all_bad = all(not np.isfinite(v["wstar"]) or v["wstar"] >= 0.75 for v in res["g02"]["switch"].values())
    res["g02"]["verdict"] = ("pass" if lo_ci > 0 and np.isfinite(mid["wstar"]) and mid["wstar"] <= 0.5 else
                             "close" if (res["g02"]["delta_auc_ci"][0] <= 0 <= res["g02"]["delta_auc_ci"][1]) or all_bad else
                             "middle")
    print("G0-2", json.dumps({k: v for k, v in res["g02"].items() if k != "switch"}, default=float), flush=True)
    print("G0-2 switch", json.dumps(res["g02"]["switch"], default=float), flush=True)

    # ---- G0-3: 正解参照 cos の分位点
    tr_all = f[(f["set"] == "train") & (f["mode"] == "c1") & f["is_truth"]].groupby("qid")["lib_max"].max()
    lib_of = q["query_lib"].reindex(tr_all.index)
    jc1 = f[(f["set"] == "J-c1") & f["is_truth"]].groupby("qid")["lib_max"].max()

    def qt(x):
        x = np.asarray(x)
        return {"n": int(len(x)), "q10": float(np.quantile(x, .1)), "q50": float(np.quantile(x, .5)),
                "q90": float(np.quantile(x, .9)), "frac_gt_0.99": float((x > 0.99).mean())}
    res["g03"] = {"train_c1": qt(tr_all), "fold4_c1": qt(oc1["truth_ref_cos"]), "J-c1": qt(jc1),
                  "train_c1_by_lib": {k: qt(v) for k, v in tr_all.groupby(lib_of)}}
    print("G0-3", json.dumps({k: v for k, v in res["g03"].items() if k != "train_c1_by_lib"}), flush=True)

    # ---- G0-4: J の対 (J-c1 = c1、J-np/J-e180 の同構造 = c2)。fold 4 で fit した分類器を当てる
    jq = q[q["set"] == "J-c1"]
    gid2c2 = {g_: u for u, g_ in q[q["set"].isin(["J-np", "J-e180"])]["group_id"].items()}
    jpair = {u: gid2c2[g_] for u, g_ in jq["group_id"].items()}
    fj = f[f["qid"].isin(list(jpair) + list(jpair.values()))].drop(columns=["set", "fold", "mode"])
    sa_j = aprime_score(fj)
    sl_j = library_score(fj, sa_j)
    jids = np.array(sorted(fj["qid"].unique()))
    srcs, j_keys = baseline_sources()
    covj = {}
    for pnl in ["J-c1", "J-np", "J-e180"]:
        cv = coverage_keys(srcs, j_keys, pnl)[0]
        covj.update(natural_table(q.reset_index().set_index("qid"), pd.Series(0, index=q.index[q["set"] == pnl]), cv, pnl)["covered"].to_dict())
    cov_arr = np.array([covj[u] for u in jids])
    rr_aj = pd.Series(rr_from_rank(truth_rank(fj, sa_j, jids).to_numpy()) * cov_arr, index=jids)
    rr_lj = pd.Series(rr_from_rank(truth_rank(fj, sl_j, jids).to_numpy()) * cov_arr, index=jids)
    oj = mol_obs(fj)
    mfit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    pj = pd.Series(mfit.predict_proba(oj[OBS].to_numpy(float))[:, 1], index=oj.index).reindex(jids).fillna(0)
    yj = oj["y_lib1_truth"].reindex(jids).fillna(0).to_numpy()
    lvj = oj["lvmax"].reindex(jids).fillna(0)
    jc1_ids = np.array(sorted(jpair))
    res["g04"] = {"n_pairs": int(len(jc1_ids)), "auc_full": float(roc_auc_score(yj, pj)),
                  "auc_lvmax": float(roc_auc_score(yj, lvj)),
                  "mode_auc_lvmax": float(roc_auc_score([0 if u not in jpair else 1 for u in jids], lvj)),
                  "aprime_mrr_c1": float(rr_aj[jc1_ids].mean()), "library_mrr_c1": float(rr_lj[jc1_ids].mean()),
                  "aprime_mrr_c2": float(rr_aj[[jpair[u] for u in jc1_ids]].mean()),
                  "library_mrr_c2": float(rr_lj[[jpair[u] for u in jc1_ids]].mean()),
                  "switch": switch_eval(rr_aj.to_dict(), rr_lj.to_dict(), pj, jc1_ids, None, jpair, rng)}
    print("G0-4", json.dumps({k: v for k, v in res["g04"].items() if k != "switch"}, default=float), flush=True)
    print("G0-4 switch", json.dumps(res["g04"]["switch"], default=float), flush=True)
    # ---- R-2 R1: c2 版の導出を J の対 (実パイプラインの c2 出力) と突き合わせる
    jc1f = f[f["set"] == "J-c1"].drop(columns=["set", "fold", "mode"])
    jv = c2_version(jc1f, q)
    jv["gid"] = jv["qid"].str.replace("~c2", "", regex=False).map(q["group_id"])
    real = f[f["set"].isin(["J-np", "J-e180"])].copy()
    real["gid"] = real["qid"].map(q["group_id"])
    real = real[real["gid"].isin(set(jv["gid"]))]
    mcols = ["lib_max", "lib_mean", "lib_same_max", "lib_nref", "lib_max_rk", "lib_max_gap", "fp_ll_mean", "ana_p3_max", "mf_mean"]
    mm = jv.merge(real, on=["gid", "pidx"], suffixes=("_v", "_r"), how="outer", indicator=True)
    n_unpaired = int((mm["_merge"] != "both").sum())
    both = mm[mm["_merge"] == "both"]
    bad = sum(int((~np.isclose(both[c + "_v"].fillna(-9), both[c + "_r"].fillna(-9), rtol=0, atol=1e-6)).sum()) for c in mcols)
    res["identity"]["J_pair_c2v_vs_real"] = {"rows": int(len(both)), "unpaired": n_unpaired, "mismatch_cells": bad}
    assert n_unpaired == 0 and bad == 0, res["identity"]["J_pair_c2v_vs_real"]
    print("identity J 対", res["identity"]["J_pair_c2v_vs_real"], flush=True)

    # ---- R-2 B1 / F7: 正解参照 cos 層 × 競合率で揃えた A' と library (fold 4 c1 と J-c1)
    def layered(ff, ids, rr_a_, rr_l_):
        o = mol_obs(ff).reindex(ids)
        t = ff[ff["is_truth"]].groupby("qid")["lib_max"].max().reindex(ids).fillna(0)
        other = ff[~ff["is_truth"]].groupby("qid")["lib_max"].max().reindex(ids).fillna(0)
        comp = (other >= t) & (other > 0)
        bins = [(-1, 0), (0, 0.76), (0.76, 0.907), (0.907, 0.99), (0.99, 2)]
        rows = {}
        for lo_, hi_ in bins:
            m = (t > lo_) & (t <= hi_) if lo_ >= 0 else (t <= 0)
            u = t.index[m]
            rows[f"({max(lo_, 0)},{hi_ if hi_ < 2 else 1}]" if lo_ >= 0 else "0"] = {
                "n": int(len(u)), "aprime": float(rr_a_[u].mean()) if len(u) else None,
                "library": float(rr_l_[u].mean()) if len(u) else None, "competition_rate": float(comp[u].mean()) if len(u) else None}
        return rows
    res["cos_layers"] = {"fold4_c1": layered(c1, c1_ids, rr_a, rr_l), "J-c1": layered(fj[fj["qid"].isin(jc1_ids)], jc1_ids, rr_aj, rr_lj),
                         "note": "competition_rate = 正解以外の候補の lib_max ≥ 正解の lib_max (> 0) の分子の割合"}
    print("cos 層", json.dumps(res["cos_layers"], default=float), flush=True)
    json.dump(res, open(out / "gate0.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
