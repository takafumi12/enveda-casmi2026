#!/usr/bin/env python3
"""PROP-014 gate 0 (§2.2): train に参照 (lib_max ≥ θ) を持つ候補を降格する probe の Δc1・Δc2 (自然被覆、A' 3 本平均)。

  θ: 学習 fold 4 の c1 分子で正解の降格率 (正解の lib_max ≥ θ) ≥ 0.95 となる最大の θ (J を見ない)。比較: 0.67・格子
  arm: A'3 = 提出済み A' (own/ranker s0-2 の score 平均) / probe = A'3 の並びで lib_max ≥ θ の候補を最後尾へ
       (src/casmi/a_infer.py の lib_demote_theta と同じ: キー = (降格, −score, pidx))
  panel: J-c1 (t0) / J-np (t0) / J-alt (t0・t101・t102 の平均) / J-np 提出条件 (--jnp-refall: J fold の他 group の行も
         library 参照に許可して計算し直した lib 6 列に差し替え)
  記録: fold 4 c1 の Δc1 (誤差予算の上側)、J-c1 の cos 層別・n_keep 別の Δc1、降格の割合、w = 0.1/0.2/0.35 の予測

  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p014_probe.py --out experiments/evidence/p014-g0/ \
      [--jnp-refall data/processed/p014/jnp_refall/lib_refall.parquet]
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

from casmi.evalv2 import boot_ci, coverage_keys, natural_table, ranks_from_candidates, rr_from_rank  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import EXTR, P008, CandExporter  # noqa: E402
from p012_common import LIB4, aprime_score, lib_rank_gap, truth_rank  # noqa: E402

OWN = P008 / "own/ranker"
W = [0.10, 0.20, 0.35]
LB_APRIME = 0.279
GRID = [1e-9, 0.5, 0.67, 0.8, 0.9]
NB = 2000


def theta_rule(t: np.ndarray, target: float = 0.95) -> float:
    """正解の lib_max の配列 t について、frac(t ≥ θ) ≥ target を満たす最大の θ。"""
    s = np.sort(t)
    k = len(s) - int(np.ceil(target * len(s)))     # 下から k 個は θ 未満でよい
    th = float(s[k])
    assert (t >= th).mean() >= target
    return th


def demote_order_score(f: pd.DataFrame, sc: np.ndarray, theta: float | None) -> np.ndarray:
    """a_infer と同じ並び (降格しない → 降格、それぞれ score 降順、同点 pidx 昇順) を −順位 の score にして返す。"""
    dem = (f["lib_max"].to_numpy() >= theta) if theta is not None else np.zeros(len(f), bool)
    d = f[["qid", "pidx"]].assign(dem=dem, s=sc).sort_values(["qid", "dem", "s", "pidx"], ascending=[True, True, False, True])
    d["pos"] = d.groupby("qid").cumcount() + 1
    return -d["pos"].reindex(f.index).to_numpy(float)


def refall_lib(f: pd.DataFrame, lib_path: Path, qs_path: Path) -> pd.DataFrame:
    """J-np の特徴の lib_* 6 列を、参照許可を広げて計算し直した lib.parquet で差し替える (features.py と同じ集計)。"""
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"])
    pk = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    lib = pd.read_parquet(lib_path)
    lib["pidx"] = pk.reindex(lib["key"]).to_numpy()
    lib = lib.dropna(subset=["pidx"])
    lib["pidx"] = lib["pidx"].astype(np.int64)
    ns = pd.read_parquet(qs_path).groupby("qid").size()
    agg = lib.groupby(["qid", "pidx"]).agg(lib_max=("lib_cos", "max"), lib_sum=("lib_cos", "sum"),
                                           lib_same_max=("lib_cos_same_adduct", "max"), lib_nref=("n_ref", "max"))
    g = f.drop(columns=LIB4).merge(agg.reset_index(), on=["qid", "pidx"], how="left")
    g["lib_mean"] = g["lib_sum"].fillna(0) / g["qid"].map(ns).to_numpy()
    for c in ["lib_max", "lib_same_max", "lib_nref"]:
        g[c] = g[c].fillna(0)
    return lib_rank_gap(g.drop(columns=["lib_sum"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jnp-refall", default=None, help="参照許可を広げた J-np の lib.parquet (同じ dir に query_spectra.parquet)")
    ap.add_argument("--jnp-orig", default=None, help="identity 用: 同じ規則で元の参照のまま計算した lib.parquet")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ex = CandExporter()
    q = ex.q.set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    res = {}
    f0 = pd.read_parquet(EXTR["t0"] / "features_molecule.parquet")
    # ---- θ (fold 4 c1、J を見ない)
    f4 = f0[f0["qid"].map(q["set"]).eq("train") & f0["qid"].map(q["fold"]).eq("4") & f0["qid"].map(q["mode"]).eq("c1")]
    f4 = f4[f4.groupby("qid")["is_truth"].transform("any")].sort_values(["qid", "pidx"]).reset_index(drop=True)
    tc = f4[f4["is_truth"]].groupby("qid")["lib_max"].max()
    theta = theta_rule(tc.to_numpy())
    res["theta"] = {"rule_95": theta, "q10_ref": float(np.quantile(tc, 0.1)), "n_fold4_c1": int(len(tc)),
                    "frac_truth_demoted_fold4": float((tc >= theta).mean())}
    print("θ", res["theta"], flush=True)
    thetas = {"rule": theta, **{f"g{g:g}": g for g in GRID}}
    # fold 4 c1 の Δc1 (被覆は構成上 1)
    ids4 = np.array(sorted(f4["qid"].unique()))
    s4 = aprime_score(f4, OWN, "model_s{s}.txt", [0, 1, 2])
    rr4 = {"A3": rr_from_rank(truth_rank(f4, s4, ids4).to_numpy())}
    for k, th in thetas.items():
        rr4[k] = rr_from_rank(truth_rank(f4, demote_order_score(f4, s4, th), ids4).to_numpy())
    res["fold4_c1"] = {k: {"mrr": float(v.mean()), "d_c1": float(v.mean() - rr4["A3"].mean())} for k, v in rr4.items()}

    # ---- J の panel
    def panel_rr(fe, p, cover, th_dict):
        sc = aprime_score(fe, OWN, "model_s{s}.txt", [0, 1, 2])
        outp = {}
        for k, th in th_dict.items():
            c = ex.export(fe, demote_order_score(fe, sc, th), [p])
            outp[k] = natural_table(q, ranks_from_candidates(c, q, p, cover, declared), cover, p)["rr"]
        dem = {k: {"frac_cand_demoted": float((fe["lib_max"] >= th).mean()),
                   "frac_mol_with_demotion": float((fe["lib_max"] >= th).groupby(fe["qid"]).any().mean()),
                   "frac_truth_demoted": float(fe.loc[fe["is_truth"], "lib_max"].ge(th).groupby(fe.loc[fe["is_truth"], "qid"]).any().mean())}
               for k, th in th_dict.items() if th is not None}
        return outp, dem
    th_all = {"A3": None, **thetas}
    panels = {"J-c1": ["t0"], "J-np": ["t0"], "J-alt": ["t0", "t101", "t102"]}
    rr, demo = {}, {}
    for p, exs in panels.items():
        cover = coverage_keys(srcs, j_keys, p)[0]
        per = []
        for e in exs:
            fe = (f0 if e == "t0" else pd.read_parquet(EXTR[e] / "features_molecule.parquet"))
            fe = fe[fe["qid"].map(q["set"]).eq(p)].sort_values(["qid", "pidx"]).reset_index(drop=True)
            o, dm = panel_rr(fe, p, cover, th_all)
            per.append(o)
            demo[f"{p}:{e}"] = dm
            if p == "J-c1":
                fc1 = fe
        rr[p] = {k: pd.concat([x[k] for x in per], axis=1).mean(axis=1) for k in th_all}
    if a.jnp_refall:
        p = "J-np"
        cover = coverage_keys(srcs, j_keys, p)[0]
        fe = f0[f0["qid"].map(q["set"]).eq(p)].sort_values(["qid", "pidx"]).reset_index(drop=True)
        lp = Path(a.jnp_refall)
        if a.jnp_orig:  # identity: 同じ集計で元の参照の lib から作ると既存の特徴と一致するか
            chk = refall_lib(fe, Path(a.jnp_orig), lp.parent / "query_spectra.parquet")
            base = fe.sort_values(["qid", "pidx"]).reset_index(drop=True)
            chk = chk.sort_values(["qid", "pidx"]).reset_index(drop=True)
            bad = sum(int((~np.isclose(chk[c], base[c], atol=1e-6)).sum()) for c in LIB4 + ["lib_max_rk", "lib_max_gap"])
            res["identity_jnp_lib_recompute_mismatch"] = bad
            assert bad == 0, f"lib 6 列の再集計が既存と {bad} セル不一致"
        fr = refall_lib(fe, lp, lp.parent / "query_spectra.parquet").sort_values(["qid", "pidx"]).reset_index(drop=True)
        o, dm = panel_rr(fr, p, cover, th_all)
        rr["J-np-refall"] = o
        demo["J-np-refall:t0"] = dm
        res["jnp_refall_lib_changed_frac"] = float((fr["lib_max"].to_numpy() != fe["lib_max"].to_numpy()).mean())

    # ---- 集計
    summ = {}
    for p, d in rr.items():
        summ[p] = {"A3": float(d["A3"].mean())}
        for k in thetas:
            dd = (d[k] - d["A3"]).to_numpy()
            summ[p][k] = {"mrr": float(d[k].mean()), "d": float(dd.mean()), "ci": boot_ci(dd, rng)}
    res["J"] = summ
    res["demotion"] = demo
    # J-c1 の層別 (rule θ)
    tcos = fc1[fc1["is_truth"]].groupby("qid")["lib_max"].max().reindex(rr["J-c1"]["A3"].index).fillna(0)
    nkeep = (fc1["lib_max"] < theta).groupby(fc1["qid"]).sum().reindex(tcos.index).fillna(0)
    dd = rr["J-c1"]["rule"] - rr["J-c1"]["A3"]
    res["jc1_layers_rule"] = {
        "cos": {lab: {"n": int(m.sum()), "d": float(dd[m].mean()) if m.any() else None}
                for lab, m in {"<θ": tcos < theta, "[θ,0.76)": (tcos >= theta) & (tcos < 0.76),
                               "[0.76,0.907)": (tcos >= 0.76) & (tcos < 0.907), "≥0.907": tcos >= 0.907}.items()},
        "n_keep": {lab: {"n": int(m.sum()), "d": float(dd[m].mean()) if m.any() else None}
                   for lab, m in {"<25": nkeep < 25, "≥25": nkeep >= 25}.items()}}

    # ---- gate (rule θ) と予測
    d1 = summ["J-c1"]["rule"]["d"]
    c2s = {k: summ[k]["rule"]["d"] for k in ["J-np", "J-alt", "J-np-refall"] if k in summ}
    cond_c1 = d1 <= -0.30
    cond_diff = abs(c2s["J-np"] - c2s["J-alt"]) / abs(d1) <= 0.03
    cond_max = max(abs(v) for v in c2s.values()) / abs(d1) <= 0.05
    res["gate"] = {"d_c1": d1, "d_c2": c2s, "cond_c1": cond_c1, "cond_c2_basis_diff": cond_diff, "cond_c2_max": cond_max,
                   "refall_included": "J-np-refall" in c2s, "pass": bool(cond_c1 and cond_diff and cond_max and "J-np-refall" in c2s)}
    main_c2 = c2s.get("J-np-refall", c2s["J-np"])
    res["prediction"] = {str(w): {"d_lb": w * d1 + (1 - w) * main_c2, "lb": LB_APRIME + w * d1 + (1 - w) * main_c2,
                                  "d_lb_by_c2": {k: w * d1 + (1 - w) * v for k, v in c2s.items()}} for w in W}
    ci1 = summ["J-c1"]["rule"]["ci"]
    d1_alt = res["fold4_c1"]["rule"]["d_c1"]
    res["error_budget"] = {
        "dc1_ci": ci1, "dc1_transfer_alt_fold4": d1_alt,
        "w_rel_change_if_fold4": float(d1 / d1_alt - 1) if d1_alt else None,
        "c2_basis_spread_over_dc1": float((max(c2s.values()) - min(c2s.values())) / abs(d1)),
        "public_sampling_sd_at_w": {str(w): float(np.sqrt(w * (1 - w) / 130)) for w in W},
        "note": "n_public は要確認 (130 は仮置き)。w = (ΔLB − Δc2) / (Δc1 − Δc2)",
        "g2b_upper_per_dlb": float(0.073 / abs(d1))}
    print(json.dumps({k: res[k] for k in ["theta", "gate", "prediction", "error_budget", "fold4_c1"]}, ensure_ascii=False, default=float, indent=1))
    print(json.dumps(summ, ensure_ascii=False, default=float))
    json.dump(res, open(out / "gate0.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
