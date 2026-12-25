#!/usr/bin/env python3
"""PROP-053: F100 の特徴表 (J の行) の FPNet 4 列だけを重み付きで作り直す (p049_feat.py と同じ作り、共有ファイルは編集しない)。

fp_ll_mean = Σ_j w_j ll_j (w は分子内で規格化)、fp_ll_max = S_τ の行の最大、_rk・_gap は features.py と同じ式。
変種 (行の logits は scripts/p053_jlogits.py の出力): base = 既存の logits_all_avg に一様の重み (加重の経路で作った identity 検査用) /
  ctl = 対照の行に一様の重み / wa = A-pos の重みと S_τ / x = X の重みと S_τ。対象 = J の 2 本以上の分子 (1 本の分子は既存のまま)。
検査 (R0): base で作り直した fp_ll_mean が既存の特徴表 (float32) と相対 2e-6 以内、fp_ll_max は |Δ| <= 1e-3。順位が動いた行数を記録 (rr の比較は p053_score の R0)。
出力: data/processed/p053/feat/<variant>/<tag>.parquet・experiments/evidence/p053-g0/feat.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p053_feat.py
"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from casmi.fp import loglik  # noqa: E402

F100 = {"t0": "data/processed/p020/f100", "t101": "data/processed/p020/f100_rs101", "t102": "data/processed/p020/f100_rs102"}
FP_MODEL = os.path.join(ROOT, "data/processed/p008/p1/pool_v1_fp6930.npy")
OUT = os.path.join(ROOT, "data/processed/p053/feat")
EV = os.path.join(ROOT, "experiments/evidence/p053-g0")
FPC = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]
VARS = ["base", "ctl", "wa", "x"]
G = {}


def fp_cols(L, w, keep, pids):
    bits = np.unpackbits(G["fpm"][pids], axis=1)[:, :L.shape[1]]
    ll = np.stack([loglik(L[j], bits) for j in range(len(L))], 1).astype(np.float64)
    df = pd.DataFrame({"fp_ll_mean": ll @ w, "fp_ll_max": ll[:, keep].max(1)})
    v = df["fp_ll_mean"].fillna(df["fp_ll_mean"].min() if df["fp_ll_mean"].notna().any() else 0)
    df["fp_ll_mean_rk"] = v.rank(ascending=False, method="min")
    df["fp_ll_mean_gap"] = v - v.max()
    df.insert(0, "pidx", pids)
    return df


def work(qid):
    pids = G["cand"][qid]
    g = G["jw"][qid]
    pos = g["qs_pos"].to_numpy()
    n = len(g)
    out = {}
    for var in VARS:
        if var in ("base", "ctl"):
            w, keep = np.full(n, 1.0 / n), np.ones(n, bool)
        else:
            w, keep = g[f"w_{var}"].to_numpy(float), g[f"stau_{var}"].to_numpy(bool)
        L = G["L"][var][pos].astype(np.float32)
        assert np.isfinite(L).all(), (qid, var)
        out[var] = fp_cols(L, w, keep, pids).assign(qid=qid)
    return out


def main():
    t0 = time.time()
    G["fpm"] = np.load(FP_MODEL)
    rep = {}
    for tag, fd in F100.items():
        d = os.path.join(ROOT, fd)
        q = pd.read_parquet(os.path.join(d, "queries.parquet")).set_index("qid")
        f = pd.read_parquet(os.path.join(d, "features_molecule.parquet"))
        f = f[f["qid"].map(q["set"]).str.startswith("J-")].reset_index(drop=True)
        jw = pd.read_parquet(os.path.join(ROOT, f"data/processed/p053/jw_{tag}.parquet"))
        nq = jw.groupby("qid").size()
        multi = sorted(nq[nq >= 2].index)
        cand = pd.read_parquet(os.path.join(d, "cand.parquet"), columns=["qid", "pidx"])
        cand = cand[cand["qid"].isin(multi)]
        G["cand"] = {k: v["pidx"].to_numpy() for k, v in cand.groupby("qid", sort=False)}
        multi = [k for k in multi if k in G["cand"]]
        G["jw"] = {k: v for k, v in jw[jw["qid"].isin(multi)].groupby("qid", sort=False)}
        G["L"] = {"base": np.load(os.path.join(d, "logits_all_avg.npy"), mmap_mode="r")}
        for var in ("ctl", "wa", "x"):
            G["L"][var] = np.load(os.path.join(ROOT, f"data/processed/p053/jlogits/{tag}/{var}.npy"), mmap_mode="r")
        new = {v: [] for v in VARS}
        with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
            for o in p.imap_unordered(work, multi, chunksize=4):
                for v in VARS:
                    new[v].append(o[v])
        key = f[["qid", "pidx"]]
        rep[tag] = {"n_multi_with_cand": len(multi)}
        for v in VARS:
            n = pd.concat(new[v], ignore_index=True)
            m = key.merge(n, on=["qid", "pidx"], how="left", validate="one_to_one")
            hit = m["fp_ll_mean"].notna().to_numpy()
            assert hit.sum() == len(n), f"{tag} {v}: 作り直した行が特徴表と対応しない"
            g = f.copy()
            for c in FPC:
                g.loc[hit, c] = m.loc[hit, c].to_numpy().astype(g[c].dtype)
            if v == "base":
                dmax = {c: float(np.nanmax(np.abs(g[c].to_numpy(float) - f[c].to_numpy(float)))) for c in FPC}
                # 特徴表は float32 (fp_ll_mean は数千 → 1 ulp ≈ 0.004)。加重の経路 (float64 の ll @ w) との差は相対 2e-6 (≈ float32 の 2 ulp) まで
                rel = float(np.nanmax(np.abs(g["fp_ll_mean"].to_numpy(float) - f["fp_ll_mean"].to_numpy(float))
                                      / np.maximum(np.abs(f["fp_ll_mean"].to_numpy(float)), 1.0)))
                rk_diff = int((g["fp_ll_mean_rk"].to_numpy() != f["fp_ll_mean_rk"].to_numpy()).sum())
                rep[tag]["identity_base"] = {"max_abs": dmax, "max_rel_fp_ll_mean": rel, "rk_diff_rows": rk_diff}
                assert rel <= 2e-6 and dmax["fp_ll_max"] <= 1e-3, f"{tag}: base の FPNet 列が既存と違う {dmax} rel {rel}"
            rep[tag][f"{v}_changed_rows"] = int((g["fp_ll_mean"].to_numpy() != f["fp_ll_mean"].to_numpy()).sum())
            os.makedirs(os.path.join(OUT, v), exist_ok=True)
            g.to_parquet(os.path.join(OUT, v, f"{tag}.parquet"), index=False)
        print(tag, json.dumps(rep[tag]), f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, "feat.json"), "w"), indent=1)
    print("DONE p053_feat", flush=True)


if __name__ == "__main__":
    main()
