#!/usr/bin/env python3
"""PROP-053: J の F100 の logits と重みを、X (data/processed/p053/X.json) と WA (A-pos) で作る。

J の 2 本以上の分子ごとに、規格化前の重み → S_τ (p053_common)。S_τ が全行でない分子だけ、merged の 1 本を S_τ から作り直す
(single は全行、F100 の 2 対それぞれ fp16 に丸めてから float32 で平均 → fp16 = p020_post.sh・p049_logits と同じ)。
変種: ctl = X か WA で作り直す分子を keep 全部で作り直した対照 (計算経路だけの差) / wa / x。それ以外の行は logits_all_avg.npy のまま。
出力: data/processed/p053/jlogits/<tag>/{ctl,wa,x}.npy (query_spectra の行順、fp16)・data/processed/p053/jw_<tag>.parquet
      (qs_pos・qid・set・row・adduct・layer・w_x・stau_x・w_wa・stau_wa)・experiments/evidence/p053-g0/jlogits.json
検査: 作り直していない行は 3 変種とも既存とビット一致、作り直した行は有限、Σw = 1、1 本の分子は w = 1。
  CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p053_jlogits.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from casmi.channels.pubfp import load_pair  # noqa: E402
from p053_common import layer, norm_w, pair_logits_sub, raw_weights, stau  # noqa: E402

TAGS = {"t0": ("data/processed/p002", "data/processed/p020/f100"),
        "t101": ("data/processed/p005_rs101", "data/processed/p020/f100_rs101"),
        "t102": ("data/processed/p005_rs102", "data/processed/p020/f100_rs102")}
FPD = os.path.join(ROOT, "data/processed/p008/fpnet")
OUT = os.path.join(ROOT, "data/processed/p053")
EV = os.path.join(ROOT, "experiments/evidence/p053-g0")
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]


def main():
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    X = json.load(open(os.path.join(OUT, "X.json")))
    std = {"mu": np.asarray(X["phi_std"]["mu"]), "sd": np.asarray(X["phi_std"]["sd"])}
    nets = {s: load_pair(f"{FPD}/fp_single_all_s{s}.pt", f"{FPD}/fp_merged_all_s{s}.pt", dev) for s in (7, 17)}
    ph = pd.read_parquet(os.path.join(OUT, "phi.parquet"))
    rep = {"device": dev, "X": {"family": X["family"], "params": X["params"]}}
    for tag, (qd, fd) in TAGS.items():
        q = pd.read_parquet(os.path.join(ROOT, qd, "queries.parquet"))
        qs = pd.read_parquet(os.path.join(ROOT, qd, "query_spectra.parquet")).reset_index(drop=True)
        qs["qs_pos"] = np.arange(len(qs))
        s = qs.merge(q[["qid", "set"]], on="qid", how="left").merge(ph, on="row", how="left", validate="many_to_one")
        s = s[s["set"].str.startswith("J-")].sort_values("qs_pos").reset_index(drop=True)
        assert s["adduct"].notna().all()
        recs, todo = [], {"x": {}, "wa": {}}
        for qid, g in s.groupby("qid", sort=False):
            g = g.reset_index(drop=True)
            lay = layer(g)
            rec = g[["qs_pos", "qid", "set", "row", "adduct"]].assign(layer=lay)
            for v, fam, prm in (("x", X["family"], X["params"]), ("wa", "WA", {})):
                wr = raw_weights(g, fam, prm, std) if len(g) >= 2 else np.ones(1)
                k = stau(g, wr) if len(g) >= 2 else np.ones(1, bool)
                w = norm_w(wr)
                assert abs(w.sum() - 1) < 1e-9 and np.isfinite(w).all()
                rec[f"w_{v}"], rec[f"stau_{v}"] = w, k
                if not k.all():
                    todo[v][qid] = k
            recs.append(rec)
        jw = pd.concat(recs, ignore_index=True)
        base = np.load(os.path.join(ROOT, fd, "logits_all_avg.npy"))
        need = sorted(set(todo["x"]) | set(todo["wa"]))
        rows_need = np.unique(jw.loc[jw["qid"].isin(need), "row"].to_numpy())
        tr = pq.read_table(os.path.join(ROOT, "data/raw/train.parquet"), columns=COLS).take(rows_need).to_pandas()
        tr.index = rows_need
        gq = {k: v for k, v in jw[jw["qid"].isin(need)].groupby("qid", sort=False)}
        out = {}
        for v in ("ctl", "wa", "x"):
            L = base.copy()
            mols = need if v == "ctl" else sorted(todo[v])
            groups = [tr.loc[gq[m]["row"].to_numpy()] for m in mols]
            keeps = [np.ones(len(gq[m]), bool) if v == "ctl" else todo[v][m] for m in mols]
            pos = np.concatenate([gq[m]["qs_pos"].to_numpy() for m in mols]) if mols else np.zeros(0, np.int64)
            if mols:
                per = {sd_: pair_logits_sub(groups, keeps, nets[sd_], dev).astype(np.float16) for sd_ in (7, 17)}
                L[pos] = ((per[7].astype(np.float32) + per[17].astype(np.float32)) / 2).astype(np.float16)
            other = np.setdiff1d(np.arange(len(base)), pos)
            assert np.array_equal(L[other].view(np.uint16), base[other].view(np.uint16)), f"{tag} {v}: 作り直していない行が変わった"
            assert np.isfinite(L[pos].astype(np.float32)).all(), f"{tag} {v}: 非有限"
            os.makedirs(os.path.join(OUT, "jlogits", tag), exist_ok=True)
            np.save(os.path.join(OUT, "jlogits", tag, f"{v}.npy"), L)
            out[v] = L
            rep.setdefault(tag, {})[f"{v}_recomputed_mol"] = len(mols)
            print(tag, v, len(mols), f"{time.time() - t0:.0f}s", flush=True)
        ix = np.concatenate([gq[m]["qs_pos"].to_numpy() for m in need]) if need else np.zeros(0, np.int64)
        if len(ix):
            rep[tag]["ctl_vs_base_exact_frac"] = float((out["ctl"][ix].view(np.uint16) == base[ix].view(np.uint16)).mean())
            rep[tag]["ctl_vs_base_max_abs"] = float(np.abs(out["ctl"][ix].astype(np.float32) - base[ix].astype(np.float32)).max())
        m = jw.groupby("qid").agg(set=("set", "first"), layer=("layer", "first"), n=("qid", "size"),
                                  xs=("stau_x", lambda x: (~x).any()), was=("stau_wa", lambda x: (~x).any()),
                                  wmin=("w_x", "min"), wmax=("w_x", "max"))
        rep[tag]["panels"] = {p: {"n": int(len(g)), "multi": int((g["n"] >= 2).sum()), "layers": g["layer"].value_counts().to_dict(),
                                  "stau_not_all_x": int(g["xs"].sum()), "stau_not_all_wa": int(g["was"].sum()),
                                  "w_ratio_median_multi": float((g.loc[g["n"] >= 2, "wmax"] / g.loc[g["n"] >= 2, "wmin"].clip(lower=1e-12)).median())
                                  if (g["n"] >= 2).any() else None}
                              for p, g in m.groupby("set")}
        jw.to_parquet(os.path.join(OUT, f"jw_{tag}.parquet"), index=False)
        print(tag, json.dumps(rep[tag], ensure_ascii=False)[:1500], flush=True)
    os.makedirs(EV, exist_ok=True)
    rep["sec"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(EV, "jlogits.json"), "w"), ensure_ascii=False, indent=1)
    print("DONE p053_jlogits", flush=True)


if __name__ == "__main__":
    main()
