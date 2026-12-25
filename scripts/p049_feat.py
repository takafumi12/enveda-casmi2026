#!/usr/bin/env python3
"""PROP-049: F100 の特徴表 (J の行) の FPNet 4 列だけを、選んだ spectrum の logits で作り直す。

他の列 (library・analog・MetFrag ほか) は既存の data/processed/p020/f100*/features_molecule.parquet のまま (全 spectrum)。
FPNet 4 列 (fp_ll_mean・fp_ll_max・fp_ll_mean_rk・fp_ll_mean_gap) は src/casmi/channels/features.py の unit_features と
同じ式・同じ候補の並び (cand.parquet の順) で計算する (共有ファイルは編集しない)。
変種: base (既存の logits_all_avg = identity 検査用) / ctl / apos / amh (scripts/p049_logits.py の出力)。
検査 (R0): base で作り直した露出分子の 4 列が既存の特徴表とビット一致。
出力: data/processed/p049/feat/<variant>/<tag>.parquet (J の行だけ、列は既存と同じ)
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p049_feat.py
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
OUT = os.path.join(ROOT, "data/processed/p049/feat")
EV = os.path.join(ROOT, "experiments/evidence/p049-g0")
FPC = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]
VARS = ["base", "ctl", "apos", "amh"]
G = {}


def fp_cols(L, pids):
    """features.py の unit_features の FPNet 部分と MAIN の _rk・_gap と同じ式。L: [ns, n_bits] float32、pids: cand の順。"""
    bits = np.unpackbits(G["fpm"][pids], axis=1)[:, :L.shape[1]]
    ll = np.stack([loglik(L[j], bits) for j in range(len(L))], 1)
    df = pd.DataFrame({"fp_ll_mean": ll.mean(1), "fp_ll_max": ll.max(1)})
    v = df["fp_ll_mean"].fillna(df["fp_ll_mean"].min() if df["fp_ll_mean"].notna().any() else 0)
    df["fp_ll_mean_rk"] = v.rank(ascending=False, method="min")
    df["fp_ll_mean_gap"] = v - v.max()
    df.insert(0, "pidx", pids)
    return df


def work(qid):
    pids = G["cand"][qid]
    g = G["sel"][qid]
    out = {}
    for var in VARS:
        if var in ("base", "ctl"):
            pos = g["qs_pos"].to_numpy()
        else:
            pos = g.loc[g[f"keep_{var}"], "qs_pos"].to_numpy()
        L = G["L"][var][pos].astype(np.float32)
        assert np.isfinite(L).all(), (qid, var)
        out[var] = fp_cols(L, pids).assign(qid=qid)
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
        sel = pd.read_parquet(os.path.join(ROOT, f"data/processed/p049/sel_{tag}.parquet")).sort_values("qs_pos")
        ex = sel.groupby("qid").apply(lambda x: (~x["keep_apos"]).any() or (~x["keep_amh"]).any())
        exp_q = sorted(ex[ex].index)
        cand = pd.read_parquet(os.path.join(d, "cand.parquet"), columns=["qid", "pidx"])
        cand = cand[cand["qid"].isin(exp_q)]
        G["cand"] = {k: v["pidx"].to_numpy() for k, v in cand.groupby("qid", sort=False)}
        G["sel"] = {k: v for k, v in sel[sel["qid"].isin(exp_q)].groupby("qid", sort=False)}
        G["L"] = {"base": np.load(os.path.join(d, "logits_all_avg.npy"), mmap_mode="r")}
        for var in ("ctl", "apos", "amh"):
            G["L"][var] = np.load(os.path.join(ROOT, f"data/processed/p049/logits/{tag}/{var}.npy"), mmap_mode="r")
        assert set(G["cand"]) == set(exp_q), f"{tag}: 露出分子の候補が無い"
        new = {v: [] for v in VARS}
        with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
            for o in p.imap_unordered(work, exp_q, chunksize=4):
                for v in VARS:
                    new[v].append(o[v])
        key = f[["qid", "pidx"]]
        rep[tag] = {"n_exposed": len(exp_q)}
        for v in VARS:
            n = pd.concat(new[v], ignore_index=True)
            m = key.merge(n, on=["qid", "pidx"], how="left", validate="one_to_one")
            hit = m["fp_ll_mean"].notna().to_numpy()
            assert hit.sum() == len(n), f"{tag} {v}: 作り直した行が特徴表と対応しない ({hit.sum()} vs {len(n)})"
            g = f.copy()
            for c in FPC:
                g.loc[hit, c] = m.loc[hit, c].to_numpy().astype(g[c].dtype)
            if v == "base":
                nd = {c: int((g[c].to_numpy() != f[c].to_numpy()).sum()) for c in FPC}
                rep[tag]["identity_base_diff_rows"] = nd
                assert sum(nd.values()) == 0, f"{tag}: base で作り直した FPNet 列が既存と違う {nd} (R0 不通過)"
                continue
            rep[tag][f"{v}_changed_rows"] = int((g["fp_ll_mean"].to_numpy() != f["fp_ll_mean"].to_numpy()).sum())
            os.makedirs(os.path.join(OUT, v), exist_ok=True)
            g.to_parquet(os.path.join(OUT, v, f"{tag}.parquet"), index=False)
        print(tag, json.dumps(rep[tag]), f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, "feat.json"), "w"), indent=1)
    print("DONE p049_feat", flush=True)


if __name__ == "__main__":
    main()
