#!/usr/bin/env python3
"""PROP-039: D (DreaMS fine-tune) の logits から fp_ll 系の特徴を作る / OOF の融合で FP 単独の MRR を測る (G1 の α*)。

p002_features.py の setup と _logits をそのまま使い (候補・行の対応・OOF の half の選び方が F100 の表と同じになる)、
FP の部分だけを計算する。D を付けない spectrum (logits が NaN) は分子の平均から外し、付く spectrum が無い分子は NaN。

  --mode dfeat: dfp_ll_mean・dfp_ll_max・dfp_ll_mean_rk・dfp_ll_mean_gap (rk・gap は features.unit_features と同じ式)。
                D の logits は学習行 = --d-half の 2 本 (OOF: 自 group と逆の half)、J = --d-full。
                --perm で D の logits を同じ set・同じ fold の分子間で並べ替えた null (X_perm、§2.2) を作る
  --mode fuse:  学習 fold の分子 (set train、正解を含む) の fp_ll_mean の正解順位から FP 単独 MRR@25 を α ごとに。
                spectrum の logits = (1−α)·F_oof + α·D_oof (D の無い spectrum は F_oof)。F_oof は CASMI_FPNET_QS_LOGITS (A' の half)

  CASMI_P002_DIR=data/processed/p020/f100 CASMI_FPNET_QS_LOGITS=<A' h0>,<A' h1> CASMI_FPNET_J_LOGITS=<F100 avg> \
  CASMI_FP_MODEL=data/processed/p008/p1/pool_v1_fp6930.npy CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
    .venv/bin/python scripts/p039_dfeat.py --mode dfeat --d-half <h0>,<h1> --d-full <full> --out <parquet>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import p002_features as pf  # noqa: E402
from casmi.fp import loglik  # noqa: E402
from casmi.oof import oof_half  # noqa: E402

G = pf.G
A = {}


def d_logits(qid, rows):
    """D の logits [len(rows), nbits] (NaN 行 = D 無し)。J は全量、学習行は自 group と逆の half (p002_features と同じ規則)。"""
    p = G["qs_pos"][qid]
    rr = G["qs_rows"][p]
    o = pd.Series(np.arange(len(p)), index=rr).reindex(rows).to_numpy()
    assert not np.isnan(o).any()
    ix = A["perm_ix"].get(qid, p)[o.astype(np.int64)] if A["perm"] else p[o.astype(np.int64)]
    info = G["q"].loc[qid]
    if info["set"].startswith("J-"):
        return A["Dfull"][ix].astype(np.float32)
    h = int(oof_half(info["group_id"], 0))
    return A["Dh"][1 - h][ix].astype(np.float32)


def ll_feats(L, pids):
    ok = ~np.isnan(L[:, 0])
    nc = len(pids)
    if not ok.any():
        return {k: np.full(nc, np.nan) for k in ("dfp_ll_mean", "dfp_ll_max", "dfp_ll_mean_rk", "dfp_ll_mean_gap")}
    bits = np.unpackbits(G["fp_model"][pids], axis=1)[:, :L.shape[1]]
    ll = np.stack([loglik(L[j], bits) for j in np.nonzero(ok)[0]], 1)
    v = pd.Series(ll.mean(1))
    return {"dfp_ll_mean": v.to_numpy(), "dfp_ll_max": ll.max(1),
            "dfp_ll_mean_rk": v.rank(ascending=False, method="min").to_numpy(), "dfp_ll_mean_gap": (v - v.max()).to_numpy()}


def work_dfeat(qid):
    c = G["cand"][qid]
    rows = G["rows_of"][qid]
    D = d_logits(qid, rows)
    f = ll_feats(D, c["pidx"].to_numpy())
    df = pd.DataFrame(f)
    if A["bitdis"]:  # PROP-039 X_conf: D を付けた spectrum での |σ(F) − σ(D)| の bit 平均の分子平均 (分子単位の定数)
        ok = ~np.isnan(D[:, 0])
        if ok.any():
            F = pf._logits(qid, rows)[ok]
            sg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
            df["d_bitdis"] = float(np.abs(sg(F) - sg(D[ok])).mean())
        else:
            df["d_bitdis"] = np.nan
    df.insert(0, "pidx", c["pidx"].to_numpy())
    df.insert(0, "unit", qid)
    df.insert(0, "qid", qid)
    return df


def work_fuse(qid):
    c = G["cand"][qid]
    rows = G["rows_of"][qid]
    F = pf._logits(qid, rows)
    D = d_logits(qid, rows)
    ok = ~np.isnan(D[:, 0])
    pids = c["pidx"].to_numpy()
    bits = np.unpackbits(G["fp_model"][pids], axis=1)[:, :F.shape[1]]
    truth = c["is_truth"].to_numpy()
    out = {"qid": qid, "fold": G["q"].at[qid, "fold"], "hasd": bool(ok.any())}
    for a in A["alphas"]:
        Z = F.copy()
        Z[ok] = (1 - a) * F[ok] + a * D[ok]
        ll = np.stack([loglik(Z[j], bits) for j in range(len(rows))], 1).mean(1)
        r = (ll[~truth] >= ll[truth].max()).sum() + 1  # 同点は悲観的
        out[f"rr_{a}"] = 1.0 / r if r <= 25 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dfeat", "fuse"])
    ap.add_argument("--d-half", required=True, help="D の half 0,1 の logits (query_spectra の行順)")
    ap.add_argument("--d-full", default="", help="J に使う全量 D の logits (dfeat のみ)")
    ap.add_argument("--alphas", default="0,0.1,0.25,0.5")
    ap.add_argument("--perm", action="store_true")
    ap.add_argument("--bitdis", action="store_true", help="X_conf 用の d_bitdis 列も出す (F の logits が要る: J は CASMI_FPNET_J_LOGITS)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = time.time()
    pf.setup("molecule")
    assert "Lqs_h" in G and "fp_model" in G, "CASMI_FPNET_QS_LOGITS・CASMI_FP_MODEL が要る"
    n = len(G["qs_rows"])
    A["Dh"] = [np.load(p, mmap_mode="r") for p in a.d_half.split(",")]
    assert len(A["Dh"]) == 2 and all(len(x) == n for x in A["Dh"])
    if a.mode == "dfeat":
        A["Dfull"] = np.load(a.d_full, mmap_mode="r")
        assert len(A["Dfull"]) == n
    for x in A["Dh"] + ([A["Dfull"]] if a.mode == "dfeat" else []):
        okr = ~np.isnan(np.asarray(x[:, 0], np.float32))
        assert okr.sum() > 0.5 * n, "D の付いた行が少なすぎる"
        assert np.abs(np.asarray(x[np.nonzero(okr)[0][:2000]], np.float32)).sum() > 0, "D の logits が全ゼロ"
    A["alphas"] = [float(x) for x in a.alphas.split(",")]
    A["perm"] = a.perm
    A["bitdis"] = a.bitdis
    if a.bitdis:
        assert "Lqs_j" in G, "--bitdis には CASMI_FPNET_J_LOGITS (J の F の logits) が要る"
    qids = sorted(G["cand"])
    if a.perm:
        # 同じ set・同じ fold の分子間で、spectrum の位置の列を丸ごと入れ替える (本数が違うので巡回で詰める)
        rng = np.random.default_rng(0)
        q = G["q"].reindex(qids)
        A["perm_ix"] = {}
        for _, grp in q.groupby(["set", "fold"]):
            ids = grp.index.to_numpy()
            src = rng.permutation(ids)
            for i, s in zip(ids, src):
                p, ps = G["qs_pos"][i], G["qs_pos"][s]
                A["perm_ix"][i] = ps[np.arange(len(p)) % len(ps)]
    if a.mode == "fuse":
        qids = [x for x in qids if G["q"].at[x, "set"] == "train" and G["cand"][x]["is_truth"].any()]
    print(f"setup {time.time() - t:.0f}s / query {len(qids):,}", flush=True)
    fn = work_dfeat if a.mode == "dfeat" else work_fuse
    res = []
    with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 16))) as p:
        for i, r in enumerate(p.imap_unordered(fn, qids, chunksize=8)):
            res.append(r)
            if i % 5000 == 0:
                print(f"  {i:,} {time.time() - t:.0f}s", flush=True)
    if a.mode == "dfeat":
        df = pd.concat(res, ignore_index=True).sort_values(["qid", "unit", "pidx"]).reset_index(drop=True)
        assert df["dfp_ll_mean"].notna().mean() > 0.5, "dfp の非 NaN が半分未満"
        df.to_parquet(a.out, index=False)
        print(f"dfeat {df.shape} 非 NaN {df['dfp_ll_mean'].notna().mean():.3f} {time.time() - t:.0f}s")
    else:
        df = pd.DataFrame(res)
        df.to_parquet(a.out, index=False)
        s = {f: {k: round(float(g[k].mean()), 4) for k in df.columns if k.startswith("rr_")} | {"n": int(len(g))}
             for f, g in df.groupby("fold")}
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
