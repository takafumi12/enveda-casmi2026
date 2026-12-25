#!/usr/bin/env python3
"""PROP-039 受け手 C1 用: R1 (PubChem 専用 ranker、PROP-017) に D (DreaMS) の特徴を足して学び直す。

D の特徴 (PubChem の候補ごと、分子内):
  d2        = D を付けた spectrum の Bernoulli 対数尤度 (casmi.fp.loglik、6,930 bit) の平均 (D の無い分子は NaN)
  d2_pct    = d2 の分子内の百分位 (s2_pct と同じ向き)
  dgap2     = d2 − 分子内の最大 (gap2 と同じ)
  d2_s2_pct = d2_pct − s2_pct (F と D の食い違い)
  特徴の集合 = R1 の凍結 10 特徴 (experiments/evidence/p017-g0/features.json) + [d2_pct, dgap2, d2_s2_pct] (d2 の生値は尺度が half と全量で
  ずれるので入れない — PROP-017 G0-4 で s2 の生値を外したのと同じ理由)
logits の規則: 学習 fold (set train) は自 group と逆の half の D (OOF)、J は全量 D。
  build:  --pc <pc 表> --qdir <query_spectra の dir> --pool <fp6930 のある pool> --d-full/--d-half → <out> (表 + d2 列)
  train:  --pc <学習 fold の表 (build 済み)> → data/processed/p039/r1d/r1d_m50_s{0-4}.txt (p017_r1.train_ranker と同じ設定、J は見ない)
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p039_r1d.py build ...
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.fp import loglik  # noqa: E402
from casmi.oof import oof_half  # noqa: E402
from casmi.pubchem_rank import D2_FEATS as DFEATS, d2_features  # noqa: E402

OUTD = ROOT / "data/processed/p039/r1d"
G = {}


def work(task):
    qid, L, rows = task
    ok = ~np.isnan(L[:, 0])
    if not ok.any() or len(rows) == 0:
        return qid, np.full(len(rows), np.nan)
    bits = np.unpackbits(G["fp6930"][rows], axis=1)[:, :L.shape[1]].astype(bool)
    return qid, np.stack([loglik(L[j], bits) for j in np.nonzero(ok)[0]], 1).mean(1)


def build(a):
    pc = pd.read_parquet(a.pc)
    q = pd.read_parquet(Path(a.qdir) / "queries.parquet").set_index("qid")
    qs = pd.read_parquet(Path(a.qdir) / "query_spectra.parquet")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    Df = np.load(a.d_full, mmap_mode="r")
    Dh = [np.load(x, mmap_mode="r") for x in a.d_half.split(",")] if a.d_half else None
    assert len(Df) == len(qs) and (Dh is None or all(len(x) == len(qs) for x in Dh)), "D の logits の行数が query_spectra と違う"
    pool = pd.read_parquet(Path(a.pool) / "pool.parquet", columns=["pidx", "key"])
    pidx_of = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    pidx_of = pidx_of[~pidx_of.index.duplicated()]
    pc["pidx_d"] = pidx_of.reindex(pc["key"]).to_numpy()
    assert pc["pidx_d"].notna().all(), "PubChem の候補が pool に無い"
    G["fp6930"] = np.load(Path(a.pool) / "fp6930.npy", mmap_mode="r")
    pcg = pc.groupby("qid").indices
    tasks = []
    for qid, ix in pcg.items():
        p = pos[qid]
        if q.loc[qid, "set"].startswith("J-"):
            L = Df[p].astype(np.float32)
        else:
            assert Dh is not None, "学習 fold の表には --d-half が要る"
            L = Dh[1 - int(oof_half(q.loc[qid, "group_id"], 0))][p].astype(np.float32)
        tasks.append((qid, L, pc["pidx_d"].to_numpy(np.int64)[ix]))
    d2 = np.full(len(pc), np.nan)
    with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 16))) as pl:
        for qid, v in pl.imap_unordered(work, tasks, chunksize=32):
            d2[pcg[qid]] = v
    pc["d2"] = d2
    pc = pc.drop(columns=["pidx_d"])
    print(f"d2 の非 NaN {np.isfinite(d2).mean():.3f} / 行 {len(pc):,}", flush=True)
    assert np.isfinite(d2).mean() > 0.5
    pc.to_parquet(a.out, index=False)


def train(a):
    from p017_feat import pc_features
    from p017_r1 import EV, SEEDS, train_ranker

    feats = json.load(open(EV / "features.json"))["frozen"]["pc"] + DFEATS
    tr = d2_features(pc_features(pd.read_parquet(a.pc)))
    q = pd.read_parquet(ROOT / "data/processed/p017/data/train_q.parquet")
    assert set(q.loc[q.index.isin(tr["qid"]), "set"]) == {"train"} and not tr["qid"].str.startswith("J").any(), "学習表に J がある"
    tr = tr[tr["r2"] <= a.m]
    OUTD.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in SEEDS:
        bst = train_ranker(tr, feats, s, int(os.environ.get("CASMI_MAX_WORKERS", 16)))
        bst.save_model(str(OUTD / f"r1d_m{a.m}_s{s}.txt"))
        g = pd.Series(bst.feature_importance("gain"), index=feats)
        out[s] = {"trees": bst.num_trees(), "d_gain_share": round(float(g[DFEATS].sum() / g.sum()), 4)}
        print(f"seed {s}: {out[s]}", flush=True)
    json.dump({"features": feats, "seeds": out, "n_mol": int(tr["qid"].nunique())}, open(OUTD / f"r1d_m{a.m}_meta.json", "w"),
              ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train"])
    ap.add_argument("--pc", required=True)
    ap.add_argument("--qdir")
    ap.add_argument("--pool")
    ap.add_argument("--d-full")
    ap.add_argument("--d-half", default="")
    ap.add_argument("--out")
    ap.add_argument("--m", type=int, default=50)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else train(a)


if __name__ == "__main__":
    main()
