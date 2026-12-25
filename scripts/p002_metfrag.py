#!/usr/bin/env python3
"""PROP-002 #2: MetFrag-lite チャネル。cand.parquet の (qid, pidx) ごとに、query spectrum の説明強度割合。

断片質量は構造 (pidx) ごとに 1 回だけ計算 (data/processed/p002/metfrag_frags.pkl にキャッシュ)。
出力: data/processed/p002/metfrag.parquet  qid / pidx / mf_mean / mf_max / mf_npeak_max
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.metfrag import explained, fragment_masses, ion_masses  # noqa: E402
from casmi.spectra import Store  # noqa: E402

P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data" / "processed" / "p002"))  # 別版の再現用に差し替え可
POOL = Path(os.environ.get("CASMI_POOL_DIR", ROOT / "data" / "processed" / "candidate_db" / "pool_v1")) / "pool.parquet"  # PROP-010: pool_v1 + PubChem
G = {}


def _frag(args):
    pidx, smi = args
    return pidx, fragment_masses(smi).astype(np.float64)


def _score(task):
    """task = (qid, rows, pidx 配列)。"""
    qid, rows, pids = task
    st, frags, pos = G["store"], G["frags"], G["pos"]
    out = np.zeros((len(pids), 3), np.float32)
    specs = [(st.get(r), st.precursor_mz[r], pos[r]) for r in rows]
    for i, p in enumerate(pids):
        f = frags.get(p)
        vals, nps = [], []
        for (mz, it), pm, ps in specs:
            v, n = explained(mz.astype(np.float64), it.astype(np.float64), pm, ion_masses(f, ps))
            if np.isfinite(v):
                vals.append(v)
                nps.append(n)
        out[i] = (np.mean(vals), np.max(vals), np.max(nps)) if vals else (np.nan, np.nan, 0)
    return qid, pids, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 64)))
    a = ap.parse_args()
    cand = pd.read_parquet(P002 / "cand.parquet")
    pool = pd.read_parquet(POOL, columns=["pidx", "smiles"])
    cache = P002 / "metfrag_frags.pkl"
    frags = pickle.load(open(cache, "rb")) if cache.exists() else {}
    need = np.setdiff1d(cand["pidx"].unique(), np.fromiter(frags.keys(), np.int64, len(frags)))
    print(f"断片計算 {len(need):,} 構造 (cache {len(frags):,})", flush=True)
    t = time.time()
    if len(need):
        smi = pool.set_index("pidx").loc[need, "smiles"]
        with get_context("spawn").Pool(a.workers) as p:
            for i, (pid, f) in enumerate(p.imap_unordered(_frag, list(zip(need.tolist(), smi)), chunksize=64)):
                frags[pid] = f
                if i % 50000 == 0:
                    print(f"  {i:,} {time.time() - t:.0f}s", flush=True)
        pickle.dump(frags, open(cache, "wb"), protocol=5)
    print(f"断片 済 {time.time() - t:.0f}s", flush=True)

    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["ionization_mode"])
    G["store"], G["frags"] = Store(), frags
    G["pos"] = (meta["ionization_mode"] == "positive").to_numpy()
    rows_of = qs.groupby("qid")["row"].apply(np.asarray)
    tasks = [(qid, rows_of[qid], g["pidx"].to_numpy()) for qid, g in cand.groupby("qid", sort=True)]
    res = []
    with get_context("fork").Pool(a.workers) as p:
        for i, (qid, pids, out) in enumerate(p.imap_unordered(_score, tasks, chunksize=16)):
            res.append(pd.DataFrame({"qid": qid, "pidx": pids, "mf_mean": out[:, 0], "mf_max": out[:, 1],
                                     "mf_npeak_max": out[:, 2]}))
            if i % 5000 == 0:
                print(f"  採点 {i:,}/{len(tasks):,} {time.time() - t:.0f}s", flush=True)
    mf = pd.concat(res, ignore_index=True)
    assert len(mf) == len(cand)
    assert mf["mf_max"].fillna(0).gt(0).mean() > 0.3, "MetFrag の説明割合がほぼ全ゼロ (配線を疑う)"
    mf.to_parquet(P002 / "metfrag.parquet", index=False)
    print(mf.describe())


if __name__ == "__main__":
    main()
