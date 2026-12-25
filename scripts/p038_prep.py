#!/usr/bin/env python3
"""PROP-038: DreaMS の入力 (src/casmi/dreams.py の preprocess、100 peak + precursor token) を train の全行について作る。

D を付ける行 = 正イオン かつ precursor_mz ≤ 1000 かつ peak がある (ssl_model の学習範囲 DataFormatA、§2.2 B2)。それ以外は idx = −1。
出力: data/processed/p038/spec100.npy (float32 [n_ok, 101, 2]) / row2idx.npy (int32 [n_train_rows]、train.parquet の行番号 → spec の位置) /
      prep.json (件数: 負イオン・> 1000・peak なし・m/z > 1000 の peak を持つ行)

  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p038_prep.py
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.dreams import N_PEAKS, preprocess  # noqa: E402

OUT = ROOT / "data/processed/p038"
COLS = ["ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def one_group(g):
    f = pq.ParquetFile(ROOT / "data/raw/train.parquet")
    t = f.read_row_group(g, columns=COLS)
    mode = t["ionization_mode"].to_numpy(zero_copy_only=False)
    prec = t["precursor_mz"].to_numpy()
    mzs = t["ms2_mzs"].to_pylist()
    its = t["ms2_normalized_intensities"].to_pylist()
    n = len(prec)
    arr = np.zeros((n, N_PEAKS + 1, 2), np.float32)
    ok = np.zeros(n, bool)
    st = {"neg": 0, "prec_gt1000": 0, "empty": 0, "has_peak_gt1000": 0}
    for i in range(n):
        if mode[i] != "positive":
            st["neg"] += 1
            continue
        if not (prec[i] <= 1000):
            st["prec_gt1000"] += 1
            continue
        x = preprocess(mzs[i], its[i], prec[i])
        if x is None:
            st["empty"] += 1
            continue
        st["has_peak_gt1000"] += int((x[1:, 0] > 1000).any())
        arr[i], ok[i] = x, True
    return g, n, arr[ok], ok, st


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(ROOT / "data/raw/train.parquet")
    G = f.metadata.num_row_groups
    with Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        res = sorted(p.map(one_group, range(G)), key=lambda r: r[0])
    n_rows = sum(r[1] for r in res)
    assert n_rows == f.metadata.num_rows
    ok = np.concatenate([r[3] for r in res])
    spec = np.concatenate([r[2] for r in res])
    row2idx = np.full(n_rows, -1, np.int32)
    row2idx[ok] = np.arange(ok.sum(), dtype=np.int32)
    assert len(spec) == ok.sum() > 0 and np.isfinite(spec).all()
    np.save(OUT / "spec100.npy", spec)
    np.save(OUT / "row2idx.npy", row2idx)
    st = {k: int(sum(r[4][k] for r in res)) for k in res[0][4]}
    st.update(n_rows=int(n_rows), n_ok=int(ok.sum()), n_peaks=N_PEAKS)
    json.dump(st, open(OUT / "prep.json", "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
