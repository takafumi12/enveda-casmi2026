#!/usr/bin/env python3
"""PROP-008 ③: 全 train 行に公開 FPNet の前処理 (`casmi.channels.pubfp.prep_peaks`) をかけた peak store と入力メタ。

出力 data/processed/p008/pp_pub.npz:
  mz / it (float32 平坦) / off (行 offset、train.parquet の行順) / prec (float32) / ad (adduct 番号) / ins (装置族) / ce (eV、欠測 25) / mode (±1)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import ADDUCT_IX, ce_value, instr_family, prep_peaks  # noqa: E402

TRAIN = ROOT / "data/raw/train.parquet"
OUT = ROOT / "data/processed/p008/pp_pub.npz"
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]


def work(rg):
    t = pq.ParquetFile(TRAIN).read_row_group(rg, columns=COLS).to_pandas()
    mzs, its, lens = [], [], []
    for m, i, p in zip(t["ms2_mzs"], t["ms2_normalized_intensities"], t["precursor_mz"]):
        a, b = prep_peaks(m, i, float(p))
        mzs.append(a)
        its.append(b)
        lens.append(len(a))
    meta = dict(prec=t["precursor_mz"].to_numpy(np.float32),
                ad=np.array([ADDUCT_IX.get(x, ADDUCT_IX["<unk>"]) for x in t["adduct"]], np.int16),
                ins=np.array([instr_family(x) for x in t["instrument_type"]], np.int8),
                ce=np.array([ce_value(x) for x in t["collision_energy_ev"]], np.float32),
                mode=np.where(t["ionization_mode"] == "positive", 1.0, -1.0).astype(np.float32))
    return rg, (np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
                np.concatenate(its) if its else np.zeros(0, np.float32), np.array(lens, np.int64), meta)


def main():
    t0 = time.time()
    n_rg = pq.ParquetFile(TRAIN).num_row_groups
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 16))) as p:
        res = dict(p.imap_unordered(work, range(n_rg)))
    parts = [res[i] for i in range(n_rg)]
    lens = np.concatenate([x[2] for x in parts])
    off = np.zeros(len(lens) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    meta = {k: np.concatenate([x[3][k] for x in parts]) for k in parts[0][3]}
    n = len(lens)
    assert n == pq.ParquetFile(TRAIN).metadata.num_rows, n
    assert off[-1] > 0
    np.savez(OUT, mz=np.concatenate([x[0] for x in parts]), it=np.concatenate([x[1] for x in parts]), off=off, **meta)
    info = {"rows": int(n), "peaks": int(off[-1]), "empty_rows": int((lens == 0).sum()), "median_peaks": float(np.median(lens)),
            "sec": round(time.time() - t0)}
    json.dump(info, open(OUT.with_suffix(".json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
