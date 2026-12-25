#!/usr/bin/env python3
"""PROP-053: query の全 spectrum (p002 = train・T-iso・J の 4 panel、p005_rs101・rs102 = J-alt の抽出違い) の生の量 → φ の元。

出力: data/processed/p053/phi.parquet (row = train.parquet の行番号、adduct・ionization_mode・instrument_type・n_peaks・ent・pfrac・bpr・ce)
検査: 未知の adduct 0、n_peaks = 0 の行数を記録 (全体の 1% 以下を assert)、φ が全部有限。
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p053_phi.py
"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p053_common import KNOWN, row_phi  # noqa: E402

QDIRS = ["data/processed/p002", "data/processed/p005_rs101", "data/processed/p005_rs102"]
OUT = os.path.join(ROOT, "data/processed/p053")
EV = os.path.join(ROOT, "experiments/evidence/p053-tune")
G = {}


def work(ix):
    t = G["t"]
    return [row_phi(t["ms2_mzs"][i], t["ms2_normalized_intensities"][i], float(t["precursor_mz"][i]), t["collision_energy_ev"][i])
            for i in ix]


def main():
    t0 = time.time()
    rows = np.unique(np.concatenate([pd.read_parquet(os.path.join(ROOT, d, "query_spectra.parquet"))["row"].to_numpy()
                                     for d in QDIRS]))
    tab = pq.read_table(os.path.join(ROOT, "data/raw/train.parquet"),
                        columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "collision_energy_ev"]).take(rows)
    G["t"] = {c: tab.column(c).to_pylist() for c in tab.column_names}
    del tab
    print(f"読み込み {len(rows):,} 行 {time.time() - t0:.0f}s", flush=True)
    chunks = np.array_split(np.arange(len(rows)), 64)
    with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        res = [r for part in p.map(work, chunks) for r in part]
    ph = pd.DataFrame(res)
    ph.insert(0, "row", rows.astype(np.int64))
    meta = pd.read_parquet(os.path.join(ROOT, "data/processed/train_meta.parquet"),
                           columns=["row", "adduct", "ionization_mode", "instrument_type"])
    ph = ph.merge(meta, on="row", how="left", validate="one_to_one")
    unk = sorted(set(ph["adduct"].astype(str)) - KNOWN)
    assert not unk, f"未知の adduct {unk}"
    assert np.isfinite(ph[["n_peaks", "ent", "pfrac", "bpr"]].to_numpy(float)).all()
    n0 = int((ph["n_peaks"] == 0).sum())
    assert n0 <= 0.01 * len(ph), f"peak 0 本の行が多い {n0}"
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(EV, exist_ok=True)
    ph.to_parquet(os.path.join(OUT, "phi.parquet"), index=False)
    rep = dict(n_rows=len(ph), n_peaks0=n0, ce_missing=float(ph["ce"].isna().mean()),
               n_peaks_median_by_adduct=ph.groupby("adduct")["n_peaks"].median().to_dict(), sec=round(time.time() - t0))
    json.dump(rep, open(os.path.join(EV, "phi.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    print("DONE p053_phi", flush=True)


if __name__ == "__main__":
    main()
