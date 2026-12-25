#!/usr/bin/env python3
"""PROP-039 提出経路の parity (配線の対照): 提出 NB と同じ関数で、panel の成果物を再現できるか。

1. casmi.dreams.fp_logits (test 形式の表 → D の logits) を J の t0 query spectrum (train.parquet の生 peak) に当て、
   p038_head.py が書いた logits_d1_s0_e2.npy と比べる (NaN 行の一致・値の差)
2. casmi.channels.features.dreams_fp_features を J の分子 (無作為 300) に当て、p039_dfeat.py の dfeat_X_t0.parquet と比べる
出力: experiments/evidence/p039-nb/parity.json
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p039_parity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.channels.features import DFP, dreams_fp_features  # noqa: E402
from casmi.dreams import fp_logits  # noqa: E402

OUT = ROOT / "experiments/evidence/p039-nb"
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    isj = q["set"].reindex(qs["qid"]).str.startswith("J-").to_numpy()
    jj = np.nonzero(isj)[0]
    rows = qs["row"].to_numpy()[jj]
    tab = pq.read_table(ROOT / "data/raw/train.parquet", columns=COLS).take(pa_idx(rows)).to_pandas()
    L, st = fp_logits(tab, str(ROOT / "data/processed/p038/head/d1_s0_e2.pt"), "cuda")
    ref = np.load(ROOT / "data/processed/p038/logits_d1_s0_e2.npy", mmap_mode="r")[jj].astype(np.float32)
    nan_eq = bool(np.array_equal(np.isnan(L[:, 0]), np.isnan(ref[:, 0])))
    ok = ~np.isnan(ref[:, 0])
    d = np.abs(L[ok] - ref[ok])
    r1 = {"n_rows": int(len(jj)), "n_with_d": int(ok.sum()), "nan_rows_equal": nan_eq, "max_abs": float(d.max()),
          "mean_abs": float(d.mean()), "stats": st}
    print("1 fp_logits", r1, flush=True)
    assert nan_eq and d.mean() < 0.005, r1  # bf16 の batch 組成による差 (bs 512 で平均 0.0006)

    # 2. dfp の式
    df = pd.read_parquet(ROOT / "data/processed/p039/dfeat_X_t0.parquet")
    cand = pd.read_parquet(ROOT / "data/processed/p002/cand.parquet", columns=["qid", "pidx"])
    fpm = np.load(ROOT / "data/processed/p008/p1/pool_v1_fp6930.npy", mmap_mode="r")
    full = np.load(ROOT / "data/processed/p038/logits_d1_s0_e2.npy", mmap_mode="r")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    jq = sorted(x for x in q.index if x.startswith("J-") and x in pos)
    rng = np.random.default_rng(0)
    worst = 0.0
    for qid in rng.choice(jq, 300, replace=False):
        pids = cand.loc[cand["qid"] == qid, "pidx"].to_numpy()
        f = dreams_fp_features(full[pos[qid]].astype(np.float32), np.unpackbits(fpm[pids], axis=1)[:, :full.shape[1]])
        g = df[df["qid"] == qid].set_index("pidx").reindex(pids)
        for k in DFP:
            a, b = np.asarray(f[k], float), g[k].to_numpy(float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), (qid, k)
            if (~np.isnan(a)).any():
                worst = max(worst, float(np.nanmax(np.abs(a - b))))
    r2 = {"n_mol": 300, "max_abs_diff": worst}
    print("2 dreams_fp_features", r2, flush=True)
    assert worst < 1e-3, r2
    json.dump({"fp_logits": r1, "dfp": r2}, open(OUT / "parity.json", "w"), ensure_ascii=False, indent=1)
    print("DONE p039 parity")


def pa_idx(rows):
    import pyarrow as pa
    return pa.array(rows, pa.int64())


if __name__ == "__main__":
    main()
