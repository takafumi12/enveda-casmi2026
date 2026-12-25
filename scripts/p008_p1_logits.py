#!/usr/bin/env python3
"""PROP-008 P1: 全 query (学習分子 + panel) の spectrum に公開 FPNet 対の logits を付ける。

spectrum j の logits = 0.5·(single_j + merged(分子))、分子 = qid (query_spectra の qid ごとの spectrum 集合)。
同じ train 行が複数の query に入ることがあるので、**query_spectra の行順** (qid, row の組) に揃えて保存する。
出力: data/processed/p008/p1/pub_logits_qs.npy (float16 [len(query_spectra), 6930]) / pub_logits_qs.json

  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p008_p1_logits.py
③ (自前 FPNet): --single / --merged に自前の checkpoint、--qdir に query 表の dir (p002 / p005_rs101 / p005_rs102)、--out に出力先。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import N_BITS_PUB, load_pair, pair_logits  # noqa: E402

P002 = ROOT / "data/processed/p002"
OUT = ROOT / "data/processed/p008/p1"
PUB = ROOT / "data/processed/p008/public/fpnet"
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]


def main():
    import argparse

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=str(PUB / "fp_single_s2.pt"))
    ap.add_argument("--merged", default=str(PUB / "fp_merged_m1.pt"))
    ap.add_argument("--qdir", default=str(P002))
    ap.add_argument("--out", default=str(OUT / "pub_logits_qs.npy"))
    a = ap.parse_args()
    out_path = Path(a.out)
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    qs = pd.read_parquet(Path(a.qdir) / "query_spectra.parquet").reset_index(drop=True)
    urows = np.unique(qs["row"].to_numpy())
    tr = pq.read_table(ROOT / "data/raw/train.parquet", columns=COLS).take(urows).to_pandas()
    tr.index = urows
    assert len(tr) == len(urows)
    nets = load_pair(a.single, a.merged, dev)
    L = np.zeros((len(qs), N_BITS_PUB), np.float16)
    order = qs.groupby("qid", sort=False).indices  # qid → query_spectra の位置
    qids = list(order)
    stats = {"empty_spectra": 0, "empty_merged": 0, "no_input_molecules": 0, "no_input_rows": 0}
    CH = 2000
    for s in range(0, len(qids), CH):
        chunk = qids[s:s + CH]
        pos = [order[q] for q in chunk]
        groups = [tr.loc[qs["row"].to_numpy()[p]] for p in pos]
        out, st = pair_logits(groups, nets, dev)
        for k in stats:
            stats[k] += st.get(k, 0)
        L[np.concatenate(pos)] = out.astype(np.float16)
        print(f"  {s + len(chunk):,}/{len(qids):,} 分子 {time.time() - t0:.0f}s", flush=True)
    nz = np.abs(L.astype(np.float32)).sum(1)
    stats.update(n_query_spectra=int(len(qs)), n_qid=len(qids), zero_rows=int((nz == 0).sum()), device=dev,
                 sec=round(time.time() - t0), single=a.single, merged=a.merged, qdir=a.qdir)
    # 0 行 = 分子の全 spectrum と融合 1 本がどれも prep で空 (precursor 超の peak だけ等) の分子だけに限る
    assert stats["zero_rows"] == stats["no_input_rows"], stats
    np.save(out_path, L)
    json.dump(stats, open(out_path.with_suffix(".json"), "w"), indent=1)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
