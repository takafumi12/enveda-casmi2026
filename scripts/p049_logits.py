#!/usr/bin/env python3
"""PROP-049: F100 (fp_{single,merged}_all_s{7,17}) の J の logits を、選んだ spectrum だけで作り直す。

露出分子 (apos か amh で 1 行以上外れる分子) だけを計算し、それ以外の行は既存の logits_all_avg.npy をそのまま写す。
変種 (data/processed/p049/logits/<tag>/<variant>.npy、query_spectra の行順、float16):
  ctl  = 露出分子を全行で作り直した基準 (同じ計算経路の対照。arm との差は選択だけになる)
  apos / amh = 露出分子を選んだ行だけで作り直す (merged の 1 本も選んだ行から)。外した行は NaN
平均の作り方は scripts/p020_post.sh と同じ: s7・s17 を各 float16 に丸めてから float32 で平均 → float16。
検査: 露出していない分子の行は 3 変種とも既存とビット一致 / 選んだ行は有限で非ゼロ / ctl − 既存の差を記録。
  CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p049_logits.py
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
from casmi.channels.pubfp import N_BITS_PUB, load_pair, pair_logits  # noqa: E402

F100 = {"t0": "data/processed/p020/f100", "t101": "data/processed/p020/f100_rs101", "t102": "data/processed/p020/f100_rs102"}
FPD = os.path.join(ROOT, "data/processed/p008/fpnet")
OUT = os.path.join(ROOT, "data/processed/p049/logits")
EV = os.path.join(ROOT, "experiments/evidence/p049-g0")
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]


def main():
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    nets = {s: load_pair(f"{FPD}/fp_single_all_s{s}.pt", f"{FPD}/fp_merged_all_s{s}.pt", dev) for s in (7, 17)}
    rep = {"device": dev}
    for tag, fd in F100.items():
        sel = pd.read_parquet(os.path.join(ROOT, f"data/processed/p049/sel_{tag}.parquet"))
        base = np.load(os.path.join(ROOT, fd, "logits_all_avg.npy"))
        exp_q = sel.groupby("qid").apply(lambda g: (~g["keep_apos"]).any() or (~g["keep_amh"]).any())
        exp_q = list(exp_q[exp_q].index)
        se = sel[sel["qid"].isin(exp_q)]
        urows = np.unique(se["row"].to_numpy())
        tr = pq.read_table(os.path.join(ROOT, "data/raw/train.parquet"), columns=COLS).take(urows).to_pandas()
        tr.index = urows
        out = {}
        for var, col in (("ctl", None), ("apos", "keep_apos"), ("amh", "keep_amh")):
            L = base.copy()
            groups, pos = [], []
            for qid, g in se.groupby("qid", sort=False):
                k = g if col is None else g[g[col]]
                groups.append(tr.loc[k["row"].to_numpy()])
                pos.append(k["qs_pos"].to_numpy())
                if col is not None:
                    L[g.loc[~g[col], "qs_pos"].to_numpy()] = np.nan
            per = {}
            for s in (7, 17):
                o, st = pair_logits(groups, nets[s], dev)
                per[s] = o.astype(np.float16)
                rep.setdefault(tag, {})[f"{var}_s{s}_stats"] = st
            avg = ((per[7].astype(np.float32) + per[17].astype(np.float32)) / 2).astype(np.float16)
            L[np.concatenate(pos)] = avg
            # 露出していない分子は既存とビット一致
            other = np.setdiff1d(np.arange(len(base)), se["qs_pos"].to_numpy())
            assert np.array_equal(L[other].view(np.uint16), base[other].view(np.uint16)), f"{tag} {var}: 露出外の行が変わった"
            kept = np.concatenate(pos)
            assert np.isfinite(L[kept].astype(np.float32)).all() and (np.abs(L[kept].astype(np.float32)).sum(1) > 0).mean() > 0.99, \
                f"{tag} {var}: 選んだ行の logits が非有限か 0"
            os.makedirs(os.path.join(OUT, tag), exist_ok=True)
            np.save(os.path.join(OUT, tag, f"{var}.npy"), L)
            out[var] = L
            print(f"{tag} {var}: 分子 {len(groups):,} 行 {len(kept):,} {time.time() - t0:.0f}s", flush=True)
        # 計算経路の対照: ctl − 既存 (露出分子の全行)
        ix = se["qs_pos"].to_numpy()
        a, b = out["ctl"][ix].astype(np.float32), base[ix].astype(np.float32)
        rep[tag].update(n_exposed_mol=len(exp_q), n_exposed_rows=int(len(ix)),
                        ctl_vs_base_exact_frac=float((out["ctl"][ix].view(np.uint16) == base[ix].view(np.uint16)).mean()),
                        ctl_vs_base_max_abs=float(np.abs(a - b).max()), ctl_vs_base_mean_abs=float(np.abs(a - b).mean()))
        print(tag, json.dumps({k: v for k, v in rep[tag].items() if not k.endswith("stats")}), flush=True)
    os.makedirs(EV, exist_ok=True)
    rep["sec"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(EV, "logits.json"), "w"), indent=1)
    print("DONE p049_logits", flush=True)


if __name__ == "__main__":
    main()
