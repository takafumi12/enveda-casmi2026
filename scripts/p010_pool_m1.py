#!/usr/bin/env python3
"""PROP-010: pool_m1 = pool_v1 + M1 の PubChem 候補のうち pool_v1 に無い key (pidx は pool_v1 の後ろに追記)。

pool_v1 の pidx・key・FP はそのまま (pool_m1 の先頭 n_v1 行は pool_v1 と一致を assert)。追記する構造の SMILES は
電荷 0 の表記を優先 (同じ key の荷電種しか無ければ最初の行)。FP は pool_v1 と同じ関数:
  fp.npy      = casmi.fp.fingerprints (ECFP4 2048、analog の Tanimoto)
  fp6930.npy  = casmi.channels.pubfp.fingerprints_pub (A' の FPNet の bit 空間)
  .venv/bin/python scripts/p010_pool_m1.py --pc data/processed/p010/pc/*.parquet --out data/processed/p010/pool_m1
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import fingerprints_pub  # noqa: E402
from casmi.fp import fingerprints  # noqa: E402

V1 = ROOT / "data/processed/candidate_db/pool_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pc", nargs="+", required=True, help="p010_pubchem_cands.py の出力 (候補の表)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v1 = pd.read_parquet(V1 / "pool.parquet", columns=["pidx", "key", "smiles", "mass", "j_group"])
    assert (v1["pidx"].to_numpy() == np.arange(len(v1))).all() and not v1["key"].duplicated().any()
    pc = pd.concat([pd.read_parquet(p, columns=["key", "smiles", "charge", "mass"]) for p in a.pc], ignore_index=True)
    assert len(pc) > 0
    new = pc[~pc["key"].isin(set(v1["key"]))].assign(c0=lambda d: d["charge"] != 0)
    new = new.sort_values(["key", "c0"], kind="stable").drop_duplicates("key").sort_values("key")
    add = pd.DataFrame({"pidx": np.arange(len(v1), len(v1) + len(new)), "key": new["key"].to_numpy(),
                        "smiles": new["smiles"].to_numpy(), "mass": new["mass"].to_numpy(), "j_group": -1})
    pool = pd.concat([v1, add], ignore_index=True)
    print(f"pool_v1 {len(v1):,} + PubChem {len(add):,} = {len(pool):,} (候補行 {len(pc):,})", flush=True)
    fp_v1 = np.load(V1 / "fp.npy")
    fp6_v1 = np.load(ROOT / "data/processed/p008/p1/pool_v1_fp6930.npy")
    assert len(fp_v1) == len(v1) == len(fp6_v1)
    bits = np.load(ROOT / "data/processed/p008/public/coco/fp_bits.npy")
    fp_add = fingerprints(add["smiles"].tolist())
    fp6_add = fingerprints_pub(add["smiles"].tolist(), bits)
    assert (np.unpackbits(fp6_add, axis=1).sum(1) > 0).mean() > 0.99, "6,930 bit FP がほぼ全ゼロ"
    np.save(out / "fp.npy", np.concatenate([fp_v1, fp_add]))
    np.save(out / "fp6930.npy", np.concatenate([fp6_v1, fp6_add]))
    pool.to_parquet(out / "pool.parquet", index=False)
    json.dump({"n_v1": len(v1), "n_add": len(add), "n_pc_rows": len(pc), "sources": a.pc,
               "seconds": round(time.time() - t)}, open(out / "meta.json", "w"), ensure_ascii=False, indent=1)
    print(f"done {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
