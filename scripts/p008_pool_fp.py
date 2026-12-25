#!/usr/bin/env python3
"""PROP-008 P1: 候補 pool の 6,930 bit FP (公開 FPNet の bit 空間、`fp_bits.npy` で選別)。

--pool panel : pool_v1 (pidx 順) → data/processed/p008/p1/pool_v1_fp6930.npy
--pool submit: 提出用 pool (a_infer.build_pool = 全 train ∪ COCONUT、pidx 順) → data/processed/p008/p1/pool_submit_fp6930.npy
  (panel の FP を key で引き、無い key だけ計算する)
--check N    : 公開 Dataset の coco_fp.npy と、key が一致する COCONUT 構造 N 件で bit 一致率を照合 (版・SMILES 差の確認)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import N_BITS_PUB, fingerprints_pub  # noqa: E402

OUT = ROOT / "data/processed/p008/p1"
PUB = ROOT / "data/processed/p008/public"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["panel", "submit"], required=True)
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bits = np.load(PUB / "coco" / "fp_bits.npy")
    assert len(bits) == N_BITS_PUB
    t = time.time()
    if a.pool == "panel":
        pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "smiles"])
        assert (pool["pidx"].to_numpy() == np.arange(len(pool))).all()
        fp = fingerprints_pub(pool["smiles"].tolist(), bits)
        np.save(OUT / "pool_v1_fp6930.npy", fp)
        info = {"pool": "pool_v1", "n": int(len(pool)), "nbytes_row": int(fp.shape[1])}
    else:
        from casmi import a_infer

        g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                            columns=["normalized_smiles", "metric_key", "formula_rdkit", "mono_mass", "net_charge"])
        co = pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet")
        pool = a_infer.build_pool(g, co)
        pv = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles"])
        pfp = np.load(OUT / "pool_v1_fp6930.npy")
        pos = pd.Series(np.arange(len(pv)), index=pv["key"]).reindex(pool["key"]).to_numpy()
        same = ~np.isnan(pos)
        same[same] = pv["smiles"].to_numpy()[pos[same].astype(np.int64)] == pool["smiles"].to_numpy()[same]
        fp = np.zeros((len(pool), pfp.shape[1]), np.uint8)
        fp[same] = pfp[pos[same].astype(np.int64)]
        if (~same).any():
            fp[~same] = fingerprints_pub(pool["smiles"].to_numpy()[~same].tolist(), bits)
        np.save(OUT / "pool_submit_fp6930.npy", fp)
        info = {"pool": "submit", "n": int(len(pool)), "reused_from_panel": int(same.sum()), "computed": int((~same).sum())}
    zero = fp.sum(1) == 0  # 小分子 (CN 等) は選別 bit が全て 0 になりうる — 割合で検査
    info["zero_rows"] = int(zero.sum())
    assert zero.mean() < 1e-3, f"FP が全ゼロの行が多すぎる: {zero.sum()}"
    if a.check:
        cm = pickle.load(open(PUB / "coco" / "coco_meta.pkl", "rb"))
        cfp = np.load(PUB / "coco" / "coco_fp.npy", mmap_mode="r")
        ck = pd.Series(np.arange(len(cm["keys"])), index=pd.Index(cm["keys"]))
        ck = ck[~ck.index.duplicated()]
        # 公開側の key は InChIKey14、こちらは metric key (多くは IK14 と一致)。SMILES の一致した行だけで照合
        ours = pool.reset_index(drop=True)
        m = ck.reindex(ours["key"]).to_numpy()
        idx = np.nonzero(~np.isnan(m))[0]
        rng = np.random.default_rng(0)
        idx = rng.choice(idx, size=min(a.check, len(idx)), replace=False)
        A = np.unpackbits(fp[idx], axis=1)[:, :N_BITS_PUB]
        B = np.unpackbits(np.asarray(cfp[m[idx].astype(np.int64)]), axis=1)[:, :N_BITS_PUB]
        smi_same = np.array([cm["smiles"][int(j)] == s for j, s in zip(m[idx], ours["smiles"].to_numpy()[idx])])
        eq = (A == B).all(1)
        info["check"] = {"n": int(len(idx)), "row_exact": round(float(eq.mean()), 4),
                         "bit_agree": round(float((A == B).mean()), 6),
                         "smiles_same_frac": round(float(smi_same.mean()), 4),
                         "row_exact_when_smiles_same": round(float(eq[smi_same].mean()), 4) if smi_same.any() else None}
    info["sec"] = round(time.time() - t)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    json.dump(info, open(OUT / f"pool_fp_{a.pool}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
