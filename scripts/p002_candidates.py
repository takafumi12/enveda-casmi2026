#!/usr/bin/env python3
"""PROP-002 #1: pool_v1 (panel 別 pool の和集合 + 許可規則) と、query ごとの ±10 ppm 窓の候補表。

pool_v1 = 学習 fold (0-4) 構造 ∪ COCONUT ∪ J 構造。J 構造の行には `j_group` (その J group id) を持たせ、
**その group を正解とする panel の query だけ**が候補に入れてよい (§2.2)。COCONUT/学習 fold にもある J 構造は
j_group = −1 (全 query が使える — COCONUT に載っているので test でも到達可能)。
`j_group` は候補の許可判定にだけ使い、特徴には入れない (由来の漏れ禁止)。

出力:
  data/processed/candidate_db/pool_v1/pool.parquet  pidx / key / smiles / formula / mass / j_group
  data/processed/candidate_db/pool_v1/fp.npy         ECFP4 2048 packed uint64 [n_pool, 32]
  data/processed/p002/cand.parquet                   qid / pidx / is_truth / dppm (分子内 spectrum の最小 |Δppm|)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.fp import fingerprints  # noqa: E402
from casmi.pool import (SPLIT_DIR, WINDOW_PPM, MassIndex, load_split, merge_pools, neutral_mass,  # noqa: E402
                        structures_from_groups, train_structures, truth_keyset)

POOL_DIR = ROOT / "data" / "processed" / "candidate_db" / "pool_v1"
P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data" / "processed" / "p002"))  # 別版の再現用に差し替え可


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coconut", required=True)
    a = ap.parse_args()
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    g, _, _ = load_split()
    tr = train_structures().assign(j_group=-1)
    coco = pd.read_parquet(a.coconut)
    assert len(coco) > 100_000
    coco = coco[["key", "smiles", "formula", "mass"]].assign(group_id=-1, j_group=-1)
    jst = structures_from_groups(g[g["fold"] == "J"])
    jst["j_group"] = jst["group_id"]
    pool = merge_pools(tr, coco, jst).reset_index(drop=True)
    pool.insert(0, "pidx", np.arange(len(pool), dtype=np.int64))
    pool = pool.drop(columns=["group_id"])
    print(f"pool_v1 {len(pool):,} (学習 fold {len(tr):,} / COCONUT {len(coco):,} / J のみ {int((pool['j_group'] >= 0).sum()):,})",
          flush=True)
    fp_path = POOL_DIR / "fp.npy"
    fp = fingerprints(pool["smiles"].tolist())
    np.save(fp_path, fp)
    pool.to_parquet(POOL_DIR / "pool.parquet", index=False)

    q = pd.read_parquet(P002 / "queries.parquet")
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    qs = qs.merge(meta, on="row", how="left")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    assert qs["m"].notna().all()
    idx = MassIndex(pool)
    key_arr = pool["key"].to_numpy()
    jg = pool["j_group"].to_numpy()
    qg = q.set_index("qid")
    out = []
    for qid, s in qs.groupby("qid", sort=True):
        m = s["m"].to_numpy()
        w = idx.window(m)
        own = qg.at[qid, "group_id"]
        is_panel_j = qg.at[qid, "set"].startswith("J-")
        allow = (jg[w] < 0) | ((jg[w] == own) & is_panel_j)
        w = w[allow]
        tk = truth_keyset(qg.at[qid, "truth_smiles"])
        dppm = (np.abs(idx.mass[w][:, None] - m[None, :]) / m[None, :] * 1e6).min(1)
        out.append(pd.DataFrame({"qid": qid, "pidx": w, "is_truth": np.isin(key_arr[w], list(tk)),
                                 "dppm": dppm.astype(np.float32)}))
    cand = pd.concat(out, ignore_index=True)
    cand.to_parquet(P002 / "cand.parquet", index=False)
    st = cand.groupby("qid").agg(n=("pidx", "size"), t=("is_truth", "any")).join(qg["set"])
    summ = st.groupby("set").agg(n_q=("n", "size"), cand_med=("n", "median"), cand_p90=("n", lambda x: x.quantile(.9)),
                                 recall_window=("t", "mean"))
    print(summ)
    meta_out = {"n_pool": len(pool), "n_train": len(tr), "n_coconut": len(coco), "window_ppm": WINDOW_PPM,
                "coconut": str(a.coconut), "split_sha": json.load(open(SPLIT_DIR / "meta.json"))["split_sha"],
                "summary": summ.reset_index().to_dict("records")}
    json.dump(meta_out, open(POOL_DIR / "meta.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
