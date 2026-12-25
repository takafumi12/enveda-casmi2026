#!/usr/bin/env python3
"""PROP-010 §2.2: 調整集合 T-alt = J-alt と同じ作り方 (scripts/make_split.py の alt 層) を fold 4 に適用した query 表。

J-alt の規則 (split_v2 meta.json の alt_layer と make_split.make_molecules):
  group: timsTOF spectrum が無い (n_tims = 0)・NP_Score ≥ 0.48・単同位体質量 ∈ [157, 1159]・非 timsTOF の適格 spectrum がある
  → np-examples の質量十分位 (mass_edges) の 10 bin に等数 1,500 (stratified_quota)
  適格 spectrum = 非 timsTOF・test の 10 adduct・|ppm| ≤ 10・label 衝突でない (+ excluded_rows を除く)
  query lib = 適格 spectrum 最多の非 timsTOF lib (同数は lib 名順)、本数 k = lognormal(中央 3, σ 0.668) ≤ 16
  mode c2 (自構造を library 参照から除く)
J-alt の統計 (順位分布など) は使わない (E6)。既存の学習 query と group が重なっても構わない (set が別)。
出力: data/processed/p010/talt/queries.parquet・query_spectra.parquet (set = "T-alt"、fold = "4")、talt.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from make_split import TEST_ADDUCTS, TIMS_LIBS, sample_k, stratified_quota  # noqa: E402

from casmi.metric import strip_stereo_smiles  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "data/processed/p010/talt"
SEED = 20261004
FOLD = "4"
N_TOTAL = 1500


def main():
    meta = json.load(open(SPLIT / "meta.json"))["alt_layer"]
    edges = np.asarray(meta["mass_edges"])
    rng = np.random.default_rng(SEED)
    rows = pd.read_parquet(SPLIT / "rows.parquet")
    ex = set(pd.read_parquet(SPLIT / "excluded_rows.parquet")["row"])
    tm = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                         columns=["row", "adduct", "precursor_error_ppm", "normalized_smiles"])
    r = rows.merge(tm, on="row")
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "np_score", "mono_mass"])
    ga = g.groupby("group_id").agg(np_score=("np_score", "max"), mono_mass=("mono_mass", "mean"))
    ga["n_tims"] = r.assign(t=r["ingest_lib"].isin(TIMS_LIBS)).groupby("group_id")["t"].sum()
    r["q_alt_ok"] = (~r["ingest_lib"].isin(TIMS_LIBS) & r["adduct"].isin(TEST_ADDUCTS)
                     & (r["precursor_error_ppm"].abs() <= 10.0) & ~r["label_conflict"] & ~r["row"].isin(ex))
    ga["q_alt"] = r.groupby("group_id")["q_alt_ok"].sum()
    ga["fold"] = r.drop_duplicates("group_id").set_index("group_id")["fold"].astype(str)
    pool = ga[(ga["fold"] == FOLD) & (ga["n_tims"] == 0) & (ga["np_score"] >= meta["np_threshold"])
              & (ga["q_alt"] > 0) & ga["mono_mass"].between(*meta["mass_range"])].copy()
    pool["mbin"] = np.digitize(pool["mono_mass"].to_numpy(), edges[1:-1])
    sizes = [int((pool["mbin"] == b).sum()) for b in range(10)]
    quota = stratified_quota(sizes, N_TOTAL)
    gids = []
    for b in range(10):
        ids = np.sort(pool.index[pool["mbin"] == b].to_numpy())
        gids.extend(rng.choice(ids, quota[b], replace=False).tolist())
    gids = sorted(int(x) for x in gids)
    ok = r[r["q_alt_ok"] & r["group_id"].isin(gids)]
    lib = (ok.groupby(["group_id", "ingest_lib"]).size().reset_index(name="n")
           .sort_values(["group_id", "n", "ingest_lib"], ascending=[True, False, True]).drop_duplicates("group_id")
           .set_index("group_id")["ingest_lib"])
    by = {k: v for k, v in ok.groupby("group_id")}
    ks = sample_k(rng, len(gids))
    mols, spec = [], []
    for gid, k in zip(gids, ks):
        cand = by[gid][by[gid]["ingest_lib"] == lib[gid]].sort_values("row")
        assert len(cand) > 0
        take = cand.iloc[np.sort(rng.choice(len(cand), min(int(k), len(cand)), replace=False))]
        truth = sorted({strip_stereo_smiles(s) for s in take["normalized_smiles"]})
        assert all(truth)
        qid = f"T-alt:T4_{gid:06d}"
        mols.append({"qid": qid, "set": "T-alt", "molecule_id": qid.split(":")[1], "group_id": gid, "fold": FOLD,
                     "query_lib": lib[gid], "truth_smiles": ",".join(truth), "n_spectra": len(take), "mode": "c2"})
        spec.extend({"qid": qid, "row": int(x)} for x in take["row"])
    q, qs = pd.DataFrame(mols), pd.DataFrame(spec)
    assert not qs["row"].isin(ex).any(), "excluded_rows が query に混入"
    OUT.mkdir(parents=True, exist_ok=True)
    q.to_parquet(OUT / "queries.parquet", index=False)
    qs.to_parquet(OUT / "query_spectra.parquet", index=False)
    info = {"fold": FOLD, "group_pool": int(len(pool)), "bin_sizes": sizes, "quota": quota, "n": len(q),
            "n_spectra_median": float(q["n_spectra"].median()), "query_lib": q["query_lib"].value_counts().to_dict()}
    print(json.dumps(info, ensure_ascii=False))
    json.dump(info, open(OUT / "talt.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
