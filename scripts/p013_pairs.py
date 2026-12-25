#!/usr/bin/env python3
"""PROP-013 G0-1: 同一構造で query の装置だけ違う対を作る。

fold 4 の学習 group のうち、timsTOF (enveda-180) の適格 spectrum (test の 10 adduct・|ppm| ≤ 10・label 衝突でない・
base peak ≥ 1000・excluded_rows を除く) と、非 timsTOF の適格 spectrum (同じ条件、base peak の条件なし) の両方を持つものについて、
同じ構造の query を 2 つ作る: timsTOF 側 (lib = enveda-180) と非 timsTOF 側 (lib = 適格 spectrum 最多の非 timsTOF lib、同数は名順)。
本数 k は lognormal(中央 3, σ 0.668) ≤ 16 (p002_queries と同じ) を両側で共通にし、どちらかの在庫が足りなければ少ない方に揃える。
どちらも mode c2 (自構造は library 参照から除く)。既存の学習 query (`train:t…` の c2) は「他装置の参照を持たない」分子から
選ばれていて対を作れないので使わない。
出力: data/processed/p013/pairs/queries.parquet・query_spectra.parquet (set = "T-pair"、qid = T-pair:<tims|oth>_<group>)、pairs.json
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

from make_split import TEST_ADDUCTS, TIMS_LIBS, sample_k  # noqa: E402

from casmi.metric import strip_stereo_smiles  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "data/processed/p013/pairs"
SEED = 20261005
FOLD = "4"


def main():
    rng = np.random.default_rng(SEED)
    rows = pd.read_parquet(SPLIT / "rows.parquet")
    ex = set(pd.read_parquet(SPLIT / "excluded_rows.parquet")["row"])
    tm = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                         columns=["row", "adduct", "precursor_error_ppm", "base_peak_intensity", "normalized_smiles"])
    r = rows[rows["fold"].astype(str) == FOLD].merge(tm, on="row")
    base = (r["adduct"].isin(TEST_ADDUCTS) & (r["precursor_error_ppm"].abs() <= 10.0) & ~r["label_conflict"] & ~r["row"].isin(ex))
    r["tims_ok"] = base & (r["ingest_lib"] == "enveda-180") & (r["base_peak_intensity"].fillna(0) >= 1000)
    r["oth_ok"] = base & ~r["ingest_lib"].isin(TIMS_LIBS)
    g = r.groupby("group_id")[["tims_ok", "oth_ok"]].sum()
    gids = np.sort(g.index[(g["tims_ok"] > 0) & (g["oth_ok"] > 0)].to_numpy())
    ks = sample_k(rng, len(gids))
    mols, spec, n_short = [], [], 0
    by = {k: v for k, v in r[r["group_id"].isin(gids)].groupby("group_id")}
    for gid, k in zip(gids, ks):
        d = by[gid]
        ti = d[d["tims_ok"]].sort_values("row")
        oc = d[d["oth_ok"]]
        lib = oc.groupby("ingest_lib").size().reset_index(name="n").sort_values(["n", "ingest_lib"], ascending=[False, True]).iloc[0]["ingest_lib"]
        ot = oc[oc["ingest_lib"] == lib].sort_values("row")
        kk = int(min(k, len(ti), len(ot)))
        n_short += int(kk < k)
        for side, pool, qlib in (("tims", ti, "enveda-180"), ("oth", ot, lib)):
            take = pool.iloc[np.sort(rng.choice(len(pool), kk, replace=False))]
            truth = sorted({strip_stereo_smiles(s) for s in take["normalized_smiles"]})
            assert all(truth)
            qid = f"T-pair:{side}_{gid:06d}"
            mols.append({"qid": qid, "set": "T-pair", "molecule_id": qid.split(":")[1], "group_id": int(gid), "fold": FOLD,
                         "query_lib": qlib, "truth_smiles": ",".join(truth), "n_spectra": kk, "mode": "c2", "side": side})
            spec.extend({"qid": qid, "row": int(v)} for v in take["row"])
    m, s = pd.DataFrame(mols), pd.DataFrame(spec)
    assert len(m) > 0 and not s["row"].isin(ex).any()
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_parquet(OUT / "queries.parquet", index=False)
    s.to_parquet(OUT / "query_spectra.parquet", index=False)
    info = {"fold": FOLD, "n_pairs": int(len(gids)), "n_k_shortened": n_short,
            "n_spectra_median": float(m["n_spectra"].median()),
            "other_lib": m.loc[m["side"] == "oth", "query_lib"].value_counts().to_dict()}
    print(json.dumps(info, ensure_ascii=False))
    json.dump(info, open(OUT / "pairs.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
