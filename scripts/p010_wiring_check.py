#!/usr/bin/env python3
"""PROP-010 §6.4: J の M1 の悪化 (J-np −0.171) が配線の不具合でないことの照合 (A' と突き合わせる)。

panel ごと (t0) に:
  1. 候補表: M1 の自然被覆の行 (PubChem 以外) の (qid, pidx) = A' の候補から強制挿入行を除いたもの (J-c1 の jc1_reference は残す)
  2. 正解ラベル: 両者に共通の行で is_truth が一致、M1 の PubChem の行の is_truth = key が正解の key 集合に入るか
  3. 特徴の値: 共通の行で、query 内の相対特徴以外 (library・analog・FPNet・MetFrag・dppm の 17 列) が A' と一致
  4. PubChem の結合: 分子あたりの PubChem の行数 (≤ 100)、A' の候補と key が重ならない、被覆内の分子で正解が PubChem の行に無い
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_panels import baseline_sources  # noqa: E402

from casmi.evalv2 import coverage_keys, covered_flags  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

ABS = ["lib_max", "lib_mean", "lib_same_max", "lib_nref", "ana_p1_max", "ana_p3_max", "ana_p3_mean", "ana_wmean_max",
       "ana_wmean_mean", "ana_tmax", "fp_ll_mean", "fp_ll_max", "mf_mean", "mf_max", "mf_npeak", "dppm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="J-np,J-alt,J-c1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = ROOT / "data/processed"
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    v1 = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key", "j_group"])
    key_m1 = pd.read_parquet(P / "p010/pool_m1b/pool.parquet", columns=["key"])["key"].to_numpy()
    assert (key_m1[:len(v1)] == v1["key"].to_numpy()).all()
    g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "group_id"])
    jc1 = pd.read_parquet(P / "splits/split_v2/jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    srcs, j_keys = baseline_sources()
    fa = pd.read_parquet(P / "p008/own/features_molecule.parquet")
    fm = pd.read_parquet(P / "p010/m1b/t0/features_molecule.parquet")
    pc = pd.read_parquet(P / "p010/m1b/t0/pc_rows.parquet")
    res = {}
    for p in a.panels.split(","):
        qs = set(q.index[q["set"] == p])
        A = fa[fa["qid"].isin(qs)].copy()
        M = fm[fm["qid"].isin(qs)].copy()
        M["is_pc"] = pd.MultiIndex.from_frame(M[["qid", "pidx"]]).isin(pd.MultiIndex.from_frame(pc[["qid", "pidx"]]))
        ka = key_m1[A["pidx"].to_numpy()]
        forced = v1["j_group"].to_numpy()[A["pidx"].to_numpy()] >= 0
        keep_c1 = (p == "J-c1") & pd.Series(ka).isin(jc1_keys).to_numpy()
        An = A[~forced | keep_c1]
        Mn, Mp = M[~M["is_pc"]], M[M["is_pc"]]
        ia = pd.MultiIndex.from_frame(An[["qid", "pidx"]])
        im = pd.MultiIndex.from_frame(Mn[["qid", "pidx"]])
        same_rows = ia.sort_values().equals(im.sort_values())
        j = An.merge(Mn, on=["qid", "pidx"], suffixes=("_a", "_m"))
        lab_ok = bool((j["is_truth_a"] == j["is_truth_m"]).all())
        maxdiff = {c: float(np.nanmax(np.abs(j[c + "_a"].to_numpy(float) - j[c + "_m"].to_numpy(float)))) for c in ABS}
        tk = {u: truth_keyset(s) for u, s in q.loc[sorted(qs), "truth_smiles"].items()}
        kp = key_m1[Mp["pidx"].to_numpy()]
        pc_lab_ok = bool((np.array([k in tk[u] for u, k in zip(Mp["qid"], kp)]) == Mp["is_truth"].to_numpy()).all())
        akeys = An.assign(k=key_m1[An["pidx"].to_numpy()]).groupby("qid")["k"].apply(set).to_dict()
        overlap = int(sum(k in akeys.get(u, ()) for u, k in zip(Mp["qid"], kp)))
        cov = covered_flags(q, p, coverage_keys(srcs, j_keys, p)[0])
        pc_truth_cov = int(Mp[Mp["qid"].map(cov) & Mp["is_truth"]].shape[0])
        per = Mp.groupby("qid").size()
        res[p] = {"n_mol": len(qs), "rows_aprime_natural": len(An), "rows_m1_natural": len(Mn), "rows_m1_pubchem": len(Mp),
                  "same_natural_rows": bool(same_rows), "truth_label_match": lab_ok, "pubchem_label_match": pc_lab_ok,
                  "pubchem_key_overlap_with_aprime": overlap, "pubchem_truth_rows_in_covered_mol": pc_truth_cov,
                  "pubchem_rows_per_mol_max": int(per.max()), "pubchem_rows_per_mol_median": float(per.median()),
                  "abs_feature_maxdiff": max(maxdiff.values()), "abs_feature_maxdiff_by_col": maxdiff}
        print(p, json.dumps({k: v for k, v in res[p].items() if k != "abs_feature_maxdiff_by_col"}, ensure_ascii=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
