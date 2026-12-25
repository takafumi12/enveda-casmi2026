#!/usr/bin/env python3
"""PROP-011 結果考察レビュー (R-2) の追加計測。
  B3: ① の層別を正しい対比で (HistGB 上 = B12 − B2、lambdarank 上 = B1 − A')。層 (i)-(iii) は p011_judge と同じ定義、
      分子クラスタ bootstrap の CI
  R3: A' の bag 1 本 (5 seed の score 平均) の J-alt MRR (B 系の bag と並べるため)
  R8: identity を t0 の全 panel (J-c1・J-np・J-e180) に広げる (A' booster → CandExporter と own_cands の一致)

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p011_r2_checks.py --out experiments/evidence/p011-r2/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import boot_ci, coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import EXTR, P008, CandExporter  # noqa: E402
from p011_gate0 import mol_table  # noqa: E402
from p011_judge import EXS, SEEDS, rr_table  # noqa: E402

DIRS = {"A'": P008 / "own_cands", "B1": ROOT / "data/processed/p011/B1_cands",
        "B2": ROOT / "data/processed/p011/B2_cands", "B12": ROOT / "data/processed/p011/B12_cands"}
CONTRASTS = [("B12", "B2"), ("B1", "A'"), ("B12", "A'"), ("B2", "A'")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ex = CandExporter()
    q = ex.q.set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    cover = coverage_keys(srcs, j_keys, "J-alt")[0]
    res = {}

    # ---- B3: 層別の対比
    rr = {k: rr_table(v, q, "J-alt", cover, declared, EXS) for k, v in DIRS.items()}
    jq = q.index[q["set"] == "J-alt"]
    covered = natural_table(q, pd.Series(0, index=jq), cover, "J-alt")["covered"]
    layers = {}
    for e in EXS:
        f = pd.read_parquet(EXTR[e] / "features_molecule.parquet",
                            columns=["qid", "pidx", "is_truth", "lib_max", "ana_p3_max", "fp_ll_mean_rk"])
        f = f[f["qid"].isin(jq)]
        m = mol_table(f).reindex(jq)
        layers[e] = pd.Series(np.where(m["target"].fillna(False).astype(bool) & covered, "i",
                                       np.where(m["lvmax"].fillna(0) <= 0, "ii", "iii")), index=jq)
        if e == "t0":  # 層 (ii) で analog 由来の 2 本 (x_ap_mr・x_agree_a) が動くか (R-2 F5)
            apmax = f.groupby("qid")["ana_p3_max"].max().reindex(jq).fillna(0)
            ii = layers[e] == "ii"
            res["layer_ii_frac_apmax_pos"] = float((apmax[ii] > 0).mean())
    res["contrasts"] = {}
    for x, y in CONTRASTS:
        rows = []
        for e in EXS:
            de = pd.concat([rr[x][(e, s)] - rr[y][(e, s)] for s in SEEDS], axis=1).mean(axis=1)
            rows.append(pd.DataFrame({"qid": jq, "extraction": e, "layer": layers[e].to_numpy(), "d": de.reindex(jq).to_numpy()}))
        L = pd.concat(rows, ignore_index=True)
        r = {"total": float(L["d"].mean())}
        for k, g in L.groupby("layer"):
            mol = g.groupby("qid")["d"].mean()
            r[k] = {"n_mol_avg": float(len(g) / len(EXS)), "diff_mean": float(g["d"].mean()),
                    "contrib_per1500": float(g["d"].sum() / len(EXS) / 1500), "ci_mol": boot_ci(mol.to_numpy(), rng)}
        res["contrasts"][f"{x}-{y}"] = r
        print(f"{x}-{y}", json.dumps(r, ensure_ascii=False, default=float), flush=True)

    # ---- R3 + R8: A' の bag と identity (t0 の全 panel)
    boosters = {s: lgb.Booster(model_file=str(P008 / f"own/ranker/model_s{s}.txt")) for s in SEEDS}
    cols = boosters[0].feature_name()
    bag, ident = {}, {}
    for e in EXS:
        f = pd.read_parquet(EXTR[e] / "features_molecule.parquet")
        panels = ["J-np", "J-alt", "J-c1", "J-e180"] if e == "t0" else ["J-alt"]
        f = f[f["qid"].map(q["set"]).isin(panels)].sort_values(["qid", "pidx"]).reset_index(drop=True)
        scs = []
        for s in SEEDS:
            sc = boosters[s].predict(f[cols], num_iteration=boosters[s].best_iteration)
            scs.append(sc)
            if e == "t0":
                c = ex.export(f, sc, panels)
                ref = pd.read_parquet(P008 / f"own_cands/t0/cands_s{s}.parquet")
                for p in ["J-np", "J-c1", "J-e180"]:
                    pq = set(q.index[q["set"] == p])
                    A = c[c["qid"].isin(pq)].sort_values(["qid", "pos"]).reset_index(drop=True).fillna("NA")
                    B = ref[ref["qid"].isin(pq)].sort_values(["qid", "pos"]).reset_index(drop=True).fillna("NA")
                    assert len(A) == len(B), f"identity 不通過 {p}:{s} 行数 {len(A)} vs {len(B)}"
                    n = int(A.ne(B).any(axis=1).sum())
                    ident[f"{p}:{s}"] = n
                    assert n == 0, f"identity 不通過 {p}:{s} {n}"
        c = ex.export(f, np.mean(scs, axis=0), ["J-alt"])
        bag[e] = float(natural_table(q, ranks_from_candidates(c, q, "J-alt", cover, declared), cover, "J-alt")["rr"].mean())
    res["aprime_bag_jalt"] = {"by_extraction": bag, "mean": float(np.mean(list(bag.values())))}
    res["identity_t0_other_panels"] = ident
    print("bag", res["aprime_bag_jalt"], "identity 全 0" if not any(ident.values()) else ident)
    json.dump(res, open(out / "r2_checks.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
