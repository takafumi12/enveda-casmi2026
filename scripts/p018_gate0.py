#!/usr/bin/env python3
"""PROP-018 gate 0 の前半 G0-1 (§2.3): 2 腕 (trans = T_pub、search = S_dedup) の screen。T-alt の半分 A (group_id 偶数) の被覆内。

単独特徴 MRR (同点は平均順位) の paired 差。基準特徴 2 本 (p3 型 = ana_p3_max、wm 型 = ana_wmean_max) それぞれに、腕の新版を
**足す** (現行と新版を分子内で z 化して和) ときの差を出し、Δ_arm = 2 本の平均 (CI は分子 bootstrap)。差し替え型も記録。
自己検査: 新版の項だけを別分子 (中性質量 ±50 Da の帯から無作為) の近傍から作った偽で同じ計算 (正に有意でないこと)。
identity: 現行版を作り直して既存の ana_* と一致、k500 検索の上位 100 行が既存の analog.parquet と一致。
配線: 近傍に正解と同じ group が 0 件。リークの記録: T = 1 の近傍を持つ分子の割合 (現行 / S_dedup)。

  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p018_gate0.py --out experiments/evidence/p018-g0/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import boot_ci  # noqa: E402
from p018_common import Pool, dedup_features, load_neighbors, spectrum_features  # noqa: E402

TALT = ROOT / "data/processed/p010/talt"
K500 = ROOT / "data/processed/p018/talt_k500"
G = {}


def work(qid):
    """1 分子: 候補ごとの 現行 (再計算) / pub / S_dedup と、偽 (donor の近傍) の pub / S_dedup。"""
    f = G["feat"][qid]
    pids = f["pidx"].to_numpy()
    rows = G["rows_of"][qid]
    a100, a500 = G["n100"].get(qid), G["n500"].get(qid)
    out = {"qid": qid, "pidx": pids}
    out.update(spectrum_features(pids, rows, a100, G["pool"].ecfp, "re_"))
    out.update(spectrum_features(pids, rows, a100, G["pool"].pub, "pub_"))
    out.update(dedup_features(pids, a500, G["pool"].ecfp, "sd_"))
    d = G["donor"][qid]
    dr = G["rows_of"][d]
    out.update(spectrum_features(pids, dr, G["n100"].get(d), G["pool"].pub, "fpub_"))
    out.update(dedup_features(pids, G["n500"].get(d), G["pool"].ecfp, "fsd_"))
    # T = 1 の近傍 (key 違いの同一 ECFP4 — リークの記録): 正解の候補と近傍構造の Tanimoto の最大
    from casmi.fp import tanimoto_matrix
    tp = pids[f["is_truth"].to_numpy()]
    fp = G["pool"].ecfp
    cur = a100["a_pidx"].unique() if a100 is not None else np.array([], np.int64)
    sd = (a500.groupby("a_pidx")["sim"].max().sort_values(ascending=False).index[:200].to_numpy()
          if a500 is not None else np.array([], np.int64))
    out["t1_cur"] = float(len(cur) and tanimoto_matrix(fp[tp], fp[cur]).max() >= 1 - 1e-12)
    out["t1_sd"] = float(len(sd) and tanimoto_matrix(fp[tp], fp[sd]).max() >= 1 - 1e-12)
    return pd.DataFrame(out)


def zin(v: pd.Series, q: pd.Series) -> np.ndarray:
    g = v.groupby(q)
    sd = g.transform("std").fillna(0).to_numpy()
    return np.where(sd > 1e-12, (v.to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 1e-12, sd, 1), 0.0)


def rr_avg(df: pd.DataFrame, score: np.ndarray) -> pd.Series:
    """同点は平均順位で正解の rr (25 位超は 0)。"""
    d = df[["qid", "is_truth"]].assign(s=score)
    rk = d.groupby("qid")["s"].rank(ascending=False, method="average")
    t = d.assign(rk=rk)[d["is_truth"]].groupby("qid")["rk"].min()
    return pd.Series(np.where(t <= 25, 1.0 / t, 0.0), index=t.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    q = pd.read_parquet(TALT / "queries.parquet").set_index("qid")
    pc = pd.read_parquet(ROOT / "data/processed/p010/talt_pc/truth_pc.parquet").set_index("qid")
    f = pd.read_parquet(TALT / "features_molecule.parquet")
    pool = Pool()
    n100 = load_neighbors(TALT / "analog.parquet", pool)
    n500 = load_neighbors(K500 / "analog.parquet", pool)
    res = {"identity": {}}
    # identity: k500 の上位 100 行 (sim 降順) = 既存の 100 行 (spectrum ごとの集合)
    mism = 0
    for qid in list(n100)[:300]:
        x, y = n100[qid], n500[qid]
        for r, g in x.groupby("row"):
            top = y[y["row"] == r].sort_values("sim", ascending=False).iloc[:len(g)]
            mism += int(set(map(tuple, g[["a_pidx"]].round(6).values)) != set(map(tuple, top[["a_pidx"]].values)))
    res["identity"]["k500_top_vs_k100_mismatch_spectra_first300mol"] = mism
    # 配線: 近傍に正解と同じ group
    gk = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "metric_key"])
    pidx_group = pd.Series(gk["group_id"].to_numpy(), index=pool.pidx_of_key.reindex(gk["metric_key"]).to_numpy())
    pidx_group = pidx_group[pidx_group.index.notna()]
    pidx_group.index = pidx_group.index.astype(np.int64)
    pidx_group = pidx_group[~pidx_group.index.duplicated()]
    own = 0
    for qid, nb in n500.items():
        own += int((pidx_group.reindex(nb["a_pidx"].to_numpy()).to_numpy() == q.loc[qid, "group_id"]).sum())
    res["wiring_own_group_neighbors"] = own
    assert own == 0, f"近傍に正解と同じ group が {own} 行"
    # 半分 A の被覆内 (正解が候補にあり base_cov)
    half_a = q.index[(q["group_id"] % 2 == 0)]
    cov = pc["base_cov"].reindex(half_a).fillna(False)
    has_t = f.groupby("qid")["is_truth"].any()
    mols = [u for u in half_a if cov.get(u, False) and has_t.get(u, False)]
    res["n_half_a_covered"] = len(mols)
    # 偽の donor: 中性質量 ±50 Da の帯から無作為 (自分以外、T-alt 全体から)
    # 分子の質量 = 正解候補の質量 (queries に質量の列が無いため)
    pm = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "mass"]).set_index("pidx")["mass"]
    tm = f[f["is_truth"]].groupby("qid")["pidx"].first().map(pm)
    allq = tm.index.to_numpy()
    allm = tm.to_numpy()
    donor = {}
    for u in mols:
        m = tm[u]
        cand = allq[(np.abs(allm - m) <= 50) & (allq != u)]
        cand = [c for c in cand if c in n100 and c in n500]
        donor[u] = rng.choice(cand) if cand else u
    res["donor_fallback_self"] = int(sum(donor[u] == u for u in mols))
    G.update(feat={k: v for k, v in f[f["qid"].isin(mols)].groupby("qid")}, pool=pool, n100=n100, n500=n500, donor=donor,
             rows_of=pd.read_parquet(TALT / "query_spectra.parquet").groupby("qid")["row"].apply(np.asarray).to_dict())
    with get_context("fork").Pool(a.workers) as p:
        parts = p.map(work, mols, chunksize=8)
    X = pd.concat(parts, ignore_index=True)
    X = X.drop(columns=[c for c in ["is_truth"] if c in X.columns])
    base = f[f["qid"].isin(mols)][["qid", "pidx", "is_truth", "ana_p3_max", "ana_wmean_max", "ana_p1_max", "ana_tmax",
                                    "ana_p3_mean", "ana_wmean_mean"]]
    X = base.merge(X, on=["qid", "pidx"], how="left", validate="one_to_one")
    # identity: 現行の再計算 = 既存の ana_*
    bad = {c: int((~np.isclose(X["re_" + c[4:]], X[c], atol=1e-6)).sum()) for c in
           ["ana_p1_max", "ana_p3_max", "ana_p3_mean", "ana_wmean_max", "ana_wmean_mean", "ana_tmax"]}
    res["identity"]["recompute_ana_mismatch_rows"] = bad
    assert sum(bad.values()) == 0, bad
    qv = X["qid"]
    arms = {"trans": {"p3": "pub_p3_max", "wm": "pub_wmean_max"}, "search": {"p3": "sd_p3", "wm": "sd_wm"},
            "fake_trans": {"p3": "fpub_p3_max", "wm": "fpub_wmean_max"}, "fake_search": {"p3": "fsd_p3", "wm": "fsd_wm"}}
    basecol = {"p3": "ana_p3_max", "wm": "ana_wmean_max"}
    rr_base = {k: rr_avg(X, X[c].to_numpy()) for k, c in basecol.items()}
    res["single_mrr_base"] = {k: float(v.mean()) for k, v in rr_base.items()}
    res["ties_truth_mean_base"] = {k: float(X.assign(v=X[c]).groupby("qid").apply(
        lambda d: (d["v"] == d.loc[d["is_truth"], "v"].max()).sum() - 1).mean()) for k, c in basecol.items()}
    res["arms"] = {}
    per_mol = {}
    for arm, cols in arms.items():
        r = {}
        ds_add, ds_rep = [], []
        for k, c in cols.items():
            add = rr_avg(X, zin(X[basecol[k]], qv) + zin(X[c], qv))
            rep = rr_avg(X, X[c].to_numpy())
            ds_add.append(add - rr_base[k])
            ds_rep.append(rep - rr_base[k])
            r[f"add_{k}"] = float((add - rr_base[k]).mean())
            r[f"rep_{k}"] = float((rep - rr_base[k]).mean())
            r[f"ties_truth_mean_{k}"] = float(X.assign(v=X[c]).groupby("qid").apply(
                lambda d: (d["v"] == d.loc[d["is_truth"], "v"].max()).sum() - 1).mean())
        d_add = pd.concat(ds_add, axis=1).mean(axis=1)
        d_rep = pd.concat(ds_rep, axis=1).mean(axis=1)
        per_mol[arm] = d_add
        per_mol[arm + "_rep"] = d_rep
        r["delta_arm"] = float(d_add.mean())
        r["delta_arm_ci"] = boot_ci(d_add.to_numpy(), rng)
        r["delta_rep"] = float(d_rep.mean())
        r["delta_rep_ci"] = boot_ci(d_rep.to_numpy(), rng)
        res["arms"][arm] = r
        print(arm, json.dumps(r, ensure_ascii=False, default=float), flush=True)
    tr, se = res["arms"]["trans"], res["arms"]["search"]
    res["verdict"] = {"trans_pass": tr["delta_arm_ci"][0] > 0, "search_pass": se["delta_arm_ci"][0] > 0,
                      "fake_trans_ok": res["arms"]["fake_trans"]["delta_arm_ci"][0] <= 0,
                      "fake_search_ok": res["arms"]["fake_search"]["delta_arm_ci"][0] <= 0}
    # 記録: T_pub と T の候補内の順位相関 (中央)
    res["leak_t1_frac"] = {"current_100rows": float(X.groupby("qid")["t1_cur"].first().mean()),
                           "sdedup_200": float(X.groupby("qid")["t1_sd"].first().mean())}
    rc = X.groupby("qid").apply(lambda d: d["ana_p3_max"].rank().corr(d["pub_p3_max"].rank()) if len(d) > 2 else np.nan)
    res["rank_corr_p3_ecfp_vs_pub_median"] = float(rc.median())
    print(json.dumps({k: v for k, v in res.items() if k != "arms"}, ensure_ascii=False, default=float), flush=True)
    json.dump(res, open(out / "g01.json", "w"), ensure_ascii=False, indent=1, default=float)
    pd.DataFrame(per_mol).rename_axis("qid").reset_index().to_parquet(out / "g01_per_molecule.parquet", index=False)  # 層別用


if __name__ == "__main__":
    main()
