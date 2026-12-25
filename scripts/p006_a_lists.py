#!/usr/bin/env python3
"""PROP-006: A v2 の順位表を「自然被覆の pool」で作り直す (M2 の差し込み先 = M0)。

- J panel: 強制挿入行 (pool の j_group ≥ 0) を除く (J-c1 の jc1_reference 行は残す — p005_export_cands と同じ)
- 学習 fold の query (tuning 側、§2.4 fold 内自然被覆): 自 group の構造のうち COCONUT に無いものを除く
行を除くと query 内の相対特徴 (`*_rk` / `*_gap` / `n_cand`) が変わるので、`casmi.channels.features` と同じ式で
計算し直してから booster で採点する (除かない query では元の値と一致することを assert)。
出力: data/processed/p006/a_lists/{t0,t101,t102}/s{seed}.parquet  qid / key / pos / source / lib_max (分子の top1 の lib_max)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.features import MAIN  # noqa: E402

SETS = {"t0": ROOT / "data/processed/p002", "t101": ROOT / "data/processed/p005_rs101",
        "t102": ROOT / "data/processed/p005_rs102"}
OUT = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006")) / "a_lists"
J_PANELS = ["J-np", "J-alt", "J-c1"]


def relative_features(f: pd.DataFrame) -> pd.DataFrame:
    """query 内の相対特徴を features.unit_features と同じ式で計算し直す。"""
    f = f.copy()
    g = f.groupby("qid", sort=False)
    f["n_cand"] = g["pidx"].transform("size").astype(float)
    for k in MAIN:
        mn = g[k].transform("min")
        v = f[k].fillna(mn).fillna(0)
        f[k + "_rk"] = v.groupby(f["qid"]).rank(ascending=False, method="min")
        f[k + "_gap"] = v - v.groupby(f["qid"]).transform("max")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tuning-folds", default="4")
    a = ap.parse_args()
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "j_group"])
    key, jg = pool["key"].to_numpy(), pool["j_group"].to_numpy()
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["metric_key", "fold", "group_id"])
    train = set(g.loc[g["fold"].isin(list("01234")), "metric_key"])
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    own = g.groupby("group_id")["metric_key"].apply(set).to_dict()
    jc1 = pd.read_parquet(ROOT / "data/processed/splits/split_v2/jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    tfolds = a.tuning_folds.split(",")
    for t, d in SETS.items():
        f = pd.read_parquet(d / "features_molecule.parquet")
        print(t, "読込", flush=True)
        st = q["set"].reindex(f["qid"]).to_numpy()
        fo = q["fold"].reindex(f["qid"]).astype(str).to_numpy()
        keep_q = np.isin(st, J_PANELS) | ((st == "train") & np.isin(fo, tfolds) & (t == "t0"))
        f = f[keep_q].reset_index(drop=True)
        k = key[f["pidx"].to_numpy()]
        is_tr = q["set"].reindex(f["qid"]).to_numpy() == "train"
        forced = jg[f["pidx"].to_numpy()] >= 0
        is_c1 = f["qid"].str.startswith("J-c1:").to_numpy() & forced & pd.Series(k).isin(jc1_keys).to_numpy()
        gid = q["group_id"].reindex(f["qid"]).to_numpy()
        own_rm = np.array([tr and (kk in own[gg]) and (kk not in coco) for tr, kk, gg in zip(is_tr, k, gid)])
        drop = (forced & ~is_c1) | own_rm
        changed_q = set(f.loc[drop, "qid"])
        f2 = relative_features(f[~drop])
        # 検査: 行を除いていない query では、計算し直した相対特徴が元の値と一致する
        same = ~f2["qid"].isin(changed_q)
        orig = f[~drop][same.to_numpy()]
        cols = ["n_cand"] + [m + s for m in MAIN for s in ("_rk", "_gap")]
        bad = {c: float(np.nanmax(np.abs(orig[c].to_numpy() - f2.loc[same, c].to_numpy()))) for c in cols}
        assert max(bad.values()) < 1e-6, f"相対特徴の再計算が元と一致しない: {bad}"
        k2 = pd.Series(key[f2["pidx"].to_numpy()])
        src = np.where(k2.isin(jc1_keys).to_numpy() & is_c1[~drop], "jc1_reference",
                       np.where(k2.isin(train).to_numpy(), "train_folds", "coconut_2026-10"))
        out = OUT / t
        out.mkdir(parents=True, exist_ok=True)
        all_q = sorted(set(q.index[q["set"].isin(J_PANELS if t == "t0" else ["J-alt"])])
                       | (set(q.index[(q["set"] == "train") & q["fold"].astype(str).isin(tfolds)]) if t == "t0" else set()))
        for s in [int(x) for x in a.seeds.split(",")]:
            b = lgb.Booster(model_file=str(ROOT / f"data/processed/p002/ranker/model_s{s}.txt"))
            c = f2[["qid", "pidx", "lib_max"]].assign(s=b.predict(f2[b.feature_name()], num_iteration=b.best_iteration),
                                                      source=src)
            c = c.sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
            c["pos"] = c.groupby("qid").cumcount() + 1
            c["key"] = key[c["pidx"].to_numpy()]
            empty = sorted(set(all_q) - set(c["qid"]))
            ph = pd.DataFrame({"qid": empty, "pidx": -1, "s": np.nan, "pos": 0, "key": None, "source": "train_folds",
                               "lib_max": np.nan})
            c = pd.concat([c, ph], ignore_index=True)
            c[["qid", "key", "pos", "source", "lib_max", "s"]].to_parquet(out / f"s{s}.parquet", index=False)
            print(t, s, f"分子 {c['qid'].nunique():,} / 行を除いた分子 {len(changed_q):,} / 候補 0 の分子 {len(empty)} "
                  f"/ 相対特徴の最大誤差 {max(bad.values()):.1e}", flush=True)


if __name__ == "__main__":
    main()
