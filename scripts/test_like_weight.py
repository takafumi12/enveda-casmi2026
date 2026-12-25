#!/usr/bin/env python3
"""test 寄りの層で重み付けた LB 予測 (提出予測の標準の道具、PROP-016 考察レビュー B3)。

J-alt の分子ごとの arm の差 d を、層 (既定: 参照の装置 tims_ref × NP_Score の 3 分位) ごとに平均し、**J-np の層構成** (test の代理:
全部 timsTOF・天然物) の重みで平均して class 2/3 の予測 Δc2 とする。NP_Score の境は J-alt の 3 分位 (strata_v1 の t0 の境界)。
  ΔLB の予測 = (1 − w) × Δc2 + w × ΔJ-c1  (w = test の class 1 比、PROP-014 で 0.10 [0.08, 0.14])
CI は分子の bootstrap (J-alt・J-np の層構成・J-c1 を同時に引き直す)。層の中の J-alt の分子が min_cell 未満なら止める。

入力: strata json (scripts/eval_panels.py の出力、panels[p]["mol"] = {qid, rr, d}) か、--mol-parquet (qid / d の表、
      J-alt・J-c1 の分子を含む — arm 間の版の churn を含めた差などを渡すとき)。
層: data/processed/strata/strata_v1_t0.parquet (scripts/p009_build_strata.py) の tims_ref と、正解の group の np_score (生値)。
  .venv/bin/python scripts/test_like_weight.py --strata experiments/strata/p016-judge.json
  .venv/bin/python scripts/test_like_weight.py --strata experiments/strata/p016-judge.json --axes tims_ref   # 装置の軸だけ
python から: from test_like_weight import predict; predict(mol_d, axes=("tims_ref", "np_score"), w=0.10)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAYERS = ROOT / "data/processed/strata/strata_v1_t0.parquet"
EDGES = ROOT / "data/processed/strata/strata_v1_edges.json"
NB = 2000


def layers() -> pd.DataFrame:
    """J-alt / J-np / J-c1 の分子 (qid) → tims_ref・np_cat (J-alt の 3 分位で切った NP_Score)。"""
    s = pd.read_parquet(LAYERS)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "np_score"])
    nps = q.loc[s.index, "group_id"].map(g.groupby("group_id")["np_score"].max())
    assert nps.notna().all(), "NP_Score の欠損"
    e = json.load(open(EDGES))["J-alt"]["np_score"]
    s = s.assign(np_raw=nps, np_cat=np.where(nps <= e[0], "低", np.where(nps <= e[1], "中", "高")))
    # J-alt では strata_v1 の np_score (J-alt 自身の 3 分位) と一致するはず (境界の取り違えの検査)
    ja = s["panel"] == "J-alt"
    assert (s.loc[ja, "np_cat"] == s.loc[ja, "np_score"]).all(), "J-alt の NP_Score の 3 分位が strata_v1 と違う"
    return s


def predict(mol_d: dict, axes=("tims_ref", "np_cat"), w: float = 0.10, min_cell: int = 10, seed: int = 0,
            L: pd.DataFrame | None = None, fixed_weights: dict | None = None) -> dict:
    """mol_d: {"J-alt": (qid の配列, d の配列), "J-c1": (...)}。返り値 = 予測と CI・層の表。
    fixed_weights: 層構成を J-np の代わりに固定値で与える ({"timsTOF 参照あり": 1.0} など、シナリオ用。bootstrap で引き直さない)。"""
    L = layers() if L is None else L
    axes = list(axes)
    qa, da = (np.asarray(x) for x in mol_d["J-alt"])
    qc, dc = (np.asarray(x) for x in mol_d["J-c1"])
    la = L.loc[qa, axes].astype(str).agg("|".join, axis=1).to_numpy()
    jn = L.index[L["panel"] == "J-np"]
    ln = L.loc[jn, axes].astype(str).agg("|".join, axis=1).to_numpy()
    cells = sorted(set(ln))
    tab = []
    for c in cells:
        m = la == c
        assert m.sum() >= min_cell, f"J-alt の層 {c} の分子が {m.sum()} < {min_cell}"
        tab.append({"cell": c, "w_jnp": float((ln == c).mean()), "n_jnp": int((ln == c).sum()), "n_jalt": int(m.sum()),
                    "d_jalt": float(da[m].mean()), "w_jalt": float(m.mean())})

    if fixed_weights:
        cells = sorted(fixed_weights)
        tab = [{"cell": c, "w_fixed": fixed_weights[c], "n_jalt": int((la == c).sum()), "d_jalt": float(da[la == c].mean())}
               for c in cells]
        assert all(t["n_jalt"] >= min_cell for t in tab), f"J-alt の層の分子が少ない {tab}"

    def est(da_, la_, ln_, dc_):
        pi = dict(fixed_weights) if fixed_weights else {c: (ln_ == c).mean() for c in cells}
        c2 = sum(pi[c] * da_[la_ == c].mean() for c in cells if pi[c] > 0)
        return c2, (1 - w) * c2 + w * dc_.mean()

    c2, lb = est(da, la, ln, dc)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(NB):
        ia = rng.integers(0, len(da), len(da))
        inn = rng.integers(0, len(ln), len(ln))
        ic = rng.integers(0, len(dc), len(dc))
        try:
            bs.append(est(da[ia], la[ia], ln[inn], dc[ic]))
        except ZeroDivisionError:
            continue
    bs = np.array(bs)
    bs = bs[np.isfinite(bs).all(1)]
    jalt_plain = (1 - w) * da.mean() + w * dc.mean()
    return {"axes": axes, "w": w, "weights": "fixed" if fixed_weights else "J-np の層構成", "np_edges_jalt": json.load(open(EDGES))["J-alt"]["np_score"],
            "dc2_test_like": round(float(c2), 4), "dc2_test_like_ci": [round(float(x), 4) for x in np.quantile(bs[:, 0], [.025, .975])],
            "dlb_test_like": round(float(lb), 4), "dlb_test_like_ci": [round(float(x), 4) for x in np.quantile(bs[:, 1], [.025, .975])],
            "dlb_jalt_plain": round(float(jalt_plain), 4), "dc1": round(float(dc.mean()), 4), "n_boot_ok": int(len(bs)),
            "cells": tab}


def mol_from_strata(path) -> dict:
    p = json.load(open(path))["panels"]
    return {k: (p[k]["mol"]["qid"], p[k]["mol"]["d"]) for k in ("J-alt", "J-c1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata")
    ap.add_argument("--mol-parquet")
    ap.add_argument("--axes", default="tims_ref,np_cat")
    ap.add_argument("--w", type=float, default=0.10)
    ap.add_argument("--fixed-weights", help='JSON、例 {"timsTOF 参照あり": 1.0}')
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.strata:
        md = mol_from_strata(a.strata)
    else:
        t = pd.read_parquet(a.mol_parquet)
        md = {k: (t.loc[t["panel"] == k, "qid"].to_numpy(), t.loc[t["panel"] == k, "d"].to_numpy()) for k in ("J-alt", "J-c1")}
    r = predict(md, axes=a.axes.split(","), w=a.w, fixed_weights=json.loads(a.fixed_weights) if a.fixed_weights else None)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
