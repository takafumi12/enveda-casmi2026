#!/usr/bin/env python3
"""PROP-018 G0-1 の記録 (司令指示): 腕の差を T-alt の層 tims_ref (timsTOF 参照あり / なし) × np_score (高 / 中 / 低) で分け、
test 寄りの層構成で重み付けした予測を出す。層の定義は src/casmi/strata.py と同じ規則 (tims_ref = 窓内候補に学習 fold の
timsTOF 参照を持つ構造がある、np_score = 正解 group の NP_Score を **J-alt の三分位の境** で切る)。
重み = J-np の層構成 (test 装置・NP の代理)。共通スクリプト scripts/test_like_weight.py の predict でも同じ量を出し、
自前の計算と突き合わせる (T-alt の分子を「J-alt」の枠に入れ、層の表 L に T-alt の行を足して渡す。J-c1 は G0-1 に無いので
ΔLB ではなく dc2_test_like だけを読む)。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p018_strata.py --out experiments/evidence/p018-g0/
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

from casmi.evalv2 import boot_ci  # noqa: E402
from casmi.strata import TIMS_LIBS  # noqa: E402

TALT = ROOT / "data/processed/p010/talt"


def tims_ref(q: pd.DataFrame, cand_path: Path) -> pd.Series:
    rows = pd.read_parquet(ROOT / "data/processed/splits/split_v2/rows.parquet", columns=["row", "fold"])
    groups = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["normalized_smiles", "metric_key"])
    tm = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["ingest_lib", "normalized_smiles"])
    tr = tm["ingest_lib"].isin(TIMS_LIBS).to_numpy() & rows["fold"].isin(list("01234")).to_numpy()
    tk = set(groups.set_index("normalized_smiles")["metric_key"].reindex(tm.loc[tr, "normalized_smiles"].unique()))
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "j_group"])
    c = pd.read_parquet(cand_path, columns=["qid", "pidx"])
    c = c[c["qid"].isin(q.index) & (pool["j_group"].to_numpy()[c["pidx"].to_numpy()] < 0)]
    c = c.assign(t=pool["key"].to_numpy()[c["pidx"].to_numpy()])
    return c.assign(t=c["t"].isin(tk)).groupby("qid")["t"].any().reindex(q.index).fillna(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    d = pd.read_parquet(out / "g01_per_molecule.parquet").set_index("qid")
    q = pd.read_parquet(TALT / "queries.parquet").set_index("qid")
    gk = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "np_score"])
    nps = q["group_id"].map(gk.groupby("group_id")["np_score"].max())
    # J-alt の三分位の境 (strata_v1)
    qj = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    ja = qj[qj["set"] == "J-alt"]
    e1, e2 = np.quantile(ja["group_id"].map(gk.groupby("group_id")["np_score"].max()), [1 / 3, 2 / 3])
    lab = lambda v: np.where(v <= e1, "低", np.where(v <= e2, "中", "高"))  # noqa: E731
    lay = pd.DataFrame({"tims": np.where(tims_ref(q, TALT / "cand.parquet"), "あり", "なし"), "nps": lab(nps)}, index=q.index)
    # J-np の層構成 (重み、仮置き)
    jn = qj[qj["set"] == "J-np"]
    jl = pd.DataFrame({"tims": np.where(tims_ref(jn, ROOT / "data/processed/p002/cand.parquet"), "あり", "なし"),
                       "nps": lab(jn["group_id"].map(gk.groupby("group_id")["np_score"].max()))}, index=jn.index)
    w = jl.groupby(["tims", "nps"]).size() / len(jl)
    res = {"np_score_edges_jalt": [float(e1), float(e2)], "weights_jnp_composition": {f"{k[0]}|{k[1]}": float(v) for k, v in w.items()},
           "weights_note": "PROP-016 の重みの定義が repo に見つからないため、J-np の層構成で仮置き (要確認)"}
    for arm in ["trans", "search"]:
        x = d[arm].to_frame("d").join(lay)
        cells = x.groupby(["tims", "nps"])["d"].agg(["mean", "size"])
        r = {"overall": float(x["d"].mean()),
             "tims": {k: {"n": int(len(g)), "d": float(g["d"].mean()), "ci": boot_ci(g["d"].to_numpy(), rng)} for k, g in x.groupby("tims")},
             "nps": {k: {"n": int(len(g)), "d": float(g["d"].mean()), "ci": boot_ci(g["d"].to_numpy(), rng)} for k, g in x.groupby("nps")},
             "cells": {f"{k[0]}|{k[1]}": {"n": int(v["size"]), "d": float(v["mean"])} for k, v in cells.iterrows()}}
        # 重み付け予測: 空のセルは 0 とせず、そのセルの重みを除いて再正規化 (除いた重みを記録)
        ww = w.reindex(cells.index).fillna(0)
        missing = float(1 - ww.sum())
        r["weighted_pred"] = float((cells["mean"] * ww).sum() / max(ww.sum(), 1e-12))
        r["weight_missing_cells"] = missing
        # 重み付け予測の CI: 分子 bootstrap (セル内で再抽出)
        bs = []
        groups = {k: g["d"].to_numpy() for k, g in x.groupby(["tims", "nps"])}
        for _ in range(2000):
            m = {k: v[rng.integers(0, len(v), len(v))].mean() for k, v in groups.items()}
            bs.append(sum(m[k] * ww[k] for k in m) / max(ww.sum(), 1e-12))
        r["weighted_pred_ci"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        res[arm] = r
        print(arm, json.dumps(r, ensure_ascii=False, default=float), flush=True)
    # 共通スクリプト (test_like_weight.predict) で同じ量: L = J の層表 + T-alt の行
    sys.path.insert(0, str(ROOT / "scripts"))
    from test_like_weight import layers as tl_layers, predict
    L = tl_layers()
    lt = pd.DataFrame({"tims_ref": np.where(lay["tims"] == "あり", "timsTOF 参照あり", "なし"), "np_cat": lay["nps"],
                       "panel": "T-alt"}, index=lay.index)
    L2 = pd.concat([L[["tims_ref", "np_cat", "panel"]], lt])
    res["shared_script"] = {}
    for arm in ["trans", "search"]:
        md = {"J-alt": (d.index.to_numpy(), d[arm].to_numpy()), "J-c1": (np.array([d.index[0]]), np.array([0.0]))}
        r = predict(md, L=L2)
        res["shared_script"][arm] = {"dc2_test_like": r["dc2_test_like"], "dc2_test_like_ci": r["dc2_test_like_ci"],
                                     "cells": r["cells"], "note": "J-c1 は G0-1 に無いので dlb は読まない"}
        print("共通スクリプト", arm, r["dc2_test_like"], r["dc2_test_like_ci"], flush=True)
    res["layer_counts_talt_halfA"] = {f"{k[0]}|{k[1]}": int(v) for k, v in lay.loc[d.index].groupby(["tims", "nps"]).size().items()}
    json.dump(res, open(out / "g01_strata.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ["weights_jnp_composition", "layer_counts_talt_halfA"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
