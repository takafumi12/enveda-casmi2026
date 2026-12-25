#!/usr/bin/env python3
"""PROP-039 G1 (学習分布の前段、J を見ない — §3): ranker が D の特徴に重みを付けるかを fold 4 (早期停止の fold) で測る。

arm (いずれも p011_rank.py の LGB_PARAMS・決定的設定・seed 0-4、学習 = set train の fold 0-3・早期停止 = fold 4):
  B      = F100 の 27 特徴 (data/processed/p020/f100/features_molecule.parquet の t0)
  X      = B + dfp_* 4 列 (scripts/p039_dfeat.py --mode dfeat)
  X_perm = B + 並べ替えた D の dfp_* (--perm)
指標: fold 4 の学習分子 (正解を含む) の MRR@25 (5 本の score 平均で並べる、同点は悲観的)、X − B と X_perm − B の paired 差と CI、
      dfp_* の gain の割合。J の行は読まない (assert)。
判定 (§3 事前固定): G1-stop = fold 4 の X − B ≤ 0 かつ α* ≤ 0.1 (α* は p039_dfeat.py --mode fuse の fold 4 の最大)
出力: experiments/evidence/p039-g1/g1.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p039_g1.py --x <dfeat> --xperm <dfeat perm> --fuse <fuse parquet>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = os.environ.get("CASMI_MAX_WORKERS", "16")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from p011_common import NON_FEAT  # noqa: E402
from p011_rank import LGB_PARAMS  # noqa: E402

OUT = ROOT / "experiments/evidence/p039-g1"
DCOLS = ["dfp_ll_mean", "dfp_ll_max", "dfp_ll_mean_rk", "dfp_ll_mean_gap"]


def mrr_by_q(d: pd.DataFrame, score: np.ndarray) -> pd.Series:
    d = d.assign(s=score)
    t = d[d["is_truth"]].groupby("qid")["s"].max()
    above = d.assign(ts=d["qid"].map(t)).query("~is_truth and s >= ts").groupby("qid").size()
    r = above.reindex(t.index).fillna(0) + 1
    return pd.Series(np.where(r <= 25, 1 / r, 0.0), index=t.index)


def train_arm(tr: pd.DataFrame, cols: list[str], seeds: list[int]):
    fit, es = tr[tr["fold"].isin(list("0123"))], tr[tr["fold"] == "4"]

    def ds(d):
        return lgb.Dataset(d[cols], d["is_truth"].astype(int), group=d.groupby("qid", sort=True).size().to_numpy(),
                           free_raw_data=False)
    sc, gains = np.zeros(len(es)), []
    for s in seeds:
        p = dict(LGB_PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s)
        m = lgb.train(p, ds(fit), 3000, valid_sets=[ds(es)], valid_names=["fold4"],
                      callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
        sc += m.predict(es[cols], num_iteration=m.best_iteration) / len(seeds)
        g = pd.Series(m.feature_importance("gain"), index=cols)
        gains.append({"best_iter": int(m.best_iteration), "d_gain_share": round(float(g[[c for c in cols if c in DCOLS]].sum() / g.sum()), 4)})
    return mrr_by_q(es, sc), gains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--xperm", required=True)
    ap.add_argument("--fuse", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    f = pd.read_parquet(ROOT / "data/processed/p020/f100/features_molecule.parquet")
    f["set"] = q["set"].reindex(f["qid"]).to_numpy()
    f = f[f["set"] == "train"]
    f["fold"] = q["fold"].reindex(f["qid"]).to_numpy()
    f = f[f.groupby("qid")["is_truth"].transform("any")].sort_values(["qid", "pidx"]).reset_index(drop=True)
    assert not f["qid"].str.startswith("J").any() and len(f) > 0
    base = [c for c in f.columns if c not in NON_FEAT]
    assert len(base) == 27, base
    seeds = [int(s) for s in a.seeds.split(",")]
    res, mol = {}, {}
    for name, path in (("B", None), ("X", a.x), ("X_perm", a.xperm)):
        d = f
        cols = base
        if path:
            x = pd.read_parquet(path, columns=["qid", "unit", "pidx"] + DCOLS)
            d = f.merge(x, on=["qid", "unit", "pidx"], how="left", validate="one_to_one")
            assert d[DCOLS[0]].notna().mean() > 0.5 and len(d) == len(f), f"{name}: 結合の欠け"
            cols = base + DCOLS
        rr, gains = train_arm(d, cols, seeds)
        mol[name] = rr
        res[name] = {"mrr_fold4": round(float(rr.mean()), 4), "n": int(len(rr)), "seeds": gains}
        print(name, res[name], flush=True)
    rng = np.random.default_rng(0)
    for arm in ("X", "X_perm"):
        dd = (mol[arm] - mol["B"]).to_numpy()
        bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        res[f"{arm}-B"] = {"d": round(float(dd.mean()), 4), "ci": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]}
    fu = pd.read_parquet(a.fuse)
    f4 = fu[fu["fold"] == "4"]
    al = {c[3:]: round(float(f4[c].mean()), 4) for c in fu.columns if c.startswith("rr_")}
    astar = float(max(al, key=lambda k: al[k]))
    res["fuse_fold4"] = al | {"n": int(len(f4)), "alpha_star": astar}
    res["fuse_fold0123"] = {c[3:]: round(float(fu[fu["fold"] != "4"][c].mean()), 4) for c in fu.columns if c.startswith("rr_")}
    stop = res["X-B"]["d"] <= 0 and astar <= 0.1
    res["verdict"] = "G1-stop" if stop else "G1-pass"
    (OUT / "g1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    pd.DataFrame(mol).to_parquet(OUT / "per_molecule_fold4.parquet")
    print(json.dumps({k: v for k, v in res.items() if k not in ("B", "X", "X_perm")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
