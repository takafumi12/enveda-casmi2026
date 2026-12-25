#!/usr/bin/env python3
"""PROP-002 追加分析: 強制挿入された正解は当てやすいか (由来の痕跡 = リークの検査)。J-alt / J-c1 / J-np、A v2 seed 0-2。

(1) 正解の特徴分布 (平均・欠損率・0 の率) を「強制挿入群 (自然被覆外)」と「被覆内群」で比べる。窓の構成 (候補数・参照なし候補の割合) も並べる
(2) 群別の mrr_given_c (seed 0-2)
(3) 中立化した再採点: 痕跡の候補 = 「参照なしかどうか」(lib_nref = 0、lib_* が全 0) を全候補で揃える
    (lib_* 列を全候補 0 にして同じ booster で採点し直す)。群間の差が縮むかを見る
出力: experiments/evidence/p002-natural/forced_leak.json
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P002 = ROOT / "data/processed/p002"
CEIL = ROOT / "experiments/evidence/p002-ceiling/ceiling_molecules.parquet"
RNG = np.random.default_rng(20261009)
LIB = ["lib_max", "lib_mean", "lib_same_max", "lib_nref", "lib_max_rk", "lib_max_gap"]


def rr_from(df, score):
    d = df[["qid", "pidx", "is_truth"]].assign(s=score).sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
    d["pos"] = d.groupby("qid").cumcount() + 1
    r = d[d["is_truth"]].groupby("qid")["pos"].min()
    return pd.Series(np.where(r <= 25, 1 / r, 0.0), index=r.index)


def boot_diff(a, b):
    ia, ib = RNG.integers(0, len(a), (2000, len(a))), RNG.integers(0, len(b), (2000, len(b)))
    m = a[ia].mean(1) - b[ib].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    ceil = pd.read_parquet(CEIL)
    ceil.index = ceil["panel"] + ":" + ceil["molecule_id"]
    feat = pd.read_parquet(P002 / "features_molecule.parquet")
    bs = [lgb.Booster(model_file=str(P002 / "ranker" / f"model_s{s}.txt")) for s in (0, 1, 2)]
    cols = bs[0].feature_name()
    res = {}
    for panel in ["J-alt", "J-c1", "J-np"]:
        f = feat[feat["qid"].isin(q.index[q["set"] == panel])].copy()
        nat = ceil["in_natural"].reindex(f["qid"]).astype(bool).to_numpy()
        f["group"] = np.where(nat, "covered", "forced")
        grp = f.groupby("qid")["group"].first()
        t = f[f["is_truth"]]
        # (1) 正解の特徴
        fd = {}
        for c in cols:
            a, b = t.loc[t["group"] == "forced", c], t.loc[t["group"] == "covered", c]
            fd[c] = {"forced_mean": float(a.mean()), "covered_mean": float(b.mean()),
                     "forced_nan": float(a.isna().mean()), "covered_nan": float(b.isna().mean()),
                     "forced_zero": float((a == 0).mean()), "covered_zero": float((b == 0).mean())}
        win = f.groupby("qid").agg(n=("pidx", "size"), noref=("lib_nref", lambda x: float((x == 0).mean())),
                                   group=("group", "first"))
        # 正解は参照なし側 → 参照なし候補の中での正解の順位 (ranker のスコアで)
        out = {"n_forced": int((grp == "forced").sum()), "n_covered": int((grp == "covered").sum()),
               "window": {g: {"cand_median": float(w["n"].median()), "noref_frac_median": float(w["noref"].median()),
                              "n_noref_median": float((w["n"] * w["noref"]).median())}
                          for g, w in win.groupby("group")},
               "truth_features": fd}
        # (2)(3) 群別 mrr_given_c、中立化
        mg = {"orig": {}, "neutral_lib": {}}
        for s, b in enumerate(bs):
            for tag, X in [("orig", f[cols]), ("neutral_lib", f[cols].assign(**{c: 0.0 for c in LIB if c in cols}))]:
                rr = rr_from(f, b.predict(X, num_iteration=b.best_iteration))
                g = grp.reindex(rr.index)
                a, c_ = rr[g == "forced"].to_numpy(), rr[g == "covered"].to_numpy()
                mg[tag][f"s{s}"] = {"forced": float(a.mean()), "covered": float(c_.mean()),
                                    "forced_minus_covered": float(a.mean() - c_.mean()),
                                    "diff_ci": boot_diff(a, c_)}
        out["mrr_given_c"] = mg
        # 参照なし候補だけに絞った中での正解の順位 (窓の構成の効果を除く)
        sc = rr_from(f[f["lib_nref"] == 0], bs[0].predict(f.loc[f["lib_nref"] == 0, cols], num_iteration=bs[0].best_iteration))
        g = grp.reindex(sc.index)
        out["mrr_within_noref_s0"] = {"forced": float(sc[g == "forced"].mean()), "covered": float(sc[g == "covered"].mean())}
        res[panel] = out
    o = ROOT / "experiments/evidence/p002-natural"
    o.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(o / "forced_leak.json", "w"), ensure_ascii=False, indent=1)
    for p, v in res.items():
        print(p, v["n_forced"], v["n_covered"], json.dumps(v["window"], ensure_ascii=False))
        for tag in ["orig", "neutral_lib"]:
            print("  ", tag, {s: (round(x["forced"], 3), round(x["covered"], 3), [round(y, 3) for y in x["diff_ci"]])
                              for s, x in v["mrr_given_c"][tag].items()})
        print("   within_noref", v["mrr_within_noref_s0"])
        big = {c: d for c, d in v["truth_features"].items()
               if abs(d["forced_nan"] - d["covered_nan"]) > 0.05 or abs(d["forced_zero"] - d["covered_zero"]) > 0.1}
        print("   nan/zero 差の大きい特徴", json.dumps(big, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
