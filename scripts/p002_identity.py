#!/usr/bin/env python3
"""PROP-002 §2.1 #4 identity control: query spectrum 自身を正解の参照に入れたとき、library チャネル単独で正解が 1 位か。

経路は本番と同じ (pp_v1 store → bin cosine → 構造質量の窓 → key → pool の pidx → 候補の順位 → 提出 CSV → 公式照合)。
入力: lib_identity.parquet (p002_spectral.py --identity --tag _identity)、cand.parquet。
同点は悲観的に数える (正解と同点の他候補は全て正解より上)。
判定: panel ごとに rank 1 率 ≥ 0.99 (§3.2)。cosine は peak の少ない spectrum で 1 に飽和し、無関係な構造の参照と
同点になる。配線の健全性としては「正解が最大値を取る率」(同点を許す) も並べて出す。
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

from casmi.scoring import molecule_ranks  # noqa: E402

P002 = ROOT / "data" / "processed" / "p002"
POOL_DIR = ROOT / "data" / "processed" / "candidate_db" / "pool_v1"
PANELS = ["J-np", "J-e180", "J-alt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    cand = pd.read_parquet(P002 / "cand.parquet")
    pool = pd.read_parquet(POOL_DIR / "pool.parquet", columns=["pidx", "key", "smiles"])
    lib = pd.read_parquet(P002 / "lib_identity.parquet")
    lib["pidx"] = pd.Series(pool["pidx"].to_numpy(), index=pool["key"]).reindex(lib["key"]).to_numpy()
    lm = lib.dropna(subset=["pidx"]).astype({"pidx": np.int64}).groupby(["qid", "pidx"])["lib_cos"].max()
    c = cand[cand["qid"].map(q["set"]).isin(PANELS)].copy()
    c["s"] = lm.reindex(pd.MultiIndex.from_frame(c[["qid", "pidx"]])).fillna(0).to_numpy()
    # query の peak 数 (分子内の最小): cos が 1 で飽和する同点の診断用
    from casmi.spectra import Store
    st = Store()
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    qs["np"] = np.diff(st.off)[qs["row"].to_numpy()]
    npk = qs.groupby("qid")["np"].min()
    res = {}
    for panel in PANELS:
        cp = c[c["qid"].map(q["set"]) == panel]
        rows = []
        for qid, g in cp.groupby("qid"):
            t = g[g["is_truth"]]
            if len(t) == 0:
                rows.append((qid, 0, np.nan, False, 0, int(npk.get(qid, 0))))
                continue
            ts = t["s"].max()
            rank = int((g.loc[~g["is_truth"], "s"] >= ts).sum() + 1)  # 悲観的な同点処理
            n_tie = int((g.loc[~g["is_truth"], "s"] == ts).sum())
            rows.append((qid, rank, ts, True, n_tie, int(npk.get(qid, 0))))
        r = pd.DataFrame(rows, columns=["qid", "rank", "truth_score", "in_window", "n_tie", "min_peaks"])
        # 提出 CSV 経由の公式照合 (同点は正解を最後に置く並びで)
        cp = cp.assign(tb=cp["is_truth"].astype(int)).sort_values(["qid", "s", "tb", "pidx"],
                                                                  ascending=[True, False, True, True])
        top = cp.groupby("qid").head(25).merge(pool[["pidx", "smiles"]], on="pidx")
        sub = top.groupby("qid", sort=True)["smiles"].apply(";".join).reset_index()
        sub["molecule_id"] = sub["qid"].str.split(":").str[1]
        sol = q.loc[sub["qid"], ["molecule_id", "truth_smiles"]].rename(columns={"truth_smiles": "smiles"})
        r_off = molecule_ranks(sub[["molecule_id", "smiles"]], sol)
        rk = r.set_index(r["qid"].str.split(":").str[1])["rank"]
        agree = int((r_off.reindex(rk.index) == rk.where(rk <= 25, 0)).sum())
        w = r[r["in_window"]]
        res[panel] = {"n_mol": len(r), "rank1_rate": float((r["rank"] == 1).mean()),
                      "truth_is_max_rate_given_window": float(((w["rank"] - w["n_tie"]) == 1).mean()),
                      "n_tied_at_top": int(((w["rank"] != 1) & ((w["rank"] - w["n_tie"]) == 1)).sum()),
                      "n_below_top": int(((w["rank"] - w["n_tie"]) > 1).sum()),
                      "min_peaks_median_of_tied": float(w.loc[(w["rank"] != 1), "min_peaks"].median())
                      if (w["rank"] != 1).any() else None,
                      "rank1_rate_given_window": float((r.loc[r["in_window"], "rank"] == 1).mean()),
                      "truth_self_cos_min": float(r["truth_score"].min()),
                      "n_not_rank1": int((r["rank"] != 1).sum()), "official_agree": agree,
                      "pass_strict_rank1": bool((w["rank"] == 1).mean() >= 0.99),
                      "pass_truth_is_max": bool(((w["rank"] - w["n_tie"]) == 1).mean() >= 0.99)}
        r.to_parquet(out / f"identity_{panel}.parquet", index=False)
    json.dump(res, open(out / "identity_control.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
