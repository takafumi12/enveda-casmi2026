#!/usr/bin/env python3
"""PROP-002 R-2 レビュー対応の追加集計 (seed 0、既存成果物を読むだけ)。

C1: identity control の同点の内訳 (peak 数・一致した参照・0 peak の全 0 同点) と、truth_score = 0 を除いた truth_is_max
C2: 誤答 1 位 (同式) の Tanimoto 帯 vs 帰無 (窓内の同式誤答から 1 つ選んだときの帯の割合、分子ごと)
C3: L3+L4 の損失を「誤答 1 位が library 参照を持つ (train 構造)」/「持たない」に分け、帰無 (窓内の誤答のうち参照ありの割合) と比べる
出力: experiments/evidence/p002-decomp/r2_extras.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.fp import tanimoto  # noqa: E402
from casmi.spectra import Store  # noqa: E402

P002 = ROOT / "data/processed/p002"
POOL = ROOT / "data/processed/candidate_db/pool_v1"
EV = ROOT / "experiments/evidence"
RNG = np.random.default_rng(20261006)


def boot(x):
    if len(x) == 0:
        return [float("nan")] * 2
    m = x[RNG.integers(0, len(x), (2000, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def band(t):
    return np.select([t >= 0.7, t >= 0.4], ["≥0.7", "0.4-0.7"], "<0.4")


def main():
    out = {}
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    st = Store()
    qs["np"] = np.diff(st.off)[qs["row"].to_numpy()]
    pool = pd.read_parquet(POOL / "pool.parquet", columns=["pidx", "key", "smiles", "formula"])
    fp = np.load(POOL / "fp.npy")
    form = pool["formula"].to_numpy()

    # ---- C1
    c1 = {}
    lib = pd.read_parquet(P002 / "lib_identity.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "ingest_lib", "normalized_smiles",
                                                                             "adduct", "precursor_mz"])
    for panel in ["J-np", "J-e180", "J-alt"]:
        r = pd.read_parquet(EV / "p002-identity" / f"identity_{panel}.parquet")
        w = r[r["in_window"]]
        nz = w[w["truth_score"] > 0]
        tied = w[(w["rank"] != 1) & ((w["rank"] - w["n_tie"]) == 1)]
        info = {"n_in_window": len(w), "n_zero_truth_score": int((w["truth_score"] == 0).sum()),
                "truth_is_max_excl_zero": float(((nz["rank"] - nz["n_tie"]) == 1).mean()),
                "rank1_strict_given_window": float((w["rank"] == 1).mean()),
                "n_out_of_window": int((~r["in_window"]).sum()),
                "zero_peak_spectra_in_panel": int(qs[qs["qid"].str.startswith(panel + ":")]["np"].eq(0).sum()),
                "tied": []}
        for _, t in tied.iterrows():
            if t["min_peaks"] <= 1:
                continue
            L = lib[lib["qid"] == t["qid"]]
            tk = set(q.at[t["qid"], "truth_smiles"].split(","))
            top = L[L["lib_cos"] >= t["truth_score"] - 1e-6].sort_values("lib_cos", ascending=False)
            rows_q = qs.loc[qs["qid"] == t["qid"], "row"].tolist()
            comp = []
            for _, l_ in top.iterrows():
                if l_["row"] not in rows_q:
                    continue
                comp.append({"query_row": int(l_["row"]), "key": l_["key"], "lib_cos": float(l_["lib_cos"]),
                             "n_ref": int(l_["n_ref"]),
                             "smiles": pool.loc[pool["key"] == l_["key"], "smiles"].head(1).tolist()})
            info["tied"].append({"qid": t["qid"], "min_peaks": int(t["min_peaks"]), "n_tie": int(t["n_tie"]),
                                 "truth": sorted(tk)[:2], "competitors": comp[:4]})
        c1[panel] = info
    # 一致した参照 spectrum が query と同一の peak 配列か (重複収載の検査)
    for panel, info in c1.items():
        for t in info["tied"]:
            for c in t["competitors"]:
                qrow = c["query_row"]
                refs = meta.index[(meta["normalized_smiles"].isin(
                    pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                                    columns=["normalized_smiles", "metric_key"]).query("metric_key == @c['key']")
                    ["normalized_smiles"]))].to_numpy()
                mq, iq = st.get(qrow)
                same = []
                for rr in refs[:50]:
                    mr, ir = st.get(rr)
                    if len(mr) == len(mq) and np.allclose(mr, mq, atol=1e-4) and np.allclose(ir, iq, rtol=1e-3):
                        same.append({"row": int(rr), "lib": meta.at[rr, "ingest_lib"], "adduct": meta.at[rr, "adduct"],
                                     "precursor_mz": float(meta.at[rr, "precursor_mz"])})
                c["identical_peak_refs"] = same[:5]
                c["query_lib"] = meta.at[qrow, "ingest_lib"]
                c["query_precursor_mz"] = float(meta.at[qrow, "precursor_mz"])
    out["C1_identity"] = c1

    # ---- C2 / C3
    feat = pd.read_parquet(P002 / "features_molecule.parquet", columns=["qid", "pidx", "is_truth", "lib_nref", "lib_max"])
    sc = pd.read_parquet(P002 / "ranker" / "scores_s0.parquet")
    ranks = pd.read_parquet(P002 / "ranker" / "ranks_s0.parquet")
    jc1_truth_lib = feat[feat["qid"].str.startswith("J-c1:") & feat["is_truth"]].groupby("qid")["lib_max"].max()
    c2, c3 = {}, {}
    for panel in ["J-np", "J-alt", "J-c1"]:
        all_q = q.index[q["set"] == panel]
        rk = ranks["rank_full"].reindex(all_q).fillna(0).astype(int)
        miss = rk.index[(rk != 1)]
        f = feat[feat["qid"].isin(miss)]
        g = {k: v for k, v in f.groupby("qid")}
        top1 = sc[sc["unit"].isin(miss) & (sc["pos"] == 1)].set_index("unit")["pidx"]
        obs_b, nul_b, ref_obs, ref_nul, loss_ref, loss_noref, top1_libmax = [], [], [], [], [], [], []
        n = len(all_q)
        for u in miss:
            if u not in g or u not in top1.index:
                continue
            gg = g[u]
            t = gg[gg["is_truth"]]
            if len(t) == 0:
                continue
            tp = int(t["pidx"].iloc[0])
            w = int(top1[u])
            r_ = rk[u]
            loss = 1.0 if (r_ == 0 or r_ > 25) else 1 - 1 / r_
            wrong = gg[~gg["is_truth"]]
            # C3: 誤答 1 位が参照を持つか
            has_ref = bool(gg.loc[gg["pidx"] == w, "lib_nref"].iloc[0] > 0)
            ref_obs.append(has_ref)
            ref_nul.append(float((wrong["lib_nref"] > 0).mean()))
            (loss_ref if has_ref else loss_noref).append(loss)
            if has_ref:
                top1_libmax.append(float(gg.loc[gg["pidx"] == w, "lib_max"].iloc[0]))
            # C2: 同式の誤答 1 位について Tanimoto 帯
            if form[w] == form[tp]:
                sf = wrong["pidx"].to_numpy(np.int64)
                sf = sf[form[sf] == form[tp]]
                if len(sf) == 0:
                    continue
                tb = band(tanimoto(fp[tp], fp[sf]))
                obs_b.append(band(tanimoto(fp[tp], fp[w:w + 1]))[0])
                nul_b.append({b: float((tb == b).mean()) for b in ["<0.4", "0.4-0.7", "≥0.7"]})
        ob = pd.Series(obs_b)
        nb = pd.DataFrame(nul_b)
        c2[panel] = {"n": len(ob), **{b: {"obs": float((ob == b).mean()), "null": float(nb[b].mean()),
                                           "obs_minus_null_ci": boot(((ob == b).astype(float) - nb[b]).to_numpy())}
                                       for b in ["<0.4", "0.4-0.7", "≥0.7"]}}
        ro, rn = np.array(ref_obs, float), np.array(ref_nul)
        c3[panel] = {"n_miss": len(ro), "top1_has_ref_obs": float(ro.mean()), "top1_has_ref_null": float(rn.mean()),
                     "obs_minus_null_ci": boot(ro - rn), "loss_ref": float(np.sum(loss_ref) / n),
                     "loss_noref": float(np.sum(loss_noref) / n), "one_minus_mrr": float((np.sum(loss_ref) + np.sum(loss_noref)) / n),
                     "top1_ref_libmax_q": [float(x) for x in np.quantile(top1_libmax, [.25, .5, .75, .9])] if top1_libmax else None}
    c3["J-c1_truth_libmax_q"] = [float(x) for x in np.quantile(jc1_truth_lib, [.1, .25, .5])]
    out["C2_tanimoto_null"], out["C3_ref_split"] = c2, c3
    json.dump(out, open(EV / "p002-decomp" / "r2_extras.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({"C2": c2, "C3": c3}, ensure_ascii=False, indent=1, default=str))
    for p, i in c1.items():
        print(p, {k: v for k, v in i.items() if k != "tied"})
        for t in i["tied"]:
            print("  ", json.dumps(t, ensure_ascii=False, default=str)[:900])


if __name__ == "__main__":
    main()
