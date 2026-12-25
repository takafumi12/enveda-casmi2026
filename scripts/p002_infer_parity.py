#!/usr/bin/env python3
"""PROP-002 #6: 提出用推論 (`casmi.a_infer`) と panel 評価パイプラインの parity。

a_infer を panel と同じ参照・pool 規則で J-np に掛ける: 参照 = fold 0-4 の行 (J と excluded を除く)、
pool = 学習 fold 構造 ∪ COCONUT (+ COCONUT に無い J-np 正解は extra_keys で挿入 = §2.2 と同じ)。
期待: MRR が panel の ranker (seed 0-2 = 0.693-0.707、NB は 3 seed のスコア平均) と同程度、分子ごとの順位がほぼ一致。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi import a_infer  # noqa: E402
from casmi.scoring import molecule_ranks, summarize  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
ASSETS = ROOT / "data/processed/kaggle_assets/casmi26-p002-a"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    assets = a_infer.load_assets(ASSETS)
    g = pd.read_parquet(SPLIT / "groups.parquet")
    rows = pd.read_parquet(SPLIT / "rows.parquet")
    ref = a_infer.RefLib(ROOT / "data/raw/train.parquet", assets["structures"], assets["excluded_rows"])
    allowed = rows["fold"].isin(list("01234")).to_numpy() & ref.allowed
    ref.set_allowed(allowed)
    st = assets["structures"].merge(g[["normalized_smiles", "fold"]], on="normalized_smiles")
    keep = (st["fold"] != "J").to_numpy()
    pool = a_infer.build_pool(st, assets["coconut"], keep_train=keep)
    pool_fp = a_infer.fingerprints(pool["smiles"].tolist(), ctx="fork")
    pan = pd.read_parquet(SPLIT / "panels.parquet")
    pan = pan[pan["panel"] == "J-np"]
    ps = pd.read_parquet(SPLIT / "panel_spectra.parquet").merge(pan[["molecule_id"]], on="molecule_id")
    tr = pd.read_parquet(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                                                                    "adduct", "ionization_mode"])
    test = ps.join(tr, on="row").drop(columns="row")
    # §2.2: 当該 J 構造を pool に入れる (COCONUT にあれば既に入っている)
    jg = g[g["group_id"].isin(pan["group_id"])]
    from casmi.pool import structures_from_groups
    js = structures_from_groups(jg).set_index("group_id")
    extra = {m: [(r.key, r.smiles, r.formula, r.mass)] for m, gid in zip(pan["molecule_id"], pan["group_id"])
             for r in js.loc[[gid]].itertuples()}
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sub, stats, sc_inf = a_infer.predict(test, ref, pool, pool_fp, assets["fpnet"], assets["ranker"], device=dev,
                                         stats={}, extra_keys=extra, return_scores=True)
    sol = pan[["molecule_id", "truth_smiles"]].rename(columns={"truth_smiles": "smiles"})
    r = molecule_ranks(sub, sol)
    res = {"infer_mrr25": summarize(r, ci=False)["mrr25"], "stats": stats}
    # 厳密照合 (review I1): panel 側の特徴表に同じ 3 booster の平均スコアを掛けて順位を作り、a_infer と分子ごとに比べる
    import lightgbm as lgb
    fm = pd.read_parquet(ROOT / "data/processed/p002/features_molecule.parquet")
    fm = fm[fm["qid"].str.startswith("J-np:")].copy()
    fm["molecule_id"] = fm["qid"].str.split(":").str[1]
    pool_p = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "smiles"])
    fm["key"] = pool_p["key"].to_numpy()[fm["pidx"].to_numpy()]
    bs = [lgb.Booster(model_file=str(p)) for p in assets["ranker"]]
    cols = bs[0].feature_name()
    fm["score"] = np.mean([b.predict(fm[cols], num_iteration=b.best_iteration) for b in bs], 0)
    from casmi.metric import MAX_RANK, dedupe_candidates
    smi_p = pool_p.set_index("pidx")["smiles"]
    rows = []
    for mid, g_ in fm.groupby("molecule_id"):
        g_ = g_.iloc[np.lexsort((g_["pidx"].to_numpy(), -g_["score"].to_numpy()))]
        rows.append((mid, ";".join(dedupe_candidates(smi_p.reindex(g_["pidx"]).tolist(), MAX_RANK))))
    sub_p = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    r_p = molecule_ranks(sub_p, sol)
    res["panel_seedavg_mrr25"] = summarize(r_p, ci=False)["mrr25"]
    res["strict_rank_agree"] = float((r_p.reindex(r.index) == r).mean())
    res["n_rank_mismatch"] = int((r_p.reindex(r.index) != r).sum())
    # 特徴の列ごとの差 (key で突き合わせ)
    m = fm.merge(sc_inf, on=["molecule_id", "key"], suffixes=("_p", "_i"))
    res["n_cand_panel"], res["n_cand_infer"], res["n_cand_matched"] = len(fm), len(sc_inf), len(m)
    diff = {}
    for c in cols + ["score"]:
        a_, b_ = m[f"{c}_p"].astype(float), m[f"{c}_i"].astype(float)
        both_nan = a_.isna() & b_.isna()
        d = (a_ - b_).abs().where(~both_nan, 0.0).fillna(np.inf)
        diff[c] = {"max_abs": float(d.max()), "frac_gt_1e-4": float((d > 1e-4).mean())}
    res["feature_diff"] = diff
    # panel 側 (seed 0-2) と分子単位で比較
    for s in (0, 1, 2):
        pr = pd.read_parquet(ROOT / f"data/processed/p002/ranker/ranks_s{s}.parquet")
        pr = pr[pr["set"] == "J-np"]
        pr.index = pr.index.str.split(":").str[1]
        rk = pr["rank_full"].where(pr["rank_full"] <= 25, 0).reindex(r.index).fillna(0).astype(int)
        res[f"panel_s{s}_mrr25"] = summarize(rk, ci=False)["mrr25"]
        res[f"rank_agree_s{s}"] = float((rk == r).mean())
    sub.to_csv(out / "parity_jnp_submission.csv", index=False)
    json.dump(res, open(out / "infer_parity_jnp.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
