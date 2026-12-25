#!/usr/bin/env python3
"""PROP-021 起案の計測 (J は見ない): 候補の事前特徴 (構造だけから作る) の信号の大きさと、J-alt の NP 切り詰めの影響。

1. 事前特徴を候補構造ごとに計算 (学習 query と T-alt の候補のみ): np_score (Ertl NP_Score、split_v2 の groups と同じ関数)・
   sa_score (Ertl SA_Score)・n_ring・n_arom・fsp3・n_sugar (環 O 1 個 + 環炭素に exo O ≥ 2 の 5/6 員環)・n_stereo (潜在的不斉中心)
   identity: 学習 query の正解の np_score が groups.parquet の np_score と一致すること (|差| < 1e-6 の割合を記録)
2. 分子内 AUC (正解 vs 他候補、同点 0.5): 学習 query (fold 0-4) を正解の np_score ≥ 0.48 / < 0.48 に分け、T-alt と並べる
3. ranker の足し算 (PROP-018 G0-2 と同じ設定): fold 0-2 学習・fold 3 早期停止・seed 0-4、A' 27 特徴 vs + 事前特徴。
   T-alt (全分子 np ≥ 0.48 = J-alt と同じ切り詰め) と fold 4 の学習 query (切り詰めなし、np 層別) で 5 本平均の MRR@25 の paired 差。
   被覆は COCONUT に正解 key がある分子 (自然被覆の代理: 正解は学習構造なので train 由来の被覆は数えない)
出力: experiments/evidence/p021-design/{design.json, per_molecule.parquet}、data/processed/p021/prior_feats.parquet
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p021_design.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p011_common import NON_FEAT  # noqa: E402

W = int(os.environ.get("CASMI_MAX_WORKERS", "16"))
OUT_E = ROOT / "experiments/evidence/p021-design"
OUT_D = ROOT / "data/processed/p021"
NP_THR = 0.48
PRIORS = ["pr_np", "pr_sa", "pr_ring", "pr_arom", "pr_fsp3", "pr_sugar", "pr_stereo"]
LGB = dict(objective="lambdarank", metric="ndcg", eval_at=[1, 5, 25], learning_rate=0.05, num_leaves=63,
           min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
           lambdarank_truncation_level=30, verbose=-1, num_threads=W, deterministic=True, force_row_wise=True)

_np_model = None


def _init():
    global _np_model
    from rdkit import RDConfig, RDLogger
    RDLogger.DisableLog("rdApp.*")
    sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "NP_Score"))
    sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import npscorer
    _np_model = npscorer.readNPModel()


def _feat(smi: str):
    import npscorer
    import sascorer
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return [np.nan] * len(PRIORS)
    ri = m.GetRingInfo()
    sugar = 0
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        at = [m.GetAtomWithIdx(i) for i in ring]
        if sum(a.GetSymbol() == "O" for a in at) != 1 or any(a.GetIsAromatic() for a in at):
            continue
        rs = set(ring)
        exo = sum(1 for a in at if a.GetSymbol() == "C"
                  for nb in a.GetNeighbors() if nb.GetIdx() not in rs and nb.GetSymbol() == "O")
        sugar += exo >= 2
    stereo = len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))
    return [npscorer.scoreMol(m, _np_model), sascorer.calculateScore(m), ri.NumRings(),
            D.CalcNumAromaticRings(m), D.CalcFractionCSP3(m), sugar, stereo]


def within_auc(f: pd.DataFrame, col: str) -> pd.Series:
    """分子ごとの AUC (正解 vs 他候補、同点 0.5)。候補 1 本の分子は除く。"""
    r = f.groupby("qid")[col].rank(method="average")
    n = f.groupby("qid")[col].transform("size")
    t = f[f["is_truth"]].assign(r=r[f["is_truth"]], n=n[f["is_truth"]])
    t = t[t["n"] > 1].drop_duplicates("qid")
    return pd.Series(((t["r"] - 1) / (t["n"] - 1)).to_numpy(), index=t["qid"])


def rr_of(f: pd.DataFrame, s: np.ndarray) -> pd.Series:
    f = f.assign(s=s)
    f["r"] = f.groupby("qid")["s"].rank(method="first", ascending=False)
    t = f[f["is_truth"]].groupby("qid")["r"].min()
    return pd.Series(np.where(t <= 25, 1.0 / t, 0.0), index=t.index)


def boot(d: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.choice(d, (n, len(d))).mean(1)
    return [float(d.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def main():
    OUT_E.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "smiles"])
    ftr = pd.read_parquet(ROOT / "data/processed/p008/own/features_molecule.parquet")
    ftr = ftr[ftr["qid"].map(q["set"]) == "train"]
    ftr = ftr[ftr.groupby("qid")["is_truth"].transform("any")].copy()
    ftr["fold"] = ftr["qid"].map(q["fold"]).to_numpy()
    fta = pd.read_parquet(ROOT / "data/processed/p010/talt/features_molecule.parquet")
    qa = pd.read_parquet(ROOT / "data/processed/p010/talt/queries.parquet").set_index("qid")
    cols = [c for c in ftr.columns if c not in NON_FEAT]
    assert len(cols) == 27 and set(cols) <= set(fta.columns), cols

    pf_path = OUT_D / "prior_feats.parquet"
    need = np.union1d(ftr["pidx"].unique(), fta["pidx"].unique())
    if pf_path.exists():
        pf = pd.read_parquet(pf_path)
        assert np.isin(need, pf["pidx"]).all()
    else:
        sm = pool.set_index("pidx").loc[need, "smiles"].tolist()
        with Pool(W, initializer=_init) as p:
            vals = p.map(_feat, sm, chunksize=500)
        pf = pd.DataFrame(vals, columns=PRIORS).assign(pidx=need)
        pf.to_parquet(pf_path, index=False)
    print(f"事前特徴 {len(pf):,} 構造 ({time.time() - t0:.0f}s)、NaN {int(pf[PRIORS].isna().any(axis=1).sum())}", flush=True)
    assert pf["pr_np"].notna().mean() > 0.99 and pf["pr_np"].std() > 0

    def add(f):
        f = f.merge(pf, on="pidx", how="left")
        for c in ("pr_np", "pr_sa"):
            g = f.groupby("qid")[c]
            f[c + "_z"] = (f[c] - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-6)
        return f.sort_values(["qid", "pidx"]).reset_index(drop=True)

    ftr, fta = add(ftr), add(fta)
    pcols = PRIORS + ["pr_np_z", "pr_sa_z"]

    # identity: 正解の np_score = groups の np_score
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "np_score"])
    gnp = g.groupby("group_id")["np_score"].max()
    tt = ftr[ftr["is_truth"]].drop_duplicates("qid")
    tnp = tt["qid"].map(q["group_id"]).map(gnp)
    ident = float((np.abs(tt["pr_np"].to_numpy() - tnp.to_numpy()) < 1e-3).mean())
    uq = pd.Index(ftr["qid"].unique())
    q_np = pd.Series(uq.map(q["group_id"]).map(gnp).to_numpy(), index=uq)
    res = {"n_struct": len(pf), "identity_truth_np_match": ident,
           "train_truth_np_lt_thr": float((q_np < NP_THR).mean())}
    print("identity", ident, "np<thr", res["train_truth_np_lt_thr"], flush=True)

    # 2. 分子内 AUC
    hi = q_np[q_np >= NP_THR].index
    lo = q_np[q_np < NP_THR].index
    auc = {}
    for c in PRIORS:
        a_tr = within_auc(ftr, c)
        a_ta = within_auc(fta, c)
        auc[c] = {"train_np_hi": boot(a_tr.reindex(hi).dropna().to_numpy()),
                  "train_np_lo": boot(a_tr.reindex(lo).dropna().to_numpy()),
                  "talt": boot(a_ta.dropna().to_numpy())}
    res["within_auc"] = auc
    print(json.dumps(auc, indent=0)[:2000], flush=True)

    # 3. ranker の足し算
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    key = pool.set_index("pidx")["key"]

    def covered(f):
        t = f[f["is_truth"]]
        return set(t.loc[t["pidx"].map(key).isin(coco), "qid"])

    cov_ta, f4 = covered(fta), ftr[ftr["fold"] == "4"]
    cov_f4 = covered(f4)
    fit, es = ftr[ftr["fold"].isin(list("012"))], ftr[ftr["fold"] == "3"]

    w_lo = float(os.environ.get("P021_W_LO", "1"))     # 学習行の重み: 正解 np < 0.48 の query は w_lo (np-examples の 25% に合わせるなら 0.143)

    def ds(d, cs):
        w = np.where(d["qid"].map(q_np).to_numpy() >= NP_THR, 1.0, w_lo)
        return lgb.Dataset(d[cs], d["is_truth"].astype(int), weight=w if w_lo != 1 else None,
                           group=d.groupby("qid", sort=True).size().to_numpy())

    sc = {}
    for arm, cs in (("A", cols), ("P", cols + pcols)):
        s_ta, s_f4, gains = 0, 0, []
        for s in range(5):
            p = dict(LGB, seed=s, bagging_seed=s, feature_fraction_seed=s)
            m = lgb.train(p, ds(fit, cs), 3000, valid_sets=[ds(es, cs)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            s_ta = s_ta + m.predict(fta[cs], num_iteration=m.best_iteration) / 5
            s_f4 = s_f4 + m.predict(f4[cs], num_iteration=m.best_iteration) / 5
            gains.append(dict(zip(cs, m.feature_importance("gain"))))
            print(f"{arm} seed {s} iter {m.best_iteration} ({time.time() - t0:.0f}s)", flush=True)
        sc[arm] = (rr_of(fta, s_ta), rr_of(f4, s_f4))
        if arm == "P":
            gsum = pd.DataFrame(gains).mean()
            res["gain_share_priors"] = float(gsum[pcols].sum() / gsum.sum())
            res["gain_priors"] = (gsum[pcols] / gsum.sum()).round(4).to_dict()
    ta = pd.DataFrame({"A": sc["A"][0], "P": sc["P"][0]})
    ta = ta.assign(cov=ta.index.isin(cov_ta))
    ta["d"] = np.where(ta["cov"], ta["P"] - ta["A"], 0.0)
    f4r = pd.DataFrame({"A": sc["A"][1], "P": sc["P"][1]})
    f4r = f4r.assign(cov=f4r.index.isin(cov_f4), np_=f4r.index.map(q_np))
    f4r["d"] = np.where(f4r["cov"], f4r["P"] - f4r["A"], 0.0)
    res["ranker"] = {
        "talt_natural": {"n": len(ta), "coverage": float(ta["cov"].mean()),
                         "mrr_A": float(np.where(ta["cov"], ta["A"], 0).mean()), "diff": boot(ta["d"].to_numpy())},
        "fold4_all": {"n": len(f4r), "coverage": float(f4r["cov"].mean()), "diff": boot(f4r["d"].to_numpy())},
        "fold4_np_hi": {"n": int((f4r["np_"] >= NP_THR).sum()), "diff": boot(f4r.loc[f4r["np_"] >= NP_THR, "d"].to_numpy())},
        "fold4_np_lo": {"n": int((f4r["np_"] < NP_THR).sum()), "diff": boot(f4r.loc[f4r["np_"] < NP_THR, "d"].to_numpy())},
    }
    sfx = "" if w_lo == 1 else f"_wlo{w_lo:g}"
    res["w_lo"] = w_lo
    pd.concat([ta.assign(set="T-alt"), f4r.assign(set="fold4")]).reset_index(names="qid").to_parquet(
        OUT_E / f"per_molecule{sfx}.parquet", index=False)
    json.dump(res, open(OUT_E / f"design{sfx}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res["ranker"], indent=1), "\ngain_share", res["gain_share_priors"], flush=True)
    print(f"DONE p021-design ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
