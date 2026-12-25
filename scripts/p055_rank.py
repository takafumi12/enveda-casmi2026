#!/usr/bin/env python3
"""PROP-055 自前の組 (S): 学習行の FPNet 4 列を A-pos で作り直して自前 ranker を学習し直し、J の 2 種の z で採点する。

学習行 = data/processed/p008/own/features_molecule.parquet の set train (fold 0-3 学習・fold 4 早期停止、p011_rank.py と同じ行・設定・
  LGB_PARAMS、決定的・16 スレッド)。露出分子 (scripts/p055_trainlogits.py の keep.parquet) の FPNet 4 列だけを作り直す
  (式は features.py / p049_feat.fp_cols と同じ: 残した行の対数尤度の平均・最大、_rk・_gap)。
model の族:
  base  = 既存の特徴表のまま seed 0-4 (R0 (a): data/processed/ranker_det_v1/run1/models/A_s* と model の文字列が同一)
  ctl   = 露出分子を全行の keep で同じ経路に通した logits (経路の対照) で seed 0 (記述: 経路のずれの churn)
  apos  = 露出分子の残した行だけ (新 ranker) で seed 0-9
  old   = data/processed/ranker_floor_v3/models/A_s0-9 (旧 ranker、s0-4 = A'v3 run1)
J の z: ctl / apos = data/processed/p049/feat/{ctl,apos}/{t0,t101,t102}.parquet (F100 の J の行)
出力: data/processed/p055/rank/models/{base,ctl,apos}_s*.txt、data/processed/p055/rank/scores/<族>_s<seed>_<z>_<抽出>.npy
  (J の行の score、行の順は p049/feat の表のまま)、experiments/evidence/p055-r0/rank.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_rank.py
"""
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.fp import loglik  # noqa: E402
from p011_common import NON_FEAT, CandExporter  # noqa: E402
from p011_rank import LGB_PARAMS, load  # noqa: E402

P = ROOT / "data/processed"
OUT = P / "p055/rank"
EV = ROOT / "experiments/evidence/p055-r0"
FPC = ["fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"]
TAGS = ["t0", "t101", "t102"]
G = {}


def fp_cols(L, pids):
    bits = np.unpackbits(G["fpm"][pids], axis=1)[:, :L.shape[1]]
    ll = np.stack([loglik(L[j], bits) for j in range(len(L))], 1)
    df = pd.DataFrame({"fp_ll_mean": ll.mean(1), "fp_ll_max": ll.max(1)})
    v = df["fp_ll_mean"].fillna(df["fp_ll_mean"].min() if df["fp_ll_mean"].notna().any() else 0)
    df["fp_ll_mean_rk"] = v.rank(ascending=False, method="min")
    df["fp_ll_mean_gap"] = v - v.max()
    df.insert(0, "pidx", pids)
    return df


def work(qid):
    pids = G["pids"][qid]
    g = G["keep"][qid]
    pos_all = g["qs_pos"].to_numpy()
    pos_k = g.loc[g["keep"], "qs_pos"].to_numpy()
    out = {}
    for var, arr, pos in (("base", "base", pos_all), ("ctl", "ctl", pos_all), ("apos", "apos", pos_k)):
        L = G[arr][pos].astype(np.float32)
        assert np.isfinite(L).all(), (qid, var)
        out[var] = fp_cols(L, pids).assign(qid=qid)
    return out


def train(fit, es, cols, seed):
    def ds(d):
        d = d.sort_values(["qid", "pidx"])
        return lgb.Dataset(d[cols], d["is_truth"].astype(int), group=d.groupby("qid", sort=True).size().to_numpy(),
                           free_raw_data=False)
    p = dict(LGB_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    return lgb.train(p, ds(fit), 3000, valid_sets=[ds(es)], valid_names=["fold4"],
                     callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])


def main():
    t0 = time.time()
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    assert int(LGB_PARAMS["num_threads"]) == 16, "決定的な一致は 16 スレッドのときだけ (CASMI_MAX_WORKERS=16)"
    ex = CandExporter()
    q = ex.q.set_index("qid")
    f0 = load(P / "p008/own", q, False)
    f0["set"] = q["set"].reindex(f0["qid"]).to_numpy()
    f0["fold"] = q["fold"].reindex(f0["qid"]).to_numpy()
    cols = [c for c in f0.columns if c not in NON_FEAT and c not in ("set", "fold")]
    assert len(cols) == 27, f"特徴数 {len(cols)}"
    tr = f0[f0["set"] == "train"]
    tr = tr[tr.groupby("qid")["is_truth"].transform("any")].reset_index(drop=True)
    kp = pd.read_parquet(P / "p055/trainlogits/keep.parquet")
    exp_q = sorted(set(kp.loc[kp["exposed"], "qid"]) & set(tr["qid"]))
    G.update(fpm=np.load(P / "p008/p1/pool_v1_fp6930.npy"),
             base=np.load(P / "p055/trainlogits/oof_base.npy", mmap_mode="r"),
             ctl=np.load(P / "p055/trainlogits/oof_ctl.npy", mmap_mode="r"),
             apos=np.load(P / "p055/trainlogits/oof_apos.npy", mmap_mode="r"),
             keep={k: g for k, g in kp[kp["qid"].isin(exp_q)].groupby("qid", sort=False)},
             pids={k: g["pidx"].to_numpy() for k, g in tr[tr["qid"].isin(exp_q)].groupby("qid", sort=False)})
    new = {v: [] for v in ("base", "ctl", "apos")}
    with get_context("fork").Pool(16) as p:
        for o in p.imap_unordered(work, exp_q, chunksize=8):
            for v in new:
                new[v].append(o[v])
    rep = {"n_train_rows": len(tr), "n_train_mol": int(tr["qid"].nunique()), "n_exposed_in_train": len(exp_q),
           "n_exposed_by_fold": tr[tr["qid"].isin(exp_q)].groupby("fold")["qid"].nunique().to_dict()}
    key = tr[["qid", "pidx"]]
    tabs = {}
    for v, lst in new.items():
        n = pd.concat(lst, ignore_index=True)
        m = key.merge(n, on=["qid", "pidx"], how="left", validate="one_to_one")
        hit = m["fp_ll_mean"].notna().to_numpy()
        assert hit.sum() == len(n), f"{v}: 作り直した行が特徴表と対応しない"
        g = tr.copy()
        for c in FPC:
            g.loc[hit, c] = m.loc[hit, c].to_numpy().astype(g[c].dtype)
        nd = {c: int((g[c].to_numpy() != tr[c].to_numpy()).sum()) for c in FPC}
        rep[f"{v}_changed_rows"] = nd
        tabs[v] = g
    # R0 (c) の学習行版: base の経路で作り直した露出分子の 4 列が既存とビット一致
    assert sum(rep["base_changed_rows"].values()) == 0, f"R0: base で作り直した学習行の FPNet 列が既存と違う {rep['base_changed_rows']}"
    print(json.dumps(rep, default=int), f"{time.time() - t0:.0f}s", flush=True)
    # J の特徴 (p049 の ctl / apos)
    jf = {(z, e): pd.read_parquet(P / f"p049/feat/{z}/{e}.parquet") for z in ("ctl", "apos") for e in TAGS}
    for (z, e), f in jf.items():
        assert list(f[["qid", "pidx"]].itertuples(index=False)) == list(jf[("ctl", e)][["qid", "pidx"]].itertuples(index=False))

    def score_all(fam, s, m):
        for (z, e), f in jf.items():
            sc = m.predict(f[cols], num_iteration=m.best_iteration)
            assert np.isfinite(sc).all() and np.std(sc) > 0
            np.save(OUT / "scores" / f"{fam}_s{s}_{z}_{e}.npy", sc)

    plan = [("base", s) for s in range(5)] + [("ctl", 0)] + [("apos", s) for s in range(10)]
    rep["models"] = {}
    for fam, s in plan:
        t = time.time()
        d = tabs[fam]
        fit, es = d[d["fold"].isin(list("0123"))], d[d["fold"] == "4"]
        m = train(fit, es, cols, s)
        path = OUT / "models" / f"{fam}_s{s}.txt"
        m.save_model(path)
        info = {"best_iter": m.best_iteration, "sec": round(time.time() - t, 1)}
        if fam == "base":
            ref = (P / f"ranker_det_v1/run1/models/A_s{s}.txt").read_text()
            info["identical_to_run1"] = path.read_text() == ref
            assert info["identical_to_run1"], f"R0 (a) 不通過: base seed {s} が A'v3 run1 と違う"
        else:
            score_all(fam, s, m)
        rep["models"][f"{fam}_s{s}"] = info
        print(fam, s, json.dumps(info), flush=True)
    for s in range(10):
        m = lgb.Booster(model_file=str(P / f"ranker_floor_v3/models/A_s{s}.txt"))
        score_all("old", s, m)
    for e in TAGS:
        jf[("ctl", e)][["qid", "pidx"]].to_parquet(OUT / "scores" / f"keys_{e}.parquet", index=False)
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(EV / "rank.json", "w"), ensure_ascii=False, indent=1, default=int)
    print("DONE p055_rank", flush=True)


if __name__ == "__main__":
    main()
