#!/usr/bin/env python3
"""PROP-017: gate 0 / 判定用の候補表を組む (A' 側と PubChem 側)。

PubChem 側 (分子 × 上位 100 本、PROP-010 の 2 段の表 K1 = 2,000、A' と key 重複除去済み):
  qid / key / r2 / s2 / s1 / r1 / logwin (窓の行数の log) / mf (MetFrag mf_mean) / sim5 / sim1 / is_truth
  sim5・sim1 = ECFP4 Tanimoto の、A' の候補のうち **A' の FPNet の対数尤度の上位 5 件** の最大 / 1 位との値。
  (§2.2 の「A' の上位 5 件」は、学習 fold の query では A' の ranker が in-sample なので、全 set で同じ定義になる FPNet 順に置き換える)
A' 側 (T-alt と J、分子 × 候補): qid / key / s (決定的 run1 の 5 本平均の score) / pos / is_truth
logits の規則は PROP-010 と同じ OOF: J は 2 half の平均、学習 fold・T-alt は自 group と逆の half 1 本。
A' の候補 (自然被覆): J は強制挿入行を除く (J-c1 の jc1_reference は残す)、学習 fold・T-alt は自 group の構造のうち COCONUT に無いものを除く。
出力: data/processed/p017/data/{talt,train,jt0}_{pc,a}.parquet
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p017_data.py --sets talt,train,jt0
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.fp import loglik  # noqa: E402
from casmi.oof import oof_half  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

P = ROOT / "data/processed"
SPLIT = P / "splits/split_v2"
POOL = Path(os.environ.get("P017_POOL", P / "p010/pool_m1b"))   # PROP-020 F100+R1: PubChem の候補が増えた pool
OUT = Path(os.environ.get("P017_OUT", P / "p017/data"))
SETS = {
    "talt": {"qdir": P / "p010/talt", "pc": P / "p010/pc/talt_t0_k1cmp_v2.parquet", "mf": P / "p010/m1b/talt/metfrag.parquet",
             "base": P / "p016/base_talt/t0", "sets": ["T-alt"]},
    "train": {"qdir": P / "p008/own", "pc": P / "p010/pc/t0_k1x2000_fix.parquet", "mf": P / "p010/m1b/t0/metfrag.parquet",
              "base": None, "sets": ["train"], "folds": list("0123")},
    "jt0": {"qdir": P / "p008/own", "pc": P / "p010/pc/t0_k1x2000_fix.parquet", "mf": P / "p010/m1b/t0/metfrag.parquet",
            "base": P / "p016/base_j/t0", "sets": ["J-alt", "J-np", "J-c1"]},
    "jt101": {"qdir": P / "p008/own_rs101", "pc": P / "p010/pc/t101_k1x2000.parquet", "mf": P / "p010/m1b/t101/metfrag.parquet",
              "base": P / "p016/base_j/t101", "sets": ["J-alt"]},
    "jt102": {"qdir": P / "p008/own_rs102", "pc": P / "p010/pc/t102_k1x2000.parquet", "mf": P / "p010/m1b/t102/metfrag.parquet",
              "base": P / "p016/base_j/t102", "sets": ["J-alt"]},
}
# PROP-020 F100+R1: J の表だけを F100×2 の logits (J 側) で作り直す (R1 の学習行 = train は作り直さない)
if os.environ.get("P017_VARIANT") == "f100":
    F = P / "p020"
    for _n, _e in (("jt0", "t0"), ("jt101", "t101"), ("jt102", "t102")):
        SETS[_n].update(qdir=F / "f100r1" / _e, pc=F / "pc" / f"{_e}.parquet", mf=F / "mf" / f"{_e}.parquet",
                        base=F / "base_f100_ap" / _e)
G = {}


def a_natural(q: pd.DataFrame, cand: pd.DataFrame) -> dict:
    """qid → A' の自然被覆の候補 pidx の配列 (p010_pubchem_cands.a_prime_keys と同じ規則)。"""
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key", "j_group"])
    key, jg = pool["key"].to_numpy(), pool["j_group"].to_numpy()
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "group_id"])
    own = g.groupby("group_id")["metric_key"].apply(set).to_dict()
    coco = set(pd.read_parquet(P / "candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    jc1 = pd.read_parquet(SPLIT / "jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    out = {}
    for qid, d in cand[cand["qid"].isin(q.index)].groupby("qid"):
        px = d["pidx"].to_numpy()
        k = key[px]
        info = q.loc[qid]
        if info["set"].startswith("J-"):
            keep = (jg[px] < 0) | ((info["set"] == "J-c1") & pd.Series(k).isin(jc1_keys).to_numpy())
        else:
            o = own.get(int(info["group_id"]), set())
            keep = np.array([(kk not in o) or (kk in coco) for kk in k])
        out[qid] = px[keep]
    return out


def unpack6930(rows):
    return np.unpackbits(G["fp6930"][rows], axis=1)[:, :6930].astype(bool)


def tanimoto(a_rows, b_rows):
    """ECFP4 (uint64 × 32) の Tanimoto [len(a), len(b)]。"""
    A, B = G["fp"][a_rows], G["fp"][b_rows]
    inter = np.bitwise_count(A[:, None, :] & B[None, :, :]).sum(2)
    ca, cb = np.bitwise_count(A).sum(1), np.bitwise_count(B).sum(1)
    return inter / np.maximum(ca[:, None] + cb[None, :] - inter, 1)


def work(task):
    qid, lp, a_px, pc_px = task
    if len(a_px) == 0:
        return qid, np.full(len(pc_px), np.nan), np.full(len(pc_px), np.nan)
    bits = unpack6930(a_px)
    s = np.stack([loglik(lp[j], bits) for j in range(len(lp))], 1).mean(1)
    top = a_px[np.argsort(-s, kind="stable")[:5]]
    if len(pc_px) == 0:
        return qid, np.zeros(0), np.zeros(0)
    t = tanimoto(pc_px, top)
    return qid, t.max(1), t[:, 0]


def build(name: str, workers: int):
    cfg = SETS[name]
    t0 = time.time()
    q = pd.read_parquet(cfg["qdir"] / "queries.parquet").set_index("qid")
    q = q[q["set"].isin(cfg["sets"])]
    if "folds" in cfg:
        q = q[q["fold"].astype(str).isin(cfg["folds"])]
    pc = pd.read_parquet(cfg["pc"])
    if "k1" in pc:
        pc = pc[pc["k1"] == 2000]
    pc = pc[pc["qid"].isin(q.index)].sort_values(["qid", "r2"]).reset_index(drop=True)
    assert len(pc), f"{name}: PubChem の表が空"
    mol = pd.read_parquet(str(cfg["pc"]).replace(".parquet", ".mol.parquet"), columns=["qid", "window_n"]).set_index("qid")
    pc["logwin"] = np.log1p(mol["window_n"].reindex(pc["qid"]).to_numpy())
    assert np.isfinite(pc["logwin"]).all(), f"{name}: 窓の行数の欠損"
    pool = pd.read_parquet(POOL / "pool.parquet", columns=["pidx", "key"])
    pidx_of = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    pidx_of = pidx_of[~pidx_of.index.duplicated()]
    pc["pidx"] = pidx_of.reindex(pc["key"]).to_numpy()
    assert pc["pidx"].notna().all(), f"{name}: PubChem の候補が pool_m1b に無い"
    pc["pidx"] = pc["pidx"].astype(np.int64)
    mf = pd.read_parquet(cfg["mf"], columns=["qid", "pidx", "mf_mean"])
    pc = pc.merge(mf[mf["qid"].isin(q.index)], on=["qid", "pidx"], how="left")
    print(f"{name}: MetFrag の付いた PubChem 行 {pc['mf_mean'].notna().mean():.4f}", flush=True)
    assert pc["mf_mean"].notna().mean() > 0.99, f"{name}: MetFrag が PubChem の候補に付いていない"
    pc["mf"] = pc["mf_mean"].fillna(0.0)
    # A' の自然被覆の候補と FPNet 上位 5 件
    cand = pd.read_parquet(cfg["qdir"] / "cand.parquet", columns=["qid", "pidx"])
    anat = a_natural(q, cand)
    qs = pd.read_parquet(cfg["qdir"] / "query_spectra.parquet")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    LP = [np.load(cfg["qdir"] / f"logits_h{h}.npy", mmap_mode="r") for h in (0, 1)]
    assert all(len(x) == len(qs) for x in LP), f"{name}: A' の logits の行数が query_spectra と違う"
    G.update(fp=np.load(POOL / "fp.npy", mmap_mode="r"), fp6930=np.load(POOL / "fp6930.npy", mmap_mode="r"))
    pcg = pc.groupby("qid").indices
    tasks = []
    for qid in q.index:
        p = pos[qid]
        if q.loc[qid, "set"].startswith("J-"):
            lp = (LP[0][p].astype(np.float32) + LP[1][p].astype(np.float32)) / 2
        else:
            h = int(oof_half(q.loc[qid, "group_id"], 0))
            lp = LP[1 - h][p].astype(np.float32)
        ix = pcg.get(qid, np.zeros(0, np.int64))
        tasks.append((qid, lp, anat.get(qid, np.zeros(0, np.int64)), pc["pidx"].to_numpy()[ix]))
    sim5 = np.full(len(pc), np.nan)
    sim1 = np.full(len(pc), np.nan)
    with get_context("fork").Pool(workers) as pl:
        for qid, a5, a1 in pl.imap_unordered(work, tasks, chunksize=32):
            ix = pcg.get(qid)
            if ix is not None and len(ix):
                sim5[ix], sim1[ix] = a5, a1
    pc["sim5"], pc["sim1"] = sim5, sim1
    print(f"{name}: 類縁の欠損 (A' の候補 0 件の分子) {np.isnan(sim5).mean():.4f}", flush=True)
    pc["sim5"] = pc["sim5"].fillna(0.0)
    pc["sim1"] = pc["sim1"].fillna(0.0)
    tk = {u: truth_keyset(x) for u, x in q["truth_smiles"].items()}
    assert pc["is_truth"].equals(pd.Series([k in tk[u] for u, k in zip(pc["qid"], pc["key"])], index=pc.index)), "is_truth の不一致"
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["qid", "key", "smiles", "r2", "s2", "s1", "r1", "logwin", "mf", "sim5", "sim1", "is_truth"]
    pc[cols].to_parquet(OUT / f"{name}_pc.parquet", index=False)
    if cfg["base"] is not None:
        cs = [pd.read_parquet(cfg["base"] / f"cands_s{s}.parquet") for s in range(5)]
        allc = pd.concat(cs)
        allc = allc[(allc["pos"] > 0) & allc["qid"].isin(q.index)]
        assert (allc.groupby(["qid", "key"]).size() == 5).all(), "seed 間で候補が揃っていない"
        a = allc.groupby(["qid", "key"], sort=False)["s"].mean().reset_index()
        a = a.sort_values(["qid", "s", "key"], ascending=[True, False, True])
        a["pos"] = a.groupby("qid").cumcount() + 1
        a["is_truth"] = [k in tk[u] for u, k in zip(a["qid"], a["key"])]
        a.to_parquet(OUT / f"{name}_a.parquet", index=False)
    q[["set", "group_id", "fold", "truth_smiles"]].to_parquet(OUT / f"{name}_q.parquet")
    print(f"{name}: 分子 {len(q):,} / PubChem 行 {len(pc):,} / 正解を含む分子 {pc.groupby('qid')['is_truth'].any().sum():,} "
          f"({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="talt,train,jt0")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    a = ap.parse_args()
    for s in a.sets.split(","):
        build(s, a.workers)


if __name__ == "__main__":
    main()
