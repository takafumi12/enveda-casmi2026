#!/usr/bin/env python3
"""PROP-010 G0-5: A' の FPNet で PubChem 窓を並べるときの 6,930 bit FP の計算時間 (単独 1 コア)。

1. J-alt の分子の窓から SMILES を抜き取り、1 構造あたりの秒を部品別に計る
   (parse / ECFP4 4096 / ECFP6 4096 / RDKitFP 2048 / MACCS、比較として A の ECFP4 (casmi.fp.ecfp4_bits))
2. PROP-006 の単独計測 (rank_gate_timing_clean_t0_k{K}.parquet、J-alt 全 1,500 分子) の分子ごとの秒から
   A の ECFP の時間を差し引き、窓の件数 × 6,930 bit FP の秒を足して、分子ごとの秒と時間規則を外挿する
   (400 × p99 × 2 + A' 本体 959 s) × 1.5 < 9h
3. 2 段絞り込み (A の FPNet で上位 K1 → その K1 本だけ 6,930 bit FP) の場合も同じ外挿
4. 学習行 (fold 0-4 の学習分子、t0) の窓の和集合の構造数 → 一意化した FP の総 CPU 時間

  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p010_g0_fptime.py --out experiments/evidence/p010-g0/fptime.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.fp import ecfp4_bits  # noqa: E402
from casmi.pool import neutral_mass  # noqa: E402
from casmi.pubchem import PubChemIndex  # noqa: E402

A_PRIME_SEC = 959.0       # p008-own-kaggle-run の Kaggle 実測
KAGGLE = 1.5              # PROP-006 §6.3 の Kaggle の CPU 速度係数
P006 = ROOT / "data/processed/p006"


def rule_h(p99: float) -> float:
    return (400 * p99 * 2 + A_PRIME_SEC) * KAGGLE / 3600


def bench(smiles: list[str]) -> dict:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    t = dict.fromkeys(["parse", "ecfp4", "ecfp6", "rdkitfp", "maccs", "a_ecfp4"], 0.0)
    n = 0
    for s in smiles:
        t0 = time.perf_counter()
        m = Chem.MolFromSmiles(s)
        t1 = time.perf_counter()
        if m is None:
            continue
        m2.GetFingerprintAsNumPy(m)
        t2 = time.perf_counter()
        m3.GetFingerprintAsNumPy(m)
        t3 = time.perf_counter()
        rk.GetFingerprintAsNumPy(m)
        t4 = time.perf_counter()
        MACCSkeys.GenMACCSKeys(m)
        t5 = time.perf_counter()
        ecfp4_bits(s)
        t6 = time.perf_counter()
        for k, v in zip(t, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5]):
            t[k] += v
        n += 1
    assert n > 0, "FP を 1 件も計算できない"
    per = {k: v / n for k, v in t.items()}
    per["pub_total"] = per["parse"] + per["ecfp4"] + per["ecfp6"] + per["rdkitfp"] + per["maccs"]
    per["n"] = n
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-smiles", type=int, default=3000)
    ap.add_argument("--k1", default="500,1000,2000")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    ix = PubChemIndex()
    tc = pd.read_parquet(P006 / "rank_gate_timing_clean_t0_k100.parquet")
    assert len(tc) == 1500 and tc["pc_window_n"].notna().all()
    # 1. 窓から SMILES を抜き取る (窓の大きさに比例した重み = 処理時間に効く構造の分布)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    qs = qs.merge(meta, on="row", how="left")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    jalt = qs[qs["qid"].isin(q.loc[q["set"] == "J-alt", "qid"])]
    rows = []
    for qid, d in jalt.groupby("qid"):
        w = ix.window(d["m"].to_numpy())
        if len(w):
            rows.append(rng.choice(w, min(len(w), 5), replace=False))
    rows = np.concatenate(rows)
    rows = rng.choice(rows, min(a.n_smiles, len(rows)), replace=False)
    t0 = time.time()
    per = bench(ix.smiles(rows))
    print("1 構造あたり (ms):", {k: round(v * 1e3, 3) for k, v in per.items() if k != "n"}, flush=True)
    # 2. 全窓を 6,930 bit FP で並べる場合の外挿 (J-alt 全 1,500 分子、単独計測の実測から)
    n = tc["pc_window_n"].to_numpy(float)
    base = tc["t_total"].to_numpy() - tc["t_ecfp"].to_numpy()
    res = {"per_structure_sec": per, "a_prime_sec": A_PRIME_SEC, "kaggle_factor": KAGGLE, "scenarios": {}}
    full = base + n * per["pub_total"]
    res["scenarios"]["full_window_6930"] = {"p50": float(np.median(full)), "p90": float(np.quantile(full, .9)),
                                            "p99": float(np.quantile(full, .99)), "rule_h": rule_h(float(np.quantile(full, .99)))}
    # 3. 2 段: A の ECFP4 FPNet で窓全体を並べ (実測の t_ecfp)、上位 K1 本だけ 6,930 bit FP
    for k1 in map(int, a.k1.split(",")):
        two = tc["t_total"].to_numpy() + np.minimum(n, k1) * per["pub_total"]
        res["scenarios"][f"two_stage_k1_{k1}"] = {"p50": float(np.median(two)), "p90": float(np.quantile(two, .9)),
                                                   "p99": float(np.quantile(two, .99)), "rule_h": rule_h(float(np.quantile(two, .99)))}
    # 4. 学習行の窓の和集合 (fold 0-4、t0)
    tr = qs[qs["qid"].isin(q.loc[q["set"] == "train", "qid"])]
    allw = [ix.window(d["m"].to_numpy()) for _, d in tr.groupby("qid")]
    tot = int(sum(len(w) for w in allw))
    uni = int(len(np.unique(np.concatenate(allw))))
    res["train_rows"] = {"n_mol": len(allw), "window_rows_total": tot, "window_rows_unique": uni,
                         "cpu_h_full_6930_unique": uni * per["pub_total"] / 3600,
                         "window_median": float(np.median([len(w) for w in allw]))}
    for k1 in map(int, a.k1.split(",")):
        res["train_rows"][f"cpu_h_two_stage_k1_{k1}_upper"] = sum(min(len(w), k1) for w in allw) * per["pub_total"] / 3600
    res["seconds"] = round(time.time() - t0)
    print(json.dumps({k: v for k, v in res.items() if k != "per_structure_sec"}, ensure_ascii=False, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
