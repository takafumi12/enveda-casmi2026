#!/usr/bin/env python3
"""PROP-020 F100+R1: J の PubChem 候補 (F100 で作り直した表) の MetFrag を pool_m1c の pidx で用意する。

既存の値 (data/processed/p010/m1b/<抽出>/metfrag.parquet、pool_m1b の pidx) を (qid, key) で引き継ぎ、無い組だけを
scripts/p002_metfrag.py で計算する (同じ関数・同じ spectrum)。
  prepare: <work>/<抽出>/cand.parquet (計算が要る (qid, pidx) だけ) と query_spectra の symlink
  merge  : 引き継ぎ + 計算 → data/processed/p020/mf/<抽出>.parquet (qid / pidx / mf_mean / mf_max / mf_npeak_max)
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_r1_mf.py prepare|merge
"""
import argparse
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data/processed"
EXS = {"t0": P / "p002", "t101": P / "p005_rs101", "t102": P / "p005_rs102"}
WORK = P / "p020/mf_work"
OUT = P / "p020/mf"


def tables(ex):
    pool_c = pd.read_parquet(P / "p020/pool_m1c/pool.parquet", columns=["pidx", "key"])
    kc = pd.Series(pool_c["pidx"].to_numpy(), index=pool_c["key"])
    kc = kc[~kc.index.duplicated()]
    pc = pd.read_parquet(P / "p020/pc" / f"{ex}.parquet", columns=["qid", "key"]).drop_duplicates()
    pc["pidx"] = kc.reindex(pc["key"]).to_numpy()
    assert pc["pidx"].notna().all(), f"{ex}: PubChem の候補が pool_m1c に無い"
    pc["pidx"] = pc["pidx"].astype("int64")
    pool_b = pd.read_parquet(P / "p010/pool_m1b/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
    old = pd.read_parquet(P / "p010/m1b" / ex / "metfrag.parquet")
    old["key"] = pool_b.reindex(old["pidx"]).to_numpy()
    old = old.drop(columns=["pidx"]).drop_duplicates(["qid", "key"])
    m = pc.merge(old, on=["qid", "key"], how="left")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "merge"])
    a = ap.parse_args()
    for ex, src in EXS.items():
        m = tables(ex)
        need = m[m["mf_mean"].isna() & m["mf_max"].isna()][["qid", "pidx"]]
        w = WORK / ex
        if a.step == "prepare":
            w.mkdir(parents=True, exist_ok=True)
            need.to_parquet(w / "cand.parquet", index=False)
            qs = w / "query_spectra.parquet"
            if not qs.exists():
                os.symlink(src / "query_spectra.parquet", qs)
            print(ex, f"PubChem 行 {len(m):,} / 引き継ぎ {len(m) - len(need):,} / 計算 {len(need):,}", flush=True)
        else:
            new = pd.read_parquet(w / "metfrag.parquet") if len(need) else pd.DataFrame(columns=["qid", "pidx", "mf_mean", "mf_max", "mf_npeak_max"])
            assert len(new) == len(need), f"{ex}: 計算した MetFrag の行数が違う"
            got = m.dropna(subset=["mf_mean", "mf_max"], how="all")[["qid", "pidx", "mf_mean", "mf_max", "mf_npeak_max"]]
            mf = pd.concat([got, new], ignore_index=True)
            assert len(mf) == len(m) and not mf.duplicated(["qid", "pidx"]).any()
            OUT.mkdir(parents=True, exist_ok=True)
            mf.to_parquet(OUT / f"{ex}.parquet", index=False)
            print(ex, f"MetFrag {len(mf):,} 行 (mf_mean 非欠損 {mf['mf_mean'].notna().mean():.4f})", flush=True)


if __name__ == "__main__":
    main()
