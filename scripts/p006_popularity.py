#!/usr/bin/env python3
"""PROP-006 R3: CID ごとの SID 数・PMID 数 (人気度。層別の記録だけに使い、特徴には使わない)。

入力: data/processed/p006/popularity/{sid,pmid}_counts.txt.gz (`pigz -dc CID-X.gz | cut -f1 | uniq -c` の出力)
出力: data/processed/p006/popularity/popularity.parquet  cid / n_sid / n_pmid
"""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parent.parent / "data/processed/p006/popularity"


def load(name):
    df = pd.read_csv(D / f"{name}_counts.txt.gz", sep=r"\s+", header=None, names=["n", "cid"], dtype="int64")
    assert len(df) > 1_000_000, f"{name} の件数が少なすぎる"
    return df.groupby("cid")["n"].sum()   # CID-PMID は CID 順でないので uniq -c の断片を足し直す


def main():
    s, p = load("sid"), load("pmid")
    out = pd.DataFrame({"n_sid": s}).join(pd.DataFrame({"n_pmid": p}), how="left").fillna({"n_pmid": 0})
    out = out.astype("int64").reset_index()
    out.to_parquet(D / "popularity.parquet", index=False)
    print(len(out), out[["n_sid", "n_pmid"]].describe().to_string())


if __name__ == "__main__":
    main()
