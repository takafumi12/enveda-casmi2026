#!/usr/bin/env python3
"""train.parquet のメタ列表 (spectrum 列 ms2_mzs / ms2_normalized_intensities を除く) + 行番号 `row` (uint32、0-based)。

多くのスクリプトが spectrum を読まずにメタだけ引くための表。行番号は split の `row` と同じ (= train.parquet の行順)。
出力の既定は data/processed/train_meta.parquet。既存があれば止まる (--out で別名に書いて照合する)。

  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/build_train_meta.py [--out PATH] [--check data/processed/train_meta.parquet]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data/raw/train.parquet"
SPEC_COLS = {"ms2_mzs", "ms2_normalized_intensities"}


def build() -> pl.DataFrame:
    cols = [c for c in pq.read_schema(TRAIN).names if c not in SPEC_COLS]
    df = pl.read_parquet(TRAIN, columns=cols)
    assert len(df) > 2_000_000, f"train の行数が少なすぎる: {len(df)}"
    return df.with_row_index("row").with_columns(pl.col("row").cast(pl.UInt32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/processed/train_meta.parquet"))
    ap.add_argument("--check", default=None, help="照合する既存ファイル (列名・型・行・値の完全一致を見る)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} は既に存在する (上書きしない。照合は --out を別名にして --check で)")
    df = build()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    print(f"wrote {out}: {df.shape}")
    if a.check:
        new, old = pq.read_table(out), pq.read_table(a.check)
        print("schema 一致:", new.schema.equals(old.schema))
        print("値 一致 (Table.equals):", new.equals(old))
        if not new.equals(old):
            for c in old.column_names:
                if c not in new.column_names or not new[c].equals(old[c]):
                    print("  差分のある列:", c)


if __name__ == "__main__":
    main()
