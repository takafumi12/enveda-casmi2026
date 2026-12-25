#!/usr/bin/env python3
"""enveda-180 / np-examples の正/負イオン m/z オフセット再測 (discussion 743395、PROP-001 #4)。

2 つの物差し:
  A. precursor_mz − 理論値 (label の単同位体質量 ± 陽子、[M+H]+ / [M-H]- のみ)
  B. MS2 内の未開裂 precursor peak (理論値 ±10 mDa 内で最も近い peak) − 理論値 = **MS2 の校正**
理論値は電子質量込みの陽子 1.007276467 を使う。出力: <out>/mz_offset.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
PROTON = 1.007276467


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300_000)
    a = ap.parse_args()
    keys = pl.read_parquet(ROOT / "data/processed/label_keys.parquet", columns=["normalized_smiles", "mono_mass"])
    df = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=[
        "ingest_lib", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs"]).filter(
        pl.col("ingest_lib").is_in(["enveda-180", "enveda-np-examples"]) & pl.col("adduct").is_in(["[M+H]+", "[M-H]-"]))
    df = df.join(keys, on="normalized_smiles")
    e = df.filter(pl.col("ingest_lib") == "enveda-180").sample(n=a.n, seed=0)
    df = pl.concat([e, df.filter(pl.col("ingest_lib") == "enveda-np-examples")])
    sign = pl.when(pl.col("adduct") == "[M+H]+").then(1.0).otherwise(-1.0)
    df = df.with_columns((pl.col("mono_mass") + sign * PROTON).alias("theo"))
    df = df.with_columns(((pl.col("precursor_mz") - pl.col("theo")) * 1e3).alias("prec_mDa"))
    theo = df["theo"].to_numpy()
    ms2 = df["ms2_mzs"].to_list()
    dm = np.full(len(theo), np.nan)
    for i, (t, mz) in enumerate(zip(theo, ms2)):
        if mz is None or len(mz) == 0:
            continue
        d = np.asarray(mz) - t
        j = np.argmin(np.abs(d))
        if abs(d[j]) <= 0.010:
            dm[i] = d[j] * 1e3
    df = df.with_columns(pl.Series("ms2prec_mDa", dm),
                         pl.col("theo").cut([300, 500, 700], labels=["<300", "300-500", "500-700", ">=700"]).alias("mz_bin"))
    res = {}
    for keycols in (["ingest_lib", "adduct"], ["ingest_lib", "adduct", "mz_bin"]):
        g = df.group_by(keycols).agg(
            pl.len().alias("n"), pl.col("prec_mDa").filter(pl.col("prec_mDa").abs() < 10).median().alias("prec_med_mDa"),
            pl.col("ms2prec_mDa").drop_nans().len().alias("n_ms2prec"),
            pl.col("ms2prec_mDa").drop_nans().median().alias("ms2prec_med_mDa")).sort(keycols)
        res["_".join(keycols)] = g.with_columns(pl.col("mz_bin").cast(pl.Utf8) if "mz_bin" in keycols else pl.lit(None)).to_dicts()
        print(g)
    # 同じ行で比べる (review DR2): precursor − MS2 内 precursor peak。選抜の交絡を除いた MS1/MS2 校正差
    df = df.with_columns((pl.col("prec_mDa") - pl.col("ms2prec_mDa")).alias("same_row_mDa"))
    res["same_row_prec_minus_ms2prec"] = df.filter(pl.col("same_row_mDa").is_not_nan()).group_by(
        "ingest_lib", "adduct").agg(pl.len().alias("n"), pl.col("same_row_mDa").median().alias("median_mDa"),
                                    pl.col("prec_mDa").median().alias("prec_med_on_detected_rows")).sort(
        ["ingest_lib", "adduct"]).to_dicts()
    print(res["same_row_prec_minus_ms2prec"])
    for lib in ["enveda-180", "enveda-np-examples"]:
        s = df.filter(pl.col("ingest_lib") == lib)
        pos = s.filter(pl.col("adduct") == "[M+H]+")
        neg = s.filter(pl.col("adduct") == "[M-H]-")
        res[f"gap_{lib}"] = {
            "ms2prec_pos_minus_neg_mDa": float(np.nanmedian(pos["ms2prec_mDa"].to_numpy()) - np.nanmedian(neg["ms2prec_mDa"].to_numpy())),
            "prec_pos_minus_neg_mDa": float(pos["prec_mDa"].filter(pos["prec_mDa"].abs() < 10).median()
                                            - neg["prec_mDa"].filter(neg["prec_mDa"].abs() < 10).median()),
        }
    print(json.dumps({k: v for k, v in res.items() if k.startswith("gap")}, indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mz_offset.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
