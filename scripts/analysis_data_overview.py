#!/usr/bin/env python3
"""train の概観 (PROP-001 #4) と G2 label key 集計。出力: <out>/overview.json (data-overview doc の数字の正本)。

前提: data/processed/label_keys.parquet (make_label_keys.py)、data/processed/splits/split_v1/groups.parquet
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
TEST_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]


def _stereo_probe(smi: str):
    """stereo を付けた表記で公式 key が変わるか (discussion 744556 の現象の頻度)。"""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    from casmi.metric import metric_key, official_key
    mol = Chem.MolFromSmiles(smi)
    opts = StereoEnumerationOptions(onlyUnassigned=True, maxIsomers=2, unique=True, rand=7)
    for iso in EnumerateStereoisomers(mol, options=opts):
        s = Chem.MolToSmiles(iso)
        if any(c in s for c in "@/\\"):
            return official_key(s) != metric_key(smi)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    res: dict = {}
    df = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=[
        "ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode", "instrument_type", "adduct",
        "precursor_error_ppm", "num_peaks", "base_peak_intensity", "collision_energy_ev",
        "collision_energy_orig_units", "precursor_mz", "molecular_formula"]).with_columns(pl.col("adduct").is_in(TEST_ADDUCTS).alias("add10"))
    keys = pl.read_parquet(ROOT / "data/processed/label_keys.parquet")
    groups = pl.read_parquet(ROOT / "data/processed/splits/split_v1/groups.parquet").select("normalized_smiles", "group_id")
    df = df.join(keys.select("normalized_smiles", "metric_key", "mono_mass", "np_score"), on="normalized_smiles") \
        .join(groups, on="normalized_smiles")

    res["total"] = {"rows": df.height, "ik14": df["inchikey14"].n_unique(), "smiles": df["normalized_smiles"].n_unique(),
                    "metric_key": df["metric_key"].n_unique(), "group": df["group_id"].n_unique(),
                    "frac_add10": float(df["add10"].mean())}
    lib = df.group_by("ingest_lib").agg(
        pl.len().alias("spectra"), pl.col("inchikey14").n_unique().alias("ik14"),
        pl.col("add10").mean().alias("frac_add10"), (pl.col("ionization_mode") == "positive").mean().alias("frac_pos"),
        pl.col("instrument_type").n_unique().alias("n_instr_str"), pl.col("instrument_type").is_null().mean().alias("instr_null"),
        pl.col("precursor_error_ppm").abs().median().alias("ppm_abs_med"),
        pl.col("precursor_error_ppm").abs().quantile(0.99).alias("ppm_abs_p99"),
        (pl.col("precursor_error_ppm").abs() <= 5).mean().alias("frac_le5ppm"),
        pl.col("num_peaks").median().alias("peaks_med"),
        pl.col("collision_energy_ev").is_null().mean().alias("ce_ev_null"),
        pl.col("collision_energy_ev").list.first().median().alias("ce_ev_med"),
        (pl.col("collision_energy_ev").list.len() > 1).mean().alias("ce_multi"),
        pl.col("base_peak_intensity").is_null().mean().alias("bpi_null"),
        pl.col("mono_mass").median().alias("mass_med"), pl.col("np_score").median().alias("np_med"),
    ).sort("spectra", descending=True)
    res["lib"] = lib.to_dicts()
    res["adduct_top"] = df.group_by("adduct").agg(pl.len().alias("n"), pl.col("add10").first()).sort(
        "n", descending=True).head(16).to_dicts()
    res["adduct_test10_by_lib"] = df.filter(pl.col("add10")).group_by("ingest_lib", "adduct").len().sort(
        ["ingest_lib", "len"], descending=[False, True]).to_dicts()
    res["ce_units"] = df.group_by("ingest_lib", "collision_energy_orig_units").len().sort(
        ["ingest_lib", "len"], descending=[False, True]).to_dicts()

    # 分子あたり spectrum 数 (構造 × lib)
    per = df.group_by("ingest_lib", "inchikey14").agg(pl.len().alias("n"), pl.col("add10").sum().alias("n10"))
    res["spectra_per_structure"] = per.group_by("ingest_lib").agg(
        pl.col("n").median().alias("med"), pl.col("n").quantile(0.9).alias("p90"), pl.col("n").max().alias("max"),
        pl.col("n10").median().alias("med_add10"), (pl.col("n10") == 0).mean().alias("frac_no_add10")).sort("ingest_lib").to_dicts()
    allg = df.group_by("group_id").agg(pl.len().alias("n"), pl.col("ingest_lib").n_unique().alias("nlib"))
    res["spectra_per_group_all_libs"] = {"med": float(allg["n"].median()), "p90": float(allg["n"].quantile(0.9)),
                                         "max": int(allg["n"].max()), "nlib_med": float(allg["nlib"].median()),
                                         "frac_multi_lib": float((allg["nlib"] > 1).mean())}

    # np-examples の他 lib 重複 (group 単位 = IK14 ∪ metric key)
    npx_g = set(df.filter(pl.col("ingest_lib") == "enveda-np-examples")["group_id"].unique().to_list())
    ov = df.filter(pl.col("group_id").is_in(list(npx_g)) & (pl.col("ingest_lib") != "enveda-np-examples")) \
        .group_by("ingest_lib").agg(pl.col("group_id").n_unique().alias("n_struct"), pl.len().alias("n_spectra")) \
        .sort("n_struct", descending=True)
    in_any = df.filter(pl.col("group_id").is_in(list(npx_g)) & (pl.col("ingest_lib") != "enveda-np-examples"))["group_id"].n_unique()
    in_nontims = df.filter(pl.col("group_id").is_in(list(npx_g)) & ~pl.col("ingest_lib").is_in(
        ["enveda-np-examples", "enveda-180"]))["group_id"].n_unique()
    res["npx_overlap"] = {"n_npx_groups": len(npx_g), "in_any_other_lib": in_any, "in_non_timstof_lib": in_nontims,
                          "by_lib": ov.to_dicts()}
    npx = df.filter(pl.col("ingest_lib") == "enveda-np-examples")
    res["npx_spectra"] = {"rows": npx.height, "adducts": npx.group_by("adduct").len().sort("len", descending=True).to_dicts(),
                          "per_structure": npx.group_by("inchikey14").len()["len"].value_counts().sort("len").to_dicts()}

    # label 衝突
    h = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities"]).select(
        pl.col("ms2_mzs").hash().alias("hm"), pl.col("ms2_normalized_intensities").hash().alias("hi"))
    d2 = pl.concat([df.select("inchikey14", "precursor_mz", "adduct", "ingest_lib", "num_peaks"), h], how="horizontal")
    c_full = d2.group_by("hm", "hi", "precursor_mz", "adduct").agg(pl.col("inchikey14").n_unique().alias("nk"),
                                                                   pl.len().alias("n"), pl.col("ingest_lib").unique().sort(),
                                                                   pl.col("inchikey14").unique().sort().alias("iks")).filter(pl.col("nk") > 1)
    c_peak = d2.group_by("hm", "hi").agg(pl.col("inchikey14").n_unique().alias("nk"), pl.len().alias("n"),
                                         pl.col("num_peaks").first()).filter(pl.col("nk") > 1)
    res["label_conflict"] = {
        "full_match_sets": c_full.height, "full_match_rows": int(c_full["n"].sum()),
        "full_match_distinct_ik14_pairs": c_full["iks"].list.join("|").n_unique(),
        "full_match_libs": c_full["ingest_lib"].list.join("|").value_counts().to_dicts(),
        "peak_only_sets": c_peak.height, "peak_only_rows": int(c_peak["n"].sum()),
        "peak_only_frac_1peak": float((c_peak["num_peaks"] == 1).mean()),
    }

    # G2 label key
    j = df.select("normalized_smiles", "inchikey14").unique().join(keys, on="normalized_smiles")
    res["g2"] = {
        "n_smiles": keys.height, "parse_fail": int((~keys["parse_ok"]).sum()), "metric_key_null": keys["metric_key"].null_count(),
        "has_stereo": int(keys["has_stereo"].sum()), "has_isotope": int(keys["has_isotope"].sum()),
        "multi_fragment": int((keys["n_frag"] > 1).sum()), "has_charged_atom": int(keys["has_charge"].sum()),
        "net_charged": int((keys["net_charge"] != 0).sum()),
        "ik14col_ne_rdkit_inchikey": int((j["inchikey14"] != j["ik14_rdkit"]).sum()),
        "ik14col_ne_metric_key": int((j["inchikey14"] != j["metric_key"]).sum()),
        "official_ne_metric (stereo 依存)": int((keys["official_key"] != keys["metric_key"]).sum()),
        "noiso_ne_metric (stereo 除去法依存)": int((keys["key_noiso"] != keys["metric_key"]).sum()),
        "std_ne_metric (候補側標準化で変わる)": int((keys["key_std"] != keys["metric_key"]).sum()),
        "std_smiles_changed": int(keys["std_smiles_changed"].sum()),
        "metric_key_merging_multiple_ik14": j.group_by("metric_key").agg(pl.col("inchikey14").n_unique()).filter(
            pl.col("inchikey14") > 1).height,
        "ik14_split_into_multiple_metric_keys": j.group_by("inchikey14").agg(pl.col("metric_key").n_unique()).filter(
            pl.col("metric_key") > 1).height,
        "formula_col_ne_rdkit": int(df.select("normalized_smiles", "molecular_formula").unique().join(
            keys.select("normalized_smiles", "formula_rdkit"), on="normalized_smiles").filter(
            pl.col("molecular_formula") != pl.col("formula_rdkit")).height),
        "key_sec_total": float(keys["sec"].sum()), "key_sec_p99": float(keys["sec"].quantile(0.99)),
        "key_sec_max": float(keys["sec"].max()),
    }
    # stereo 付き表記で key が変わる頻度 (744556 現象): J-np + 層化標本
    sample = keys.filter(pl.col("np_score") >= 0).sample(n=3000, seed=0)["normalized_smiles"].to_list()
    with Pool(a.workers) as p:
        r = p.map(_stereo_probe, sample, chunksize=32)
    r = [x for x in r if x is not None]
    res["stereo_variant_key_change"] = {"n_with_stereo_variant": len(r), "n_key_changed": int(sum(r)),
                                        "frac": float(np.mean(r)) if r else None, "sample": "np_score>=0 の 3,000 構造"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overview.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k in ("total", "npx_overlap", "label_conflict", "g2",
                                                              "stereo_variant_key_change", "spectra_per_group_all_libs")},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
