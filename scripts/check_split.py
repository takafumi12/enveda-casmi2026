#!/usr/bin/env python3
"""G3: split の分割リーク検査 + 故障注入 + panel MDE 試算 (PROP-001 §3 G3、eval-protocol §2.3)。

G3 (すべて 0 件で通過):
  - inchikey14 列 / metric_key / official_key / key_std のそれぞれで、2 つ以上の fold (J を含む) にまたがる key 数
  - panel query spectrum の group ≠ 分子の group、query lib 違い、適格性違反、label 衝突行の混入、J/T の取り違え
  - J-c1 参照行に timsTOF (query 装置) の spectrum が混入 / J 以外の行が混入
  - T-iso decoy に J 構造が混入 (review IB1)、decoy key = 分子の正解 key
  - label 衝突行が excluded_rows に無い (v2〜、review IR6)
--inject: 検査そのものが発火することを故障注入で確かめる (review IB2/IR5)。注入ごとに「発火すべき項目」が > 0 かつ
  「発火してはいけない項目」が 0 であることを見る。注入の一覧は INJECTIONS。
MDE: panel の n_mol ごとに、分子単位 rr の典型分布を仮定した paired 試算 (設計用。判定閾値には使わない — eval §2.3)。

使い方: .venv/bin/python scripts/check_split.py --version split_v2 --inject --out experiments/evidence/<id>/
出力: g3_split_check.json / g3_fault_injection.json (--inject) / mde_table.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "8"

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
TIMS = ["enveda-180", "enveda-np-examples"]
SIZE_KEYS = ("fold_structures", "panels", "jc1_by_query_lib", "alt_query_lib")


def load(split_dir: Path) -> dict[str, pl.DataFrame]:
    t = {n: pl.read_parquet(split_dir / f"{n}.parquet") for n in
         ["groups", "rows", "panels", "panel_spectra", "jc1_reference", "tiso_decoys"]}
    ex = split_dir / "excluded_rows.parquet"
    t["excluded_rows"] = pl.read_parquet(ex) if ex.exists() else None
    t["train"] = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=[
        "normalized_smiles", "inchikey14", "adduct", "precursor_error_ppm", "base_peak_intensity"]).with_row_index("row")
    t["meta"] = json.loads((split_dir / "meta.json").read_text())
    return t


def g3(t: dict[str, pl.DataFrame]) -> dict:
    groups, rows, pan, ps, ref, dec = (t[k] for k in ["groups", "rows", "panels", "panel_spectra", "jc1_reference",
                                                      "tiso_decoys"])
    assert rows.height == t["train"].height and pan.height > 0 and dec.height > 0
    r = rows.join(t["train"], on="row").join(
        groups.select("normalized_smiles", "metric_key", "official_key", "key_std"), on="normalized_smiles")
    out = {}
    for key in ["inchikey14", "metric_key", "official_key", "key_std"]:
        out[f"cross_fold_{key}"] = r.group_by(key).agg(pl.col("fold").n_unique().alias("nf")).filter(
            pl.col("nf") > 1).height
    out["groups_with_multiple_folds"] = rows.group_by("group_id").agg(pl.col("fold").n_unique()).filter(
        pl.col("fold") > 1).height
    q = ps.join(pan.unique("molecule_id").select("molecule_id", "group_id", "query_lib"), on="molecule_id") \
        .join(rows.select("row", pl.col("group_id").alias("row_group"), "fold", "ingest_lib", "label_conflict"), on="row") \
        .join(t["train"].select("row", "adduct", "precursor_error_ppm", "base_peak_intensity"), on="row")
    # 適格性は保存済みの flag に頼らず raw 列と meta の規則から再計算する (timsTOF は base peak 条件つき)
    qr = t["meta"]["query_rule"]
    ok = (pl.col("adduct").is_in(qr["adducts"]) & (pl.col("precursor_error_ppm").abs() <= qr["ppm_max"])
          & (~pl.col("ingest_lib").is_in(TIMS) | (pl.col("base_peak_intensity").fill_null(0) >= qr["bpi_min"])))
    out["query_group_mismatch"] = q.filter(pl.col("group_id") != pl.col("row_group")).height
    out["query_lib_mismatch"] = q.filter(pl.col("ingest_lib") != pl.col("query_lib")).height
    out["query_not_eligible"] = q.filter(~ok).height
    out["query_label_conflict"] = q.filter(pl.col("label_conflict")).height
    out["j_query_outside_J"] = q.filter(pl.col("molecule_id").str.starts_with("J_") & (pl.col("fold") != "J")).height
    out["t_query_in_J"] = q.filter(pl.col("molecule_id").str.starts_with("T_") & (pl.col("fold") == "J")).height
    rr = ref.join(rows.select("row", "ingest_lib", "fold"), on="row")
    out["jc1_ref_timstof_rows"] = rr.filter(pl.col("ingest_lib").is_in(TIMS)).height
    out["jc1_ref_outside_J"] = rr.filter(pl.col("fold") != "J").height
    j_keys = groups.filter(pl.col("fold") == "J")["metric_key"].unique()
    out["tiso_decoy_in_J"] = dec.filter(pl.col("decoy_key").is_in(j_keys.implode())).height
    tk = pan.filter(pl.col("panel") == "T-iso").select("molecule_id", "group_id").join(
        groups.select("group_id", "metric_key").unique(), on="group_id")
    out["tiso_decoy_is_truth"] = dec.join(tk, left_on=["molecule_id", "decoy_key"],
                                          right_on=["molecule_id", "metric_key"]).height
    if t["excluded_rows"] is not None:
        conf = set(rows.filter(pl.col("label_conflict"))["row"].to_list())
        out["label_conflict_not_excluded"] = len(conf - set(t["excluded_rows"]["row"].to_list()))
    out["pass"] = all(v == 0 for v in out.values())
    # 規模の記録 (gate ではない)
    out["fold_structures"] = r.group_by("fold").agg(
        pl.col("normalized_smiles").n_unique().alias("n_smiles"), pl.col("inchikey14").n_unique().alias("n_ik14"),
        pl.col("group_id").n_unique().alias("n_group"), pl.len().alias("n_rows")).sort("fold").to_dicts()
    out["panels"] = pan.group_by("panel").agg(pl.len().alias("n_mol"), pl.col("n_spectra").sum().alias("n_spectra"),
                                              pl.col("n_spectra").median().alias("spec_med"),
                                              (pl.col("n_spectra") == 1).mean().alias("frac_1spec")).sort("panel").to_dicts()
    out["jc1_by_query_lib"] = pan.filter(pl.col("panel") == "J-c1").group_by("query_lib").len().sort("query_lib").to_dicts()
    out["alt_query_lib"] = pan.filter(pl.col("panel") == "J-alt").group_by("query_lib").len().sort(
        "len", descending=True).to_dicts()
    return out


def _ik14_only_folds(t):
    """B6 型の故障: group を inchikey14 だけで作った場合の fold (J は IK14 単位で保持)。"""
    r = t["rows"].join(t["train"].select("row", "inchikey14"), on="row")
    jik = set(r.filter(pl.col("fold") == "J")["inchikey14"].to_list())
    ik = r.select("inchikey14").unique().sort("inchikey14").with_row_index("i").with_columns(
        pl.when(pl.col("inchikey14").is_in(list(jik))).then(pl.lit("J"))
        .otherwise((pl.col("i") % 5).cast(pl.Utf8)).alias("fold2"))
    rows = r.join(ik.select("inchikey14", "fold2"), on="inchikey14").sort("row").with_columns(
        pl.col("fold2").alias("fold")).drop("fold2", "inchikey14")
    return {**t, "rows": rows}


def _move_j_row(t):
    rows = t["rows"]
    jrow = rows.filter(pl.col("fold") == "J")["row"][0]
    return {**t, "rows": rows.with_columns(pl.when(pl.col("row") == jrow).then(pl.lit("0")).otherwise(pl.col("fold"))
                                           .alias("fold"))}


def _ref_add_timstof(t):
    e = t["rows"].filter((pl.col("ingest_lib") == "enveda-180") & (pl.col("fold") == "J")).select("row", "group_id").head(1)
    ref = t["jc1_reference"]
    e = e.with_columns(*[pl.lit(False).alias(c) for c in ref.columns if c not in e.columns])
    return {**t, "jc1_reference": pl.concat([ref, e.select(ref.columns)])}


def _decoy_add_j(t):
    jg = t["groups"].filter(pl.col("fold") == "J").head(1)
    d = t["tiso_decoys"]
    add = pl.DataFrame({"molecule_id": [d["molecule_id"][0]], "decoy_smiles": [jg["normalized_smiles"][0]],
                        "decoy_key": [jg["metric_key"][0]]})
    return {**t, "tiso_decoys": pl.concat([d, add])}


def _query_add_conflict(t):
    c = t["rows"].filter(pl.col("label_conflict")).head(1)
    ps = t["panel_spectra"]
    add = pl.DataFrame({"molecule_id": [ps["molecule_id"][0]], "row": [c["row"][0]]}, schema=ps.schema)
    return {**t, "panel_spectra": pl.concat([ps, add])}


def _drop_excluded(t):
    ex = t["excluded_rows"]
    return {**t, "excluded_rows": ex.tail(ex.height - 1)} if ex is not None else t


# 名前: (注入関数, 発火すべき項目, 発火してはいけない項目)
INJECTIONS = {
    "move_one_J_row_to_fold0": (_move_j_row, ["groups_with_multiple_folds", "cross_fold_metric_key"], []),
    "group_by_ik14_only (B6)": (_ik14_only_folds, ["cross_fold_metric_key"], ["cross_fold_inchikey14"]),
    "jc1_ref_add_timstof_row": (_ref_add_timstof, ["jc1_ref_timstof_rows"], ["cross_fold_metric_key"]),
    "tiso_decoy_add_J_structure": (_decoy_add_j, ["tiso_decoy_in_J"], ["cross_fold_metric_key"]),
    "query_add_label_conflict_row": (_query_add_conflict, ["query_label_conflict"], ["cross_fold_metric_key"]),
    "excluded_rows_drop_one": (_drop_excluded, ["label_conflict_not_excluded"], []),
}


def run_injections(t) -> dict:
    res = {}
    for name, (fn, must, must_not) in INJECTIONS.items():
        if name.startswith("excluded") and t["excluded_rows"] is None:
            continue
        o = g3(fn(t))
        fired = {k: o.get(k) for k in must}
        quiet = {k: o.get(k) for k in must_not}
        ok = all((v or 0) > 0 for v in fired.values()) and all(v == 0 for v in quiet.values()) and not o["pass"]
        res[name] = {"must_fire": fired, "must_stay_zero": quiet, "detected_as_expected": ok}
        print(name, res[name], flush=True)
    res["all_detected"] = all(v["detected_as_expected"] for v in res.values() if isinstance(v, dict))
    return res


def mde(n_list: dict[str, int]) -> dict:
    """paired 差の MDE 試算 (設計用)。rr の典型分布 (平均 ~0.29, sd ~0.42) を仮定し、arm B は分子の churn 割合 c で
    rank が入れ替わる。sd_d をシミュレーションで出し MDE = (1.96 + 0.84) sd_d / √n。検出力の確認を 1 点行う。"""
    rng = np.random.default_rng(0)
    ranks = np.arange(2, 26)
    w = 1.0 / ranks
    w = w / w.sum()

    def draw(n):
        u = rng.random(n)
        rr = np.zeros(n)
        rr[u < 0.25] = 1.0
        mid = (u >= 0.25) & (u < 0.45)
        rr[mid] = 1.0 / rng.choice(ranks, size=mid.sum(), p=w)
        return rr

    base = draw(200_000)
    out = {"assumed_rr_mean": float(base.mean()), "assumed_rr_sd": float(base.std()),
           "note": "設計 (n の見積) 用。判定閾値には使わない (eval-protocol §2.3 / review DB2)", "rows": []}
    for churn in (0.05, 0.10, 0.20, 0.40):
        a = draw(200_000)
        b = a.copy()
        m = rng.random(len(a)) < churn
        b[m] = draw(m.sum())
        sd_d = float((b - a).std())
        row = {"churn": churn, "sd_paired_diff": sd_d}
        for name, n in n_list.items():
            row[f"mde_{name}"] = 2.80 * sd_d / np.sqrt(n)
            row[f"mde_unpaired_{name}"] = 2.80 * float(base.std()) * np.sqrt(2) / np.sqrt(n)
        out["rows"].append(row)
    n = n_list.get("J-np", 250)
    target = [r for r in out["rows"] if r["churn"] == 0.2][0]["mde_J-np"]
    hits = 0
    for _ in range(300):
        a = draw(n)
        b = a.copy()
        m = rng.random(n) < 0.2
        b[m] = draw(m.sum())
        d = b - a + target  # null の差 (期待値 0、標本平均は揺れる) に真の効果を足す
        idx = rng.integers(0, n, size=(1000, n))
        hits += np.quantile(d[idx].mean(1), 0.025) > 0
    out["check_power_Jnp_churn0.2_at_mde"] = hits / 300
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inject", action="store_true", help="故障注入を回して検査の発火を確かめる")
    a = ap.parse_args()
    split_dir = ROOT / "data/processed/splits" / a.version
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = load(split_dir)
    res = g3(t)
    res["version"] = a.version
    res["split_sha"] = json.loads((split_dir / "meta.json").read_text()).get("split_sha")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (out / "g3_split_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if a.inject:
        inj = run_injections(t)
        (out / "g3_fault_injection.json").write_text(json.dumps(inj, ensure_ascii=False, indent=1))
        print("故障注入:", "全て期待どおり発火" if inj["all_detected"] else "未検出あり")
    m = mde({p["panel"]: p["n_mol"] for p in res["panels"]})
    (out / "mde_table.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
    print(json.dumps({k: m[k] for k in m if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
