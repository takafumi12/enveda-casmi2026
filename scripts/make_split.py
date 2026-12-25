#!/usr/bin/env python3
"""固定分割 split_vN の生成 (PROP-001 §2 #5、eval-protocol §2.1-2.3)。`--version` で版を選ぶ (CONFIG)。

入力: data/raw/train.parquet (メタ列のみ) + data/processed/label_keys.parquet (make_label_keys.py)
出力: data/processed/splits/<version>/
  groups.parquet         normalized_smiles → group_id, fold ("J" / "0".."4"), np_score, ...
  rows.parquet           train 行番号 (0-based) → group_id, fold, label_conflict
  panels.parquet         panel 分子表 (molecule_id, panel, group_id, query_lib, truth_smiles, n_spectra)
  panel_spectra.parquet  molecule_id → train 行番号 (query spectrum)
  jc1_reference.parquet  J-c1 の参照に残してよい train 行 (他装置の同構造 spectrum)
  tiso_decoys.parquet    T-iso の同式誤答候補 (参照 model 未確定のため乱択 — R4 は PROP-002 で)
  excluded_rows.parquet  学習・参照 index から必ず除く行と理由 (v2〜。label 衝突 — review IR6)
  meta.json              規則・閾値・seed・件数・全ファイルの sha256 (版の正本)

版:
  split_v1 (2026-10-02 凍結): J = np + e180np。panel J-c2/J-np/J-c1/T-iso。T-iso decoy は J を含み非決定的
           (review IB1/IB3)。現行コードで --version split_v1 を回しても decoy は v1 のファイルと一致しない
  split_v2: J に alt 層 (非 timsTOF の NP 構造、test 質量分布) を追加 (review DB1)。panel J-np/J-e180/J-alt/J-c1/T-iso。
           decoy 母集団から J を除外 (IB1)、並びを固定して決定的に (IB3)、excluded_rows 同梱 (IR6)、J-c1 参照の上限版列 (DR3)

規則 (eval-protocol §2):
  group  = inchikey14 列 ∪ metric_key の union-find 連結成分
  J      = np 層: enveda-np-examples を含む group 全部
           e180np 層: enveda-180 の NP らしい group の層化サンプル (1,500)。NP らしさ = RDKit Contrib NP_Score (Ertl 2008)
                ≥ 0 (COCONUT 未取得のため代替)。mono mass 帯は np-examples の十分位で等数層化 (空 bin の分は他 bin に再配分)
           alt 層 (v2): timsTOF spectrum を持たない group のうち NP_Score ≥ 0.48 (np-examples の第 25 百分位) で、
                非 timsTOF lib に適格 query があるもの。質量 157-1,159 Da を np-examples の十分位 (中央 354、test 348) で等数層化 (1,500)
  fold   = J 以外の group を (主 lib × mass 五分位 × NP 層) で層化し、層内で乱順 round-robin で 0-4
  query  = timsTOF (enveda-180 / enveda-np-examples) かつ test の 10 adduct、base peak ≥ 1000 counts、
           |precursor_error_ppm| ≤ 10、label 衝突行を除く。1 分子 = (group, query lib)。
           P-np 構造は np-examples を query に、e180np は enveda-180 を query にする (1 group 1 分子)
  alt query = 非 timsTOF lib の 10 adduct・|ppm| ≤ 10・label 衝突除外 (base peak は null の lib が多いので条件にしない)。
           適格 spectrum が最多の 1 lib (同数は lib 名順) を query lib にする。class 2 モード (group は全 lib から除外)
  本数   = k ~ clip(round(LogNormal(ln 3, 0.668)), 1, 16) (test: 1-16、中央値 3、平均 ~3.75 に合わせた仮定)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import strip_stereo_smiles  # noqa: E402

CONFIG = {
    "split_v1": {"alt_n": 0, "decoy_exclude_j": False, "legacy_panels": True},
    "split_v2": {"alt_n": 1500, "decoy_exclude_j": True, "legacy_panels": False},
}
SEED = 20261002
TEST_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
NPX, E180 = "enveda-np-examples", "enveda-180"
TIMS_LIBS = [E180, NPX]
N_FOLD = 5
N_J_NPLIKE = 1500
NP_THR = 0.0         # NP 層の閾値。Ertl NP-likeness の NP/合成の境界 (0)。np-examples の第 25 百分位 (0.48) では
                     # timsTOF query を持つ enveda-180 構造が 256 しかなく J ~1,500 を満たせない (data-overview)
NP_ALT_THR = 0.48     # alt 層の NP 閾値 = np-examples 構造の np_score 第 25 百分位 (0.475) を丸めた値
ALT_MASS = (157.0, 1159.0)   # test の単同位体質量の範囲 (data page)
REF_CAP = 10          # J-c1 参照の上限版: 1 group あたり参照 spectrum を最大 REF_CAP 本 (review DR3)
PPM_MAX = 10.0
BPI_MIN = 1000.0
K_MED, K_SIGMA, K_MAX = 3.0, 0.668, 16
TISO_PER_FOLD = 1000
TISO_DECOYS = 50


class UF:
    def __init__(self):
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        p = self.p
        p.setdefault(x, x)
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def build_groups(rows: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """unique normalized_smiles ごとに group_id を振る (IK14 列 ∪ metric_key)。"""
    pairs = rows.select("normalized_smiles", "inchikey14").unique().join(
        keys.select("normalized_smiles", "metric_key"), on="normalized_smiles", how="left")
    assert pairs["metric_key"].null_count() == 0, "metric_key 欠損 (label_keys が不完全)"
    uf = UF()
    for s, ik, mk in pairs.iter_rows():
        uf.union("S:" + s, "I:" + ik)
        uf.union("S:" + s, "K:" + mk)
    smis = keys["normalized_smiles"].to_list()
    roots = [uf.find("S:" + s) for s in smis]
    # group_id は root 文字列の辞書順で決定的に振る
    order = {r: i for i, r in enumerate(sorted(set(roots)))}
    return keys.with_columns(pl.Series("group_id", [order[r] for r in roots], dtype=pl.Int32))


def stratified_quota(bin_sizes: list[int], total: int) -> list[int]:
    """各 bin 等数を目標にし、候補が足りない bin の不足分を残りの bin に均等に再配分する。"""
    quota = [0] * len(bin_sizes)
    left = total
    while left > 0:
        open_bins = [b for b in range(len(bin_sizes)) if quota[b] < bin_sizes[b]]
        assert open_bins, f"層化抽出の候補が {total} に足りない (計 {sum(bin_sizes)})"
        share = max(left // len(open_bins), 1)
        for b in open_bins:
            add = min(share, bin_sizes[b] - quota[b], left)
            quota[b] += add
            left -= add
            if left == 0:
                break
    return quota


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_k(rng: np.random.Generator, n: int) -> np.ndarray:
    k = np.rint(rng.lognormal(np.log(K_MED), K_SIGMA, size=n)).astype(int)
    return np.clip(k, 1, K_MAX)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=sorted(CONFIG))
    ap.add_argument("--out", default=None, help="既定 data/processed/splits/<version>")
    a = ap.parse_args()
    VERSION, cfg = a.version, CONFIG[a.version]
    out = Path(a.out or ROOT / "data/processed/splits" / VERSION)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} は既に存在する (版は凍結。作り直すなら版を上げるか手で消す)")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    rows = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=[
        "ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "instrument_type",
        "adduct", "precursor_mz", "precursor_error_ppm", "base_peak_intensity", "ms2_mzs", "ms2_normalized_intensities",
    ]).with_row_index("row")
    # label 衝突: peak 配列・precursor_mz・adduct が完全一致で別 IK14 (discussion 744446 の 22 組)。
    # peak 配列だけの一致は 1 peak spectrum 等で別分子どうしにも多数ある (data-overview) ので条件に含めない
    h = rows.select("row", "inchikey14",
                    pl.concat_str([pl.col("ms2_mzs").hash(), pl.col("ms2_normalized_intensities").hash(),
                                   pl.col("precursor_mz").hash(), pl.col("adduct").hash()],
                                  separator="_").alias("spec_hash"))
    conflict_hash = h.group_by("spec_hash").agg(pl.col("inchikey14").n_unique().alias("n")).filter(pl.col("n") > 1)
    conflict_df = h.join(conflict_hash, on="spec_hash").select("row", "spec_hash").sort("row")
    conflict_rows = set(conflict_df["row"].to_list())
    rows = rows.drop("ms2_mzs", "ms2_normalized_intensities").with_columns(
        pl.col("row").is_in(list(conflict_rows)).alias("label_conflict"))
    print(f"train {rows.height:,} 行 / label 衝突行 {len(conflict_rows)}")

    keys = pl.read_parquet(ROOT / "data/processed/label_keys.parquet")
    assert keys.height == rows["normalized_smiles"].n_unique(), "label_keys と train の unique SMILES 数が違う"
    g = build_groups(rows, keys)
    rows = rows.join(g.select("normalized_smiles", "group_id"), on="normalized_smiles", how="left").sort("row")
    assert rows["group_id"].null_count() == 0

    # ---- group 属性
    eligible = (pl.col("ingest_lib").is_in(TIMS_LIBS) & pl.col("adduct").is_in(TEST_ADDUCTS)
                & (pl.col("base_peak_intensity").fill_null(0) >= BPI_MIN)
                & (pl.col("precursor_error_ppm").abs() <= PPM_MAX) & ~pl.col("label_conflict"))
    eligible_alt = (~pl.col("ingest_lib").is_in(TIMS_LIBS) & pl.col("adduct").is_in(TEST_ADDUCTS)
                    & (pl.col("precursor_error_ppm").abs() <= PPM_MAX) & ~pl.col("label_conflict"))
    rows = rows.with_columns(eligible.alias("q_ok"), eligible_alt.alias("q_alt_ok"))
    lib_counts = rows.group_by("group_id", "ingest_lib").agg(pl.len().alias("n"))
    main_lib = lib_counts.sort(["group_id", "n", "ingest_lib"], descending=[False, True, False]) \
        .group_by("group_id", maintain_order=True).first().select("group_id", pl.col("ingest_lib").alias("main_lib"))
    ga = rows.group_by("group_id").agg(
        pl.col("ingest_lib").unique().sort().alias("libs"),
        (pl.col("q_ok") & (pl.col("ingest_lib") == NPX)).sum().alias("q_npx"),
        (pl.col("q_ok") & (pl.col("ingest_lib") == E180)).sum().alias("q_e180"),
        (~pl.col("ingest_lib").is_in(TIMS_LIBS)).sum().alias("n_other_instr"),
        pl.col("ingest_lib").is_in(TIMS_LIBS).sum().alias("n_tims"),
        pl.col("q_alt_ok").sum().alias("q_alt"),
    ).join(main_lib, on="group_id").join(
        g.group_by("group_id").agg(pl.col("np_score").max(), pl.col("mono_mass").mean(),
                                   pl.col("formula_rdkit").first()), on="group_id")
    ga = ga.with_columns(pl.col("libs").list.contains(NPX).alias("is_pnp")).sort("group_id")

    thr = NP_THR
    pnp_np_pct = float((ga.filter(pl.col("is_pnp"))["np_score"] >= thr).mean())
    ga = ga.with_columns((pl.col("np_score").fill_null(-99) >= thr).alias("np_layer"))

    # ---- J: P-np 全部 + NP 層の層化サンプル
    pnp_mass = ga.filter(pl.col("is_pnp"))["mono_mass"].to_numpy()
    edges = np.quantile(pnp_mass, np.linspace(0, 1, 11))
    edges[0], edges[-1] = 150.0, 1200.0
    pool = ga.filter(~pl.col("is_pnp") & pl.col("np_layer") & (pl.col("q_e180") > 0)
                     & pl.col("mono_mass").is_between(edges[0], edges[-1]))
    pool = pool.with_columns(pl.Series("mbin", np.digitize(pool["mono_mass"].to_numpy(), edges[1:-1])))
    # np-examples の質量十分位ごとに等数 (enveda-180 は高質量が少ないので空 bin の分は再配分。達成分布は meta.json)
    bin_ids = {b: pool.filter(pl.col("mbin") == b)["group_id"].to_numpy() for b in range(10)}
    quota = stratified_quota([len(bin_ids[b]) for b in range(10)], N_J_NPLIKE)
    j_nplike = []
    for b in range(10):
        j_nplike.extend(rng.choice(bin_ids[b], size=quota[b], replace=False).tolist())
    layer_of: dict[int, str] = {int(x): "np" for x in ga.filter(pl.col("is_pnp"))["group_id"].to_list()}
    layer_of.update({int(x): "e180np" for x in j_nplike})
    print(f"e180np: np_score ≥ {thr:.3f} の候補 {pool.height:,} group から {len(j_nplike):,}")

    # alt 層 (v2): timsTOF を持たない NP 構造、非 timsTOF query、test 質量分布
    alt_meta = None
    if cfg["alt_n"]:
        aedges = edges.copy()
        aedges[0], aedges[-1] = ALT_MASS
        apool = ga.filter(~pl.col("group_id").is_in(list(layer_of)) & (pl.col("n_tims") == 0)
                          & (pl.col("np_score") >= NP_ALT_THR) & (pl.col("q_alt") > 0)
                          & pl.col("mono_mass").is_between(*ALT_MASS))
        apool = apool.with_columns(pl.Series("mbin", np.digitize(apool["mono_mass"].to_numpy(), aedges[1:-1])))
        abin = {b: apool.filter(pl.col("mbin") == b)["group_id"].to_numpy() for b in range(10)}
        aquota = stratified_quota([len(abin[b]) for b in range(10)], cfg["alt_n"])
        alt_ids = []
        for b in range(10):
            alt_ids.extend(rng.choice(abin[b], size=aquota[b], replace=False).tolist())
        layer_of.update({int(x): "alt" for x in alt_ids})
        alt_meta = {"np_threshold": NP_ALT_THR, "mass_range": list(ALT_MASS), "mass_edges": aedges.tolist(),
                    "pool": apool.height, "bin_pool": [len(abin[b]) for b in range(10)], "bin_quota": aquota}
        print(f"alt: 候補 {apool.height:,} group から {len(alt_ids):,}")
    j_ids = set(layer_of)
    print(f"J = {len(j_ids):,} group")

    # ---- fold: J 以外を層化 round-robin
    rest = ga.filter(~pl.col("group_id").is_in(list(j_ids)))
    mq = np.quantile(rest["mono_mass"].to_numpy(), [0.2, 0.4, 0.6, 0.8])
    rest = rest.with_columns(pl.Series("mq", np.digitize(rest["mono_mass"].to_numpy(), mq)))
    fold_of: dict[int, str] = {gid: "J" for gid in j_ids}
    offset = 0
    for _, sub in rest.group_by(["main_lib", "mq", "np_layer"], maintain_order=True):
        ids = sub["group_id"].to_numpy().copy()
        rng.shuffle(ids)
        for i, gid in enumerate(ids):
            fold_of[int(gid)] = str((i + offset) % N_FOLD)
        offset += len(ids)  # 層ごとに開始 fold をずらし、小さい層が fold 0 に偏らないようにする
    ga = ga.with_columns(pl.col("group_id").replace_strict(fold_of, return_dtype=pl.Utf8).alias("fold"),
                         pl.col("group_id").replace_strict(layer_of, default=None, return_dtype=pl.Utf8).alias("j_layer"))
    rows = rows.join(ga.select("group_id", "fold"), on="group_id").sort("row")
    g = g.join(ga.select("group_id", "fold", "j_layer", "is_pnp", "np_layer", "main_lib"), on="group_id") \
        .sort("normalized_smiles")

    # ---- panel 分子
    def make_molecules(gids: list[int], prefix: str, panel_lib: dict[int, str]) -> tuple[list, list]:
        mols, spec = [], []
        q = rows.filter((pl.col("q_ok") | pl.col("q_alt_ok")) & pl.col("group_id").is_in(gids)).select(
            "row", "group_id", "ingest_lib", "normalized_smiles")
        by = {k[0]: v for k, v in q.group_by("group_id")}
        ks = sample_k(rng, len(gids))
        for gid, k in zip(gids, ks):
            lib = panel_lib[gid]
            cand = by[gid].filter(pl.col("ingest_lib") == lib).sort("row")
            assert cand.height > 0, f"group {gid} に {lib} の query 無し"
            take = cand[np.sort(rng.choice(cand.height, size=min(int(k), cand.height), replace=False)).tolist()]
            mid = f"{prefix}{gid:06d}"
            truth = sorted({strip_stereo_smiles(s) for s in take["normalized_smiles"].to_list()})
            assert all(truth), f"{mid} の正解 stereo 除去に失敗"
            mols.append({"molecule_id": mid, "group_id": gid, "query_lib": lib,
                         "truth_smiles": ",".join(truth), "n_spectra": take.height, "k_target": int(k)})
            spec.extend({"molecule_id": mid, "row": r} for r in take["row"].to_list())
        return mols, spec

    jg = ga.filter(pl.col("group_id").is_in(list(j_ids)))
    jg = jg.filter(((pl.col("j_layer") == "np") & (pl.col("q_npx") > 0))
                   | ((pl.col("j_layer") == "e180np") & (pl.col("q_e180") > 0)) | (pl.col("j_layer") == "alt"))
    j_lib = {gid: (NPX if lay == "np" else E180) for gid, lay in jg.select("group_id", "j_layer").iter_rows()
             if lay != "alt"}
    if cfg["alt_n"]:  # alt の query lib = 適格 spectrum 最多の非 timsTOF lib (同数は lib 名順)
        alt_lib = rows.filter(pl.col("q_alt_ok") & pl.col("group_id").is_in(jg.filter(pl.col("j_layer") == "alt")[
            "group_id"].to_list())).group_by("group_id", "ingest_lib").len().sort(
            ["group_id", "len", "ingest_lib"], descending=[False, True, False]).group_by(
            "group_id", maintain_order=True).first()
        j_lib.update({int(gid): lib for gid, lib in alt_lib.select("group_id", "ingest_lib").iter_rows()})
    j_mols, j_spec = make_molecules(sorted(j_lib), "J_", j_lib)
    jm = pl.DataFrame(j_mols).join(ga.select("group_id", "j_layer", "is_pnp", "n_other_instr", "np_score", "mono_mass"),
                                   on="group_id").sort("molecule_id")
    jc1_layers = ["np", "e180np"]  # timsTOF query を持つ層だけ (alt の query は他装置そのもの)
    if cfg["legacy_panels"]:
        panels = [jm.with_columns(pl.lit("J-c2").alias("panel")),
                  jm.filter(pl.col("is_pnp")).with_columns(pl.lit("J-np").alias("panel"))]
    else:
        panels = [jm.filter(pl.col("j_layer") == lay).with_columns(pl.lit(name).alias("panel"))
                  for lay, name in [("np", "J-np"), ("e180np", "J-e180"), ("alt", "J-alt")]]
    panels.append(jm.filter(pl.col("j_layer").is_in(jc1_layers) & (pl.col("n_other_instr") > 0))
                  .with_columns(pl.lit("J-c1").alias("panel")))

    # T-iso: fold ごとに timsTOF query を持ち、同式の別 key 構造が train にある group (NP 層を半数まで優先)
    formula_keys = g.group_by("formula_rdkit").agg(pl.col("metric_key").n_unique().alias("nk"))
    tcand = ga.filter((pl.col("fold") != "J") & (pl.col("q_e180") > 0)).join(
        formula_keys, on="formula_rdkit").filter(pl.col("nk") > 1).sort("group_id")
    t_ids = []
    for f in map(str, range(N_FOLD)):
        tf = tcand.filter(pl.col("fold") == f)
        npl = tf.filter(pl.col("np_layer"))["group_id"].to_numpy()
        oth = tf.filter(~pl.col("np_layer"))["group_id"].to_numpy()
        n_np = min(len(npl), TISO_PER_FOLD // 2)
        t_ids += rng.choice(npl, n_np, replace=False).tolist()
        t_ids += rng.choice(oth, TISO_PER_FOLD - n_np, replace=False).tolist()
    t_ids = sorted(int(x) for x in t_ids)
    t_mols, t_spec = make_molecules(t_ids, "T_", {gid: E180 for gid in t_ids})
    tm = pl.DataFrame(t_mols).join(ga.select("group_id", "fold", "np_score", "mono_mass", "formula_rdkit"),
                                   on="group_id").sort("molecule_id")
    panels.append(tm.with_columns(pl.lit("T-iso").alias("panel")))

    # T-iso 同式誤答: 同じ式・別 metric key の train 構造を乱択 (truth の tautomer copy は key で除外済み)。
    # v2: 母集団から J を除く (IB1)。並びは (metric_key, normalized_smiles) で固定し keep=first (IB3)
    gpool = g.filter(pl.col("fold") != "J") if cfg["decoy_exclude_j"] else g
    gk = gpool.select("formula_rdkit", "metric_key", "normalized_smiles", "group_id") \
        .sort(["metric_key", "normalized_smiles"]).unique("metric_key", keep="first", maintain_order=True)
    dec = []
    by_f = {k[0]: v.sort(["metric_key", "normalized_smiles"]) for k, v in
            gk.filter(pl.col("formula_rdkit").is_in(tm["formula_rdkit"].unique().to_list())).group_by("formula_rdkit")}
    for mid, gid, f in tm.select("molecule_id", "group_id", "formula_rdkit").iter_rows():
        c = by_f[f].filter(pl.col("group_id") != gid)
        take = c[np.sort(rng.choice(c.height, size=min(TISO_DECOYS, c.height), replace=False)).tolist()]
        dec.extend({"molecule_id": mid, "decoy_smiles": strip_stereo_smiles(s), "decoy_key": k}
                   for s, k in take.select("normalized_smiles", "metric_key").iter_rows())

    # J-c1 参照: J group の他装置 (timsTOF 以外) spectrum。query lib の spectrum は含めない (自己照合しない — R1)
    jc1_gids = jm.filter(pl.col("j_layer").is_in(jc1_layers) & (pl.col("n_other_instr") > 0))["group_id"].to_list()
    jc1_ref = rows.filter(pl.col("group_id").is_in(jc1_gids) & ~pl.col("ingest_lib").is_in(TIMS_LIBS)
                          & ~pl.col("label_conflict")).select("row", "group_id").sort("row")
    # 上限版 (DR3): group ごとに REF_CAP 本を seed 固定で抽出した行に印を付ける (test の class 1 は参照が少ないはず)
    capped = []
    for gid in sorted(jc1_gids):
        rr = jc1_ref.filter(pl.col("group_id") == gid)["row"].to_numpy()
        capped.extend(np.sort(rng.choice(rr, size=min(REF_CAP, len(rr)), replace=False)).tolist() if len(rr) else [])
    jc1_ref = jc1_ref.with_columns(pl.col("row").is_in(capped).alias(f"in_cap{REF_CAP}"))

    cols = ["molecule_id", "panel", "group_id", "query_lib", "truth_smiles", "n_spectra", "k_target",
            "np_score", "mono_mass"]
    pan = pl.concat([p.select(cols).sort("molecule_id") for p in panels])
    pspec = pl.DataFrame(j_spec + t_spec).sort(["molecule_id", "row"])
    excl = conflict_df.join(rows.select("row", "group_id", "fold", "ingest_lib"), on="row").with_columns(
        pl.lit("label_conflict: peak 配列・precursor_mz・adduct が完全一致で別 IK14 (discussion 744446)").alias("reason")
    ).rename({"spec_hash": "pair_key"}).sort("row")

    g.write_parquet(out / "groups.parquet")
    rows.select("row", "group_id", "fold", "ingest_lib", "label_conflict", "q_ok").write_parquet(out / "rows.parquet")
    pan.write_parquet(out / "panels.parquet")
    pspec.write_parquet(out / "panel_spectra.parquet")
    jc1_ref.write_parquet(out / "jc1_reference.parquet")
    pl.DataFrame(dec).write_parquet(out / "tiso_decoys.parquet")
    if not cfg["legacy_panels"]:
        excl.write_parquet(out / "excluded_rows.parquet")
    shas = {f.name: file_sha256(f) for f in sorted(out.glob("*.parquet"))}
    split_sha = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in shas.items()).encode()).hexdigest()

    fold_stats = ga.group_by("fold").agg(pl.len().alias("n_group"), pl.col("np_layer").mean().alias("np_frac"),
                                         pl.col("mono_mass").median().alias("mass_med")).sort("fold")
    meta = {
        "version": VERSION, "seed": SEED, "group_rule": "inchikey14 ∪ metric_key union-find",
        "np_likeness": "RDKit Contrib NP_Score (Ertl 2008)", "np_threshold": thr, "pnp_frac_above_threshold": pnp_np_pct,
        "j_nplike_target": N_J_NPLIKE, "j_mass_edges": edges.tolist(),
        "j_bin_counts": {"quota": quota, "pool": [len(bin_ids[b]) for b in range(10)]},
        "alt_layer": alt_meta, "config": cfg,
        "j_layers": ga.filter(pl.col("fold") == "J").group_by("j_layer").agg(
            pl.len().alias("n_group"), pl.col("np_score").median().alias("np_med"),
            pl.col("mono_mass").median().alias("mass_med"), pl.col("mono_mass").quantile(0.05).alias("mass_p05"),
            pl.col("mono_mass").quantile(0.95).alias("mass_p95")).sort("j_layer").to_dicts(),
        "query_rule": {"libs": TIMS_LIBS, "adducts": TEST_ADDUCTS, "bpi_min": BPI_MIN, "ppm_max": PPM_MAX,
                       "exclude_label_conflict": True,
                       "peak_rule_at_load": "precursor_mz + 2 Da 超の peak を除去 (test と同じ。loader 側で適用)"},
        "k_dist": {"lognormal_median": K_MED, "sigma": K_SIGMA, "max": K_MAX},
        "n_label_conflict_rows": len(conflict_rows),
        "folds": fold_stats.to_dicts(),
        "panels": pan.group_by("panel").agg(pl.len().alias("n_mol"), pl.col("n_spectra").median().alias("spec_med"),
                                            pl.col("n_spectra").mean().alias("spec_mean"),
                                            (pl.col("n_spectra") == 1).mean().alias("frac_1spec"),
                                            pl.col("mono_mass").median().alias("mass_med"),
                                            pl.col("np_score").median().alias("np_med")).sort("panel").to_dicts(),
        "n_jc1_reference_rows": jc1_ref.height, f"n_jc1_reference_cap{REF_CAP}": int(jc1_ref[f"in_cap{REF_CAP}"].sum()),
        "n_tiso_decoys": len(dec), "n_excluded_rows": excl.height if not cfg["legacy_panels"] else None,
        "files_sha256": shas, "split_sha": split_sha,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
