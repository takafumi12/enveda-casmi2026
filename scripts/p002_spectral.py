#!/usr/bin/env python3
"""PROP-002 #2: library チャネルと analog 検索 (全 query spectrum × 全 train 参照)。

参照の許可規則 (§2.2):
  - 参照は fold 0-4 の行・excluded_rows を除く・**query 自身の group を除く** (mode c2: J-np/J-e180/J-alt/T-iso と学習分子の半分)
  - mode c1 の学習分子: 自分の group の **query と別 lib の** 行 (fold 0-4、excluded 除く) を library 参照に追加で許可
  - J-c1 (mode c1): jc1_reference (同 group の他装置 spectrum) を追加で許可
  - analog は mode によらず自 group を除く (自構造は library チャネルだけが見る — J-c1 と学習 c1 で同じ規則)
  - 同じ極性のみ
library: 参照の構造質量が query の中性質量 ±10 ppm に入るもの → key ごとの最大 cosine (全 adduct / 同 adduct)
analog: 参照の中性質量が ±200 Da 以内 → sim = max(cos, cos_NL) の上位 N_ANALOG

出力 (data/processed/p002/): lib.parquet (qid,row,key,lib_cos,lib_cos_same_adduct,n_ref) /
  analog.parquet (qid,row,ref_row,cos,cos_nl)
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

from casmi.channels.spectral import OFFSETS, build_matrix, cosine_2grid  # noqa: E402
from casmi.pool import SPLIT_DIR, WINDOW_PPM, neutral_equiv_mass, neutral_mass  # noqa: E402
from casmi.spectra import Store  # noqa: E402

N_ANALOG = int(os.environ.get("CASMI_N_ANALOG", 100))  # PROP-018: S_dedup は 500 行に広げて構造で重複除去
ANALOG_DA = 200.0
BATCH = 128
P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data" / "processed" / "p002"))  # 別版の再現用に差し替え可
G = {}


def setup(extra_lib_rows=None):
    st = Store()
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "precursor_mz", "ionization_mode", "normalized_smiles", "ingest_lib"])
    rows = pd.read_parquet(SPLIT_DIR / "rows.parquet")
    ex = pd.read_parquet(SPLIT_DIR / "excluded_rows.parquet")
    jc1 = pd.read_parquet(SPLIT_DIR / "jc1_reference.parquet")
    g = pd.read_parquet(SPLIT_DIR / "groups.parquet",
                        columns=["normalized_smiles", "metric_key", "mono_mass", "net_charge"])
    g["mono_mass"] = neutral_equiv_mass(g["mono_mass"], g["net_charge"])  # 電荷の残る label は中性換算
    assert (meta["row"].to_numpy() == np.arange(len(meta))).all()
    gi = g.set_index("normalized_smiles")
    G["key"] = gi["metric_key"].reindex(meta["normalized_smiles"]).to_numpy()
    G["smass"] = gi["mono_mass"].reindex(meta["normalized_smiles"]).to_numpy(float)
    assert np.isfinite(G["smass"]).all()
    G["group"] = rows["group_id"].to_numpy()
    G["pos"] = (meta["ionization_mode"] == "positive").to_numpy()
    G["adduct"] = meta["adduct"].to_numpy()
    G["lib"] = meta["ingest_lib"].to_numpy()
    G["nmass"] = neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"])
    base = rows["fold"].isin(list("01234")).to_numpy() & ~rows["row"].isin(ex["row"]).to_numpy()
    G["base"] = base
    # PROP-014: --lib-ref-all-folds = library の参照に J fold の行も許可 (提出 NB の参照 = 全 train と同じ条件。自 group は除く規則のまま)
    G["base_lib"] = (base | (rows["fold"].to_numpy() == "J") & ~rows["row"].isin(ex["row"]).to_numpy()) \
        if os.environ.get("CASMI_LIB_REF_ALL_FOLDS") == "1" else base
    G["jc1"] = np.zeros(len(rows), bool)
    G["jc1"][jc1["row"].to_numpy()] = True
    G["jc1"] &= ~rows["row"].isin(ex["row"]).to_numpy()
    # library 用: 参照行を構造質量で並べた索引 (許可は query ごとに後で掛ける)
    lib_ok = G["base_lib"] | G["jc1"]
    if extra_lib_rows is not None:  # identity control: query 行も索引に載せる (許可は work で行ごとに)
        lib_ok = lib_ok.copy()
        lib_ok[extra_lib_rows] = True
    lr = np.nonzero(lib_ok)[0]
    o = np.argsort(G["smass"][lr], kind="stable")
    G["lib_rows"], G["lib_mass"] = lr[o], G["smass"][lr][o]
    t = time.time()
    G["R"] = {o: build_matrix(st.mz, st.it, st.off, st.precursor_mz, nl=False, offset=o) for o in OFFSETS}
    G["RN"] = {o: build_matrix(st.mz, st.it, st.off, st.precursor_mz, nl=True, offset=o) for o in OFFSETS}
    G["store"] = st
    print(f"参照行列 {G['R'][0.0].shape} nnz={G['R'][0.0].nnz:,} / NL nnz={G['RN'][0.0].nnz:,} × 格子 {len(OFFSETS)}"
          f" ({time.time() - t:.0f}s)", flush=True)


def work(task):
    """task = (qids, rows, groups, is_jc1, is_c1_train)。query の spectrum も store から引く (全て train 行)。"""
    qids, qrows, qgroups, qjc1, qc1 = task
    st = G["store"]
    mzs, its = zip(*[st.get(r) for r in qrows])
    precs = st.precursor_mz[qrows]
    S = cosine_2grid(G["R"], mzs, its, precs, nl=False)
    SN = cosine_2grid(G["RN"], mzs, its, precs, nl=True)
    lib_out, ana_out = [], []
    for j, (qid, r, grp, isjc1, isc1) in enumerate(zip(qids, qrows, qgroups, qjc1, qc1)):
        pol = G["pos"][r]
        m = G["nmass"][r]
        # library
        lo = np.searchsorted(G["lib_mass"], m * (1 - WINDOW_PPM * 1e-6), "left")
        hi = np.searchsorted(G["lib_mass"], m * (1 + WINDOW_PPM * 1e-6), "right")
        lr = G["lib_rows"][lo:hi]
        ok = (G["pos"][lr] == pol) & (G["group"][lr] != grp) & G["base_lib"][lr]
        if isjc1:
            ok |= (G["pos"][lr] == pol) & G["jc1"][lr] & (G["group"][lr] == grp)
        if isc1:
            ok |= (G["pos"][lr] == pol) & G["base"][lr] & (G["group"][lr] == grp) & (G["lib"][lr] != G["lib"][r])
        if G.get("identity"):  # identity control (§2.1 #4): query spectrum 自身を参照に入れる
            ok |= lr == r
        lr = lr[ok]
        if len(lr):
            d = pd.DataFrame({"key": G["key"][lr], "c": S[lr, j], "same": G["adduct"][lr] == G["adduct"][r]})
            d["cs"] = np.where(d["same"], d["c"], 0.0)
            agg = d.groupby("key").agg(lib_cos=("c", "max"), lib_cos_same_adduct=("cs", "max"), n_ref=("c", "size"))
            agg = agg.reset_index()
            agg.insert(0, "row", r)
            agg.insert(0, "qid", qid)
            lib_out.append(agg)
        # analog (自 group は常に除く: class 2 モード。J-c1 でも analog には自構造を入れない)
        sim = np.maximum(S[:, j], SN[:, j])
        mask = G["base"] & (G["pos"] == pol) & (G["group"] != grp) & (np.abs(G["nmass"] - m) <= ANALOG_DA)
        sim = np.where(mask, sim, -1.0)
        top = np.argpartition(-sim, N_ANALOG)[:N_ANALOG]
        top = top[sim[top] > 0]
        ana_out.append(pd.DataFrame({"qid": qid, "row": r, "ref_row": top.astype(np.int64),
                                     "cos": S[top, j], "cos_nl": SN[top, j]}))
    return (pd.concat(lib_out, ignore_index=True) if lib_out else None,
            pd.concat(ana_out, ignore_index=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 24)))
    ap.add_argument("--limit", type=int, default=0, help="debug: 先頭 n spectrum のみ")
    ap.add_argument("--tag", default="")
    ap.add_argument("--identity", action="store_true", help="identity control: query 自身を library 参照に入れる")
    ap.add_argument("--sets", default="", help="カンマ区切りで set を限定")
    a = ap.parse_args()
    q = pd.read_parquet(P002 / "queries.parquet")
    qs = pd.read_parquet(P002 / "query_spectra.parquet").merge(q[["qid", "set", "group_id", "mode"]], on="qid")
    # J-c1 と J-np/J-e180 は同じ spectrum だが参照規則が違うので別 query として回す
    qs = qs.sort_values(["qid", "row"]).reset_index(drop=True)
    if a.sets:
        qs = qs[qs["set"].isin(a.sets.split(","))].reset_index(drop=True)
    if a.limit:
        qs = qs.iloc[:a.limit]
    setup(qs["row"].to_numpy() if a.identity else None)
    G["identity"] = a.identity
    tasks = []
    for i in range(0, len(qs), BATCH):
        b = qs.iloc[i:i + BATCH]
        tasks.append((b["qid"].tolist(), b["row"].to_numpy(np.int64), b["group_id"].to_numpy(np.int64),
                      (b["set"] == "J-c1").to_numpy(), ((b["set"] == "train") & (b["mode"] == "c1")).to_numpy()))
    print(f"query spectrum {len(qs):,} / task {len(tasks)}", flush=True)
    t = time.time()
    libs, anas = [], []
    with get_context("fork").Pool(a.workers) as p:
        for i, (l, an) in enumerate(p.imap(work, tasks)):
            if l is not None:
                libs.append(l)
            anas.append(an)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)} {time.time() - t:.0f}s", flush=True)
    lib = pd.concat(libs, ignore_index=True)
    ana = pd.concat(anas, ignore_index=True)
    lib.to_parquet(P002 / f"lib{a.tag}.parquet", index=False)
    ana.to_parquet(P002 / f"analog{a.tag}.parquet", index=False)
    print(f"lib {len(lib):,} 行 / analog {len(ana):,} 行 ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
