#!/usr/bin/env python3
"""PROP-002 #2-3: ranker の特徴表 (query × 候補)。

チャネル (A = 公開 analog-propagation 系の 4 チャネル):
  library : 候補 key の参照 spectrum との最大 cosine (全 adduct / 同 adduct)、参照本数
  analog  : max_a sim_a^p · Tanimoto(候補, analog の構造) (p = 1, 3)、上位 20 の sim^3 加重平均、上位 10 の最大 Tanimoto
  FPNet   : Bernoulli 対数尤度 (out-of-fold: 学習行・T-iso は自分の group を見ていない half の model、J は 2 本の平均)
  MetFrag : 説明強度割合 (平均・最大)・説明 peak 数
  その他  : |Δppm|、窓の候補数。各主スコアに query 内の順位と最大値との差
**由来 (train か COCONUT か J か) を示す特徴は入れない** (§2.2)。

--level molecule (既定): 分子内の spectrum を集約 (最大・平均)。--level spectrum: spectrum ごとに 1 unit (L5 用)。
出力: data/processed/p002/features_{level}.parquet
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

from casmi.channels.features import unit_features  # noqa: E402

P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data" / "processed" / "p002"))  # 別版の再現用に差し替え可
POOL_DIR = Path(os.environ.get("CASMI_POOL_DIR", ROOT / "data" / "processed" / "candidate_db" / "pool_v1"))  # PROP-010: pool_v1 + PubChem
G = {}


def setup(level: str):
    q = pd.read_parquet(P002 / "queries.parquet")
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    cand = pd.read_parquet(P002 / "cand.parquet")
    pool = pd.read_parquet(POOL_DIR / "pool.parquet", columns=["pidx", "key"])
    G["fp"] = np.load(POOL_DIR / "fp.npy")
    G["key"] = pool["key"].to_numpy()
    pidx_of_key = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["normalized_smiles"])
    gk = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                         columns=["normalized_smiles", "metric_key"]).set_index("normalized_smiles")["metric_key"]
    row_key = gk.reindex(meta["normalized_smiles"]).to_numpy()
    # analog: 参照行 → pool の pidx (参照は学習 fold の行なので全て pool にある)
    ana = pd.read_parquet(P002 / "analog.parquet")
    ana["a_pidx"] = pidx_of_key.reindex(row_key[ana["ref_row"].to_numpy()]).to_numpy()
    assert ana["a_pidx"].notna().all(), "analog の参照構造が pool に無い"
    ana["sim"] = np.maximum(ana["cos"], ana["cos_nl"])
    G["ana"] = {k: v for k, v in ana.groupby("qid")}
    lib = pd.read_parquet(P002 / "lib.parquet")
    lib["pidx"] = pidx_of_key.reindex(lib["key"]).to_numpy()
    G["lib"] = {k: v for k, v in lib.dropna(subset=["pidx"]).groupby("qid")}
    mf = pd.read_parquet(P002 / "metfrag.parquet")
    cand = cand.merge(mf, on=["qid", "pidx"], how="left", validate="one_to_one")
    G["cand"] = {k: v for k, v in cand.groupby("qid")}
    # FPNet logits (行順は fpnet_logit_rows.npy)
    lrows = np.load(P002 / "fpnet_logit_rows.npy")
    G["lpos"] = pd.Series(np.arange(len(lrows)), index=lrows)
    G["L0"] = np.load(P002 / "fpnet_h0_logits.npy", mmap_mode="r")
    G["L1"] = np.load(P002 / "fpnet_h1_logits.npy", mmap_mode="r")
    G["rows_of"] = qs.groupby("qid")["row"].apply(np.asarray).to_dict()
    # PROP-008 P1: 公開 FPNet 対の logits (query_spectra の行順) と pool の 6,930 bit FP に差し替える
    if os.environ.get("CASMI_FPNET_QS_LOGITS"):
        # 1 本 (P1: 全 query 共通) または「h0,h1」の 2 本 (③: OOF — J は 2 本の平均、学習行は自 group と逆の half)
        paths = os.environ["CASMI_FPNET_QS_LOGITS"].split(",")
        G["Lqs_h"] = [np.load(p, mmap_mode="r") for p in paths]
        G["Lqs"] = G["Lqs_h"][0]
        assert all(len(x) == len(qs) for x in G["Lqs_h"]) and len(paths) in (1, 2)
        G["qs_pos"] = {k: v for k, v in qs.reset_index(drop=True).groupby("qid").indices.items()}
        G["qs_rows"] = qs["row"].to_numpy()
        # PROP-020: J の query だけ別の logits (学習 fold 全量の FPNet)。学習行・T-iso は上の OOF のまま
        if os.environ.get("CASMI_FPNET_J_LOGITS"):
            G["Lqs_j"] = np.load(os.environ["CASMI_FPNET_J_LOGITS"], mmap_mode="r")
            assert len(G["Lqs_j"]) == len(qs)
        G["fp_model"] = np.load(os.environ["CASMI_FP_MODEL"])
        assert len(G["fp_model"]) == len(G["fp"])
    G["q"] = q.set_index("qid")
    G["level"] = level


def _logits(qid, rows):
    """out-of-fold の選択: J は 2 本の平均 (PROP-007 では自分と逆の half)、fold の query は自 group と逆の half の model。"""
    if "Lqs" in G:  # PROP-008: P1 = 公開 FPNet 対 (全 query 共通、OOF ではない) / ③ = 自前 FPNet の OOF 2 half
        p = G["qs_pos"][qid]
        rr = G["qs_rows"][p]
        o = pd.Series(np.arange(len(p)), index=rr).reindex(rows).to_numpy()
        assert not np.isnan(o).any()
        ix = p[o.astype(np.int64)]
        if len(G["Lqs_h"]) == 1:
            return G["Lqs"][ix].astype(np.float32)
        info = G["q"].loc[qid]
        if info["set"].startswith("J-") and "Lqs_j" in G:
            return G["Lqs_j"][ix].astype(np.float32)
        if info["set"].startswith("J-"):
            return (G["Lqs_h"][0][ix].astype(np.float32) + G["Lqs_h"][1][ix].astype(np.float32)) / 2
        from casmi.oof import oof_half

        h = int(oof_half(info["group_id"], int(os.environ.get("CASMI_OOF_SALT", "0"))))  # PROP-008: 床の測定は別分割
        return G["Lqs_h"][1 - h][ix].astype(np.float32)
    pos = G["lpos"].reindex(rows).to_numpy()
    assert not np.isnan(pos).any()
    pos = pos.astype(np.int64)
    info = G["q"].loc[qid]
    # PROP-007 (CASMI_FPNET_OOF_ALL=1): FPNet の 2 half を J を含む train 全体で切ったので、J の分子も自分と逆の half を使う
    if info["set"].startswith("J-") and os.environ.get("CASMI_FPNET_OOF_ALL") != "1":
        return (G["L0"][pos].astype(np.float32) + G["L1"][pos].astype(np.float32)) / 2
    return (G["L1"] if info["group_id"] % 2 == 0 else G["L0"])[pos].astype(np.float32)


def work(qid):
    cand_q = G["cand"][qid]
    rows = G["rows_of"][qid]
    L = _logits(qid, rows)
    lib_q, ana_q = G["lib"].get(qid), G["ana"].get(qid)
    if G["level"] == "molecule":
        units = [(qid, rows, L)]
    else:
        units = [(f"{qid}#{r}", np.array([r]), L[j:j + 1]) for j, r in enumerate(rows)]
    out = []
    for uid, rr, LL in units:
        df = unit_features(cand_q, rr, lib_q, ana_q, LL, G["fp"], G.get("fp_model"))
        df.insert(0, "pidx", cand_q["pidx"].to_numpy())
        df.insert(0, "unit", uid)
        df.insert(0, "qid", qid)
        df["is_truth"] = cand_q["is_truth"].to_numpy()
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="molecule", choices=["molecule", "spectrum"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 64)))
    ap.add_argument("--sets", default="", help="カンマ区切りで set を限定 (spectrum 用: J-np,J-e180,J-alt)")
    a = ap.parse_args()
    t = time.time()
    setup(a.level)
    qids = sorted(G["cand"])
    if a.sets:
        keep = set(a.sets.split(","))
        qids = [x for x in qids if G["q"].at[x, "set"] in keep]
    print(f"setup {time.time() - t:.0f}s / query {len(qids):,}", flush=True)
    res = []
    with get_context("fork").Pool(a.workers) as p:
        for i, df in enumerate(p.imap_unordered(work, qids, chunksize=8)):
            res.append(df)
            if i % 5000 == 0:
                print(f"  {i:,} {time.time() - t:.0f}s", flush=True)
    feat = pd.concat(res, ignore_index=True).sort_values(["qid", "unit", "pidx"]).reset_index(drop=True)
    num = feat.drop(columns=["qid", "unit", "pidx", "is_truth"])
    assert (num.abs().sum() > 0).all(), f"全ゼロの特徴: {list(num.columns[num.abs().sum() == 0])}"
    feat.to_parquet(P002 / f"features_{a.level}.parquet", index=False)
    print(f"features {feat.shape} {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
