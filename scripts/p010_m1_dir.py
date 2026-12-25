#!/usr/bin/env python3
"""PROP-010: M1 の特徴表を作るための作業 dir (p002_features.py の入力の形)。

prepare: --src (A' の dir: queries / query_spectra / cand / analog / lib / metfrag / A と A' の FPNet logits) から
  候補 = A' の自然被覆の候補 (J: 強制挿入行を除く・J-c1 の jc1_reference は残す / 学習行・T-alt: 自 group の構造のうち
  COCONUT に無いものを除く) + PubChem の上位 K (p010_pubchem_cands.py の r2 ≤ K、pidx は pool_m1)
  → <out>/cand.parquet・pc_rows.parquet、MetFrag を計算する PubChem 行だけの <out>/pc_tmp/
merge: pc_tmp/metfrag.parquet と A' の metfrag.parquet (自然被覆の行) を合わせて <out>/metfrag.parquet
  .venv/bin/python scripts/p010_m1_dir.py prepare --src data/processed/p008/own --pc data/processed/p010/pc/t0.parquet \\
      --pool data/processed/p010/pool_m1 --k 100 --out data/processed/p010/m1/t0
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.pool import neutral_mass, truth_keyset  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
V1 = ROOT / "data/processed/candidate_db/pool_v1"
LINKS = ["queries.parquet", "query_spectra.parquet", "analog.parquet", "lib.parquet", "fpnet_logit_rows.npy",
         "fpnet_h0_logits.npy", "fpnet_h1_logits.npy", "logits_h0.npy", "logits_h1.npy"]


def natural_mask(cand: pd.DataFrame, q: pd.DataFrame, key: np.ndarray, jg: np.ndarray) -> np.ndarray:
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "group_id"])
    own = g.groupby("group_id")["metric_key"].apply(set).to_dict()
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    jc1 = pd.read_parquet(SPLIT / "jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])
    st = q["set"].reindex(cand["qid"]).to_numpy()
    gid = q["group_id"].reindex(cand["qid"]).to_numpy()
    k = key[cand["pidx"].to_numpy()]
    is_j = pd.Series(st).str.startswith("J-").to_numpy()
    forced = jg[cand["pidx"].to_numpy()] >= 0
    keep_c1 = (st == "J-c1") & pd.Series(k).isin(jc1_keys).to_numpy()
    own_rm = np.array([(not j) and (kk in own.get(int(gg), ())) and (kk not in coco) for j, kk, gg in zip(is_j, k, gid)])
    return ~((is_j & forced & ~keep_c1) | own_rm)


def prepare(a):
    src, out = Path(a.src), Path(a.out)
    (out / "pc_tmp").mkdir(parents=True, exist_ok=True)
    for f in LINKS:
        assert (src / f).exists(), f"{src / f} が無い"
        for d in (out, out / "pc_tmp"):
            if not (d / f).exists():
                os.symlink((src / f).resolve(), d / f)
    q = pd.read_parquet(src / "queries.parquet").set_index("qid")
    q = q[q["set"].isin(a.sets.split(","))]
    v1 = pd.read_parquet(V1 / "pool.parquet", columns=["key", "j_group"])
    pool = pd.read_parquet(Path(a.pool) / "pool.parquet", columns=["pidx", "key"])
    assert (pool["key"].to_numpy()[:len(v1)] == v1["key"].to_numpy()).all(), "pool_m1 の先頭が pool_v1 と違う"
    cand = pd.read_parquet(src / "cand.parquet")
    cand = cand[cand["qid"].isin(q.index)]
    nat = cand[natural_mask(cand, q, v1["key"].to_numpy(), v1["j_group"].to_numpy())]
    pc = pd.read_parquet(a.pc)
    pc = pc[pc["qid"].isin(q.index)]
    if pc["k1"].nunique() > 1:   # G0-4 の比較用の表 (k1 を複数) から選んだ K1 の分を使う
        assert a.k1, "k1 が複数の表には --k1 が要る"
        pc = pc[pc["k1"] == a.k1]
    assert len(pc) > 0
    pc = pc[pc["r2"] <= a.k]
    nd = int(pc.duplicated(["qid", "key"]).sum())
    assert nd == 0, f"PubChem の候補に同じ分子内で同じ key が {nd} 行 (骨格の前選別を疑う — PROP-010 §6.2)"
    pidx_of = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    pc = pc.assign(pidx=pidx_of.reindex(pc["key"]).to_numpy())
    assert pc["pidx"].notna().all(), "pool_m1 に無い PubChem key"
    pc["pidx"] = pc["pidx"].astype(np.int64)
    dup = pd.MultiIndex.from_frame(pc[["qid", "pidx"]]).isin(pd.MultiIndex.from_frame(nat[["qid", "pidx"]]))
    assert not dup.any(), f"PubChem の行が A' の候補と重複 {int(dup.sum())} 行 (key の重複除去を疑う)"
    qs = pd.read_parquet(src / "query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    qs = qs.merge(meta, on="row", how="left")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    m_of = qs.groupby("qid")["m"].apply(np.asarray).to_dict()
    tk = {u: truth_keyset(s) for u, s in q["truth_smiles"].items()}
    pc["is_truth"] = [k in tk[u] for u, k in zip(pc["qid"], pc["key"])]
    pc["dppm"] = [float(np.nanmin(np.abs(m - m_of[u]) / m_of[u] * 1e6)) for u, m in zip(pc["qid"], pc["mass"])]
    assert pc["dppm"].max() <= 10.0 + 1e-3, f"窓外の PubChem 候補 (dppm 最大 {pc['dppm'].max():.2f})"
    pcr = pc[["qid", "pidx", "is_truth", "dppm"]].astype({"dppm": np.float32})
    m1 = pd.concat([nat, pcr], ignore_index=True).sort_values(["qid", "pidx"]).reset_index(drop=True)
    m1.to_parquet(out / "cand.parquet", index=False)
    pcr[["qid", "pidx"]].to_parquet(out / "pc_rows.parquet", index=False)
    pcr.to_parquet(out / "pc_tmp" / "cand.parquet", index=False)
    print(f"自然被覆の候補 {len(nat):,} 行 (元 {len(cand):,}) + PubChem {len(pcr):,} 行 / 分子 {m1['qid'].nunique():,} / "
          f"PubChem の正解行 {int(pcr['is_truth'].sum()):,}", flush=True)


def merge(a):
    src, out = Path(a.src), Path(a.out)
    cand = pd.read_parquet(out / "cand.parquet", columns=["qid", "pidx"])
    mf0 = pd.read_parquet(src / "metfrag.parquet")
    mfp = pd.read_parquet(out / "pc_tmp" / "metfrag.parquet")
    pcr = pd.read_parquet(out / "pc_rows.parquet")
    nat = cand.merge(pcr, on=["qid", "pidx"], how="left", indicator=True)
    nat = nat[nat["_merge"] == "left_only"][["qid", "pidx"]]   # PubChem の行は pool_v1 にある構造 (自 group 等) でも計算し直した値を使う
    mf = pd.concat([mf0.merge(nat, on=["qid", "pidx"]), mfp], ignore_index=True)
    assert not mf.duplicated(["qid", "pidx"]).any()
    assert len(mf) == len(cand), f"MetFrag の行が候補と合わない ({len(mf)} vs {len(cand)})"
    mf.to_parquet(out / "metfrag.parquet", index=False)
    print(f"metfrag {len(mf):,} 行 (PubChem {len(mfp):,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "merge"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--pc", default="")
    ap.add_argument("--pool", default="")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k1", type=int, default=0, help="k1 が複数の表から使う K1")
    ap.add_argument("--sets", default="train,J-alt,J-np,J-c1,T-alt", help="M1 を作る set (J-e180・T-iso は作らない)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (prepare if a.step == "prepare" else merge)(a)


if __name__ == "__main__":
    main()
