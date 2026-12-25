#!/usr/bin/env python3
"""PROP-006 §2.1 #3・§2.2 G0-a / G0-b / R7: 正解は PubChem 索引にあるか、ベースラインの候補源にあるか。

分子ごと (J-alt / J-np / J-c1 / 学習 fold 0-4 の query、抽出 t0) に:
  - R7: 正解そのものが索引の規則 (元素・同位体・質量・標準化) で落ちるか (`casmi.pubchem.process_smiles` の理由)
  - pc_in_window: 正解の metric key が「query 窓 (分子内 spectrum の ±10 ppm の和集合)」の PubChem 行にあるか
  - pc_in_truth_mass: 正解の中性換算質量 ±10 ppm の PubChem 行にあるか (query 窓外 = L2 の切り分け用)
    key の照合は重原子組成 (hform) が一致する行だけに掛ける (同じ key ⇒ 同じ重原子組成)
  - base_cov: ベースラインの候補源に正解があるか
      J 側: 学習 fold (J を除く) ∪ COCONUT (eval-protocol v2)。J-c1 は jc1_reference も被覆に数える
      学習 fold 側 (§2.4 fold 内自然被覆): COCONUT ∪ (学習 fold − 自分の group の構造)
  - 分類: base / pubchem_only / nowhere
出力: data/processed/p006/truth_pc.parquet + evidence の要約 json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import metric_key  # noqa: E402
from casmi.pool import neutral_mass, truth_keyset  # noqa: E402
from casmi.pubchem import IDX_DIR, OK, PubChemIndex, heavy_formula, hform_hash, process_smiles, skeleton  # noqa: E402

P002 = Path(os.environ.get("CASMI_P002_DIR", ROOT / "data/processed/p002"))  # PROP-010: T-alt の query 表にも使う
OUT = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006"))  # 試験用に差し替え可
SPLIT = ROOT / "data/processed/splits/split_v2"
SETS = ["J-alt", "J-np", "J-c1", "train", "T-alt"]   # T-alt (PROP-010) は学習 fold 側と同じ fold 内自然被覆
G = {}


def truth_info(truth_smiles: str):
    """正解 (`,` 区切り) → (key 集合, hform 集合, 中性換算質量の集合, R7 の理由 (全成分で最良のもの))。"""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    keys = truth_keyset(truth_smiles)
    hf, ms, reasons = set(), set(), []
    for s in truth_smiles.split(","):
        if not s:
            continue
        r, ss, m, q, h = process_smiles(s)
        reasons.append(r)
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            hf.add(hform_hash(heavy_formula(mol)))   # 多成分なら全成分込み = 候補 (最大 fragment) と一致しない
            ms.add(ExactMolWt(mol) - Chem.GetFormalCharge(mol) * 1.00782503207)
        if m is not None:
            ms.add(m)
    reason = OK if OK in reasons else sorted(reasons)[0]
    return keys, hf, ms, reason


def member(rows: np.ndarray, keys: frozenset, hf: set, sk: set):
    """rows の中で正解 key を持つ行 (最初の 1 行) と、key を計算した行数。"""
    ix = G["ix"]
    if len(rows) == 0 or not hf:
        return -1, 0
    cand = rows[np.isin(np.asarray(ix.hform[rows]), list(hf))]
    nk = 0
    for r, s in zip(cand, ix.smiles(cand)):
        if skeleton(s) not in sk:      # 必要条件 (同じ key ⇒ 同じ骨格) で key の計算を減らす
            continue
        nk += 1
        if metric_key(s) in keys:
            return int(r), nk
    return -1, nk


def work(task):
    qid, truth, masses = task
    ix = G["ix"]
    keys, hf, ms, reason = truth_info(truth)
    w = ix.window(masses)
    sk = {skeleton(x) for x in truth.split(",") if x} - {None}
    hit_w, nk = member(w, keys, hf, sk)
    tw = ix.window(np.array(sorted(ms))) if ms else np.zeros(0, np.int64)
    hit_t, _ = (hit_w, 0) if hit_w >= 0 else member(tw, keys, hf, sk)
    row = hit_w if hit_w >= 0 else hit_t
    return {"qid": qid, "r7_reason": reason, "pc_window_n": int(len(w)), "pc_hform_checked": nk,
            "pc_in_window": hit_w >= 0, "pc_in_truth_mass": hit_t >= 0,
            "pc_row": row, "pc_cid": int(ix.cid[row]) if row >= 0 else -1, "truth_keys": sorted(keys)}


def init():
    G["ix"] = PubChemIndex(os.environ.get("P006_IDX", IDX_DIR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    q = pd.read_parquet(P002 / "queries.parquet")
    q = q[q["set"].isin(SETS)].reset_index(drop=True)
    if a.limit:
        q = q.groupby("set").head(a.limit).reset_index(drop=True)
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    qs = qs[qs["qid"].isin(q["qid"])].merge(meta, on="row", how="left")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    assert qs["m"].notna().all()
    m_of = qs.groupby("qid")["m"].apply(np.asarray).to_dict()
    missing = set(q["qid"]) - set(m_of)
    assert not missing, f"spectrum の無い分子 {len(missing)}"
    tasks = [(u, t, m_of[u]) for u, t in zip(q["qid"], q["truth_smiles"])]
    with get_context("spawn").Pool(a.workers, initializer=init) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(work, tasks, chunksize=16)):
            res.append(r)
            if i % 5000 == 0:
                print(f"  {i:,}/{len(tasks):,} {time.time() - t0:.0f}s", flush=True)
    df = q.merge(pd.DataFrame(res), on="qid", validate="one_to_one")
    # ---- ベースラインの被覆 (J 側 = eval-protocol v2、学習 fold 側 = fold 内自然被覆 §2.4)
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "fold", "group_id"])
    train_keys = set(g.loc[g["fold"].isin(list("01234")), "metric_key"])
    j_keys = set(g.loc[g["fold"] == "J", "metric_key"])
    assert not (train_keys & j_keys), "学習 fold に J 構造 (split の破損)"
    coco = set(pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    keys_of_group = g.groupby("group_id")["metric_key"].apply(set).to_dict()
    jc1 = pd.read_parquet(SPLIT / "jc1_reference.parquet", columns=["group_id"])
    jc1_keys = set(g.loc[g["group_id"].isin(jc1["group_id"]), "metric_key"])   # J-c1 だけの class1_reference (R-2 R10)
    base_cov, in_coco = [], []
    for s, gid, tk in zip(df["set"], df["group_id"], df["truth_keys"]):
        tk = set(tk)
        fold_side = s in ("train", "T-alt")
        own = keys_of_group.get(gid, set()) if fold_side else set()
        assert not fold_side or own, f"group {gid} の key が無い"
        cov = (tk & coco) or (tk & (train_keys - own)) or (s == "J-c1" and tk & jc1_keys)
        base_cov.append(bool(cov))
        in_coco.append(bool(tk & coco))
    df["base_cov"], df["in_coconut"] = base_cov, in_coco
    df["cls"] = np.where(df["base_cov"], "base", np.where(df["pc_in_window"], "pubchem_only", "nowhere"))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "truth_pc.parquet", index=False)
    # ---- 要約
    df["grp"] = np.where(df["set"] == "train", "train_f" + df["fold"].astype(str), df["set"])
    summ = {}
    for k, d in df.groupby("grp"):
        summ[k] = {"n_mol": len(d), "base_cov": float(d["base_cov"].mean()),
                   "pubchem_only": float((d["cls"] == "pubchem_only").mean()),
                   "n_pubchem_only": int((d["cls"] == "pubchem_only").sum()),
                   "nowhere": float((d["cls"] == "nowhere").mean()),
                   "pc_member_window": float(d["pc_in_window"].mean()),
                   "pc_member_truth_mass_not_window": int((d["pc_in_truth_mass"] & ~d["pc_in_window"]).sum()),
                   "r7_dropped": d["r7_reason"].value_counts().drop(OK, errors="ignore").to_dict(),
                   "r7_dropped_frac": float((d["r7_reason"] != OK).mean()),
                   "pc_window_median": float(d["pc_window_n"].median()),
                   "pc_window_p90": float(d["pc_window_n"].quantile(.9)),
                   "pc_window_max": int(d["pc_window_n"].max())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"index": json.load(open(Path(os.environ.get("P006_IDX", IDX_DIR)) / "meta.json")), "by_group": summ,
           "seconds": round(time.time() - t0)}
    json.dump(res, open(out / "truth_pc.json", "w"), ensure_ascii=False, indent=1)
    print(pd.DataFrame(summ).T[["n_mol", "base_cov", "pubchem_only", "n_pubchem_only", "nowhere", "r7_dropped_frac",
                                "pc_window_median"]].to_string())


if __name__ == "__main__":
    main()
