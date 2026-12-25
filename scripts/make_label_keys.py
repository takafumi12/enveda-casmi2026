#!/usr/bin/env python3
"""train label (normalized_smiles) の metric key と付随属性を unique SMILES 単位で計算する (PROP-001 G2)。

出力: data/processed/label_keys.parquet (1 行 = 1 unique normalized_smiles)
  metric_key       : casmi.metric.metric_key (stereo 除去 → tautomer canonical → IK14) = 採点 key
  official_key     : stereo を除去しない公式 key (stereo 依存 tautomer の検出用)
  key_noiso        : isomericSmiles=False で stereo 除去した場合の key (同位体も消える — R8e)
  key_std          : standardize_candidate (最大 fragment + 中和) を通した後の metric key (候補側経路)
  ik14_rdkit       : tautomer 正規化なしの RDKit InChIKey14 (inchikey14 列との照合用)
  flags            : has_stereo / has_isotope / n_frag / has_charge
  np_score         : RDKit Contrib NP_Score (Ertl NP-likeness、split の NP 層化に使用)
  formula_rdkit / n_heavy / mono_mass

使い方: .venv/bin/python scripts/make_label_keys.py [--workers 64]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

_np_model = None


def _init():
    global _np_model
    import rdkit
    p = Path(rdkit.__file__).parent / "Contrib" / "NP_Score"
    sys.path.insert(0, str(p))
    import npscorer
    _np_model = npscorer.readNPModel(str(p / "publicnp.model.gz"))


def _one(smi: str) -> dict:
    import npscorer
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    from casmi.metric import metric_key, official_key, standardize_candidate

    t0 = time.perf_counter()
    out = {"normalized_smiles": smi}
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        out["parse_ok"] = False
        return out
    out["parse_ok"] = True
    out["has_stereo"] = any(c in smi for c in "@/\\")
    out["has_isotope"] = any(a.GetIsotope() for a in mol.GetAtoms())
    out["n_frag"] = len(Chem.GetMolFrags(mol))
    out["has_charge"] = any(a.GetFormalCharge() for a in mol.GetAtoms())
    out["net_charge"] = Chem.GetFormalCharge(mol)
    out["ik14_rdkit"] = Chem.MolToInchiKey(mol)[:14]
    out["official_key"] = official_key(smi)
    out["metric_key"] = metric_key(smi)
    m2 = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
    out["key_noiso"] = official_key(Chem.MolToSmiles(m2)) if m2 is not None else None
    std = standardize_candidate(smi)
    out["std_smiles_changed"] = std is not None and std != Chem.MolToSmiles(mol)
    out["key_std"] = metric_key(std) if std else None
    out["formula_rdkit"] = rdMolDescriptors.CalcMolFormula(mol)
    out["n_heavy"] = mol.GetNumHeavyAtoms()
    out["mono_mass"] = Descriptors.ExactMolWt(mol)
    try:
        out["np_score"] = float(npscorer.scoreMol(mol, _np_model))
    except Exception:  # noqa: BLE001 — NP score は層化用の補助値。失敗は null で記録し件数を報告
        out["np_score"] = None
    out["sec"] = time.perf_counter() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "data/processed/label_keys.parquet"))
    a = ap.parse_args()
    meta = pl.read_parquet(ROOT / "data/raw/train.parquet", columns=["normalized_smiles"])
    smis = meta["normalized_smiles"].unique().sort().to_list()
    assert len(smis) > 200_000, f"unique SMILES が少なすぎる: {len(smis)}"
    print(f"unique normalized_smiles = {len(smis):,}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, smis, chunksize=256)):
            rows.append(r)
            if i % 20000 == 0:
                print(f"  {i:,} / {len(smis):,}  {time.time() - t0:.0f}s", flush=True)
    df = pl.DataFrame(rows, infer_schema_length=None).sort("normalized_smiles")
    assert df.height == len(smis)
    df.write_parquet(a.out)
    print(f"保存 {a.out}  {df.height:,} 行  {time.time() - t0:.0f}s")
    print(df.select(pl.col("parse_ok").sum(), pl.col("metric_key").null_count(), pl.col("np_score").null_count()))


if __name__ == "__main__":
    main()
