#!/usr/bin/env python3
"""COCONUT 2.0 CSV (一次配布元、CC0) → 候補表 parquet (PROP-002 §2.2 pool_v1 の COCONUT 部分)。

各 SMILES を standardize_candidate (最大 fragment → 中和) → stereo 除去 → metric_key。
中性単同位体質量・分子式は標準化後の構造から RDKit で計算。電荷が残る構造 (中和できない flavylium・4 級アンモニウム等) は
「中性換算質量」= ExactMolWt − 電荷 × H (protonation 違いの中性形の質量。label 側と同じ規則 — casmi.pool)。
metric_key で一意化: 電荷 0 の表記を優先、次に CSV の行順 (InChIKey14 は protonation を区別しないので、
flavylium 陽イオンと中性 flavonol が同じ key になる — 天井表で実測)。
提出物に入れる表なので `coconut_id` 以外の由来情報は残さない。

  .venv/bin/python scripts/build_coconut.py --csv data/external/coconut/coconut_csv-10-2026.zip \
      --out data/processed/candidate_db/coconut_2026-10.parquet
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

ROOT_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(ROOT_SRC))
from casmi.pool import dedupe_prefer_neutral  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MASS_RANGE = (50.0, 1300.0)  # test は 157-1159 Da。重い構造は tautomer 正規化が極端に遅いので先に落とす


def _one(smi):
    """SMILES → (key, 提出用 SMILES, 分子式, 中性換算質量, 電荷)。標準化・key 不能なら None。"""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.metric import official_key, standardize_candidate, strip_stereo_smiles
    from casmi.pool import neutral_equiv_mass

    st = standardize_candidate(smi)
    if st is None:
        return None
    ss = strip_stereo_smiles(st)
    if ss is None:
        return None
    k = official_key(ss)
    mol = Chem.MolFromSmiles(ss)
    if k is None or mol is None:
        return None
    q = Chem.GetFormalCharge(mol)
    return k, ss, CalcMolFormula(mol), neutral_equiv_mass(ExactMolWt(mol), q), q


def read_csv(path: Path) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".csv")]
            assert len(names) == 1, names
            with z.open(names[0]) as f:
                return pd.read_csv(f, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 64)))
    a = ap.parse_args()
    df = read_csv(Path(a.csv))
    scol = next(c for c in ("canonical_smiles", "smiles", "SMILES") if c in df.columns)
    icol = next((c for c in ("identifier", "coconut_id", "id") if c in df.columns), None)
    print(f"LOADED COCONUT rows={len(df):,} smiles 列={scol} id 列={icol}", flush=True)
    assert len(df) > 100_000
    n_raw = len(df)
    if "exact_molecular_weight" in df.columns:  # 塩・対イオン込みの値なので上限に余裕 (+200 Da) を持たせて前選別
        df = df[pd.to_numeric(df["exact_molecular_weight"], errors="coerce").fillna(0) <= MASS_RANGE[1] + 200]
        df = df.reset_index(drop=True)
    print(f"質量の前選別 {n_raw:,} → {len(df):,}", flush=True)
    smis = df[scol].astype(str).tolist()
    res = []
    with get_context("spawn").Pool(a.workers) as p:
        for i, r in enumerate(p.imap(_one, smis, chunksize=50)):
            res.append(r)
            if i % 100_000 == 0:
                print(f"  {i:,}", flush=True)
    ok = [(i, r) for i, r in enumerate(res) if r is not None]
    out = pd.DataFrame([r for _, r in ok], columns=["key", "smiles", "formula", "mass", "charge"])
    out["coconut_id"] = df[icol].iloc[[i for i, _ in ok]].astype(str).to_numpy() if icol else ""
    n_parse_fail = len(df) - len(out)
    out = out[(out["mass"] >= MASS_RANGE[0]) & (out["mass"] <= MASS_RANGE[1])]
    n_mass = len(out)
    # 同じ key (InChIKey14 は protonation を区別しない) は電荷 0 の表記を優先し、次に CSV の行順
    out = dedupe_prefer_neutral(out).sort_values("mass", kind="stable").reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    stats = {"rows_raw": n_raw, "rows_in": len(df), "parse_or_std_fail": n_parse_fail, "in_mass_range": n_mass,
             "unique_keys": len(out), "charged_kept": int((out["charge"] != 0).sum()), "mass_range": MASS_RANGE, "source": str(a.csv)}
    json.dump(stats, open(Path(a.out).with_suffix(".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
