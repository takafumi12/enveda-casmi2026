#!/usr/bin/env python3
"""PROP-016: PubChem の質量索引 (data/processed/pubchem_idx、PROP-006 で構築) を提出 NB 用の Kaggle Dataset の形に組む。

中身は casmi.pubchem.PubChemIndex が読むファイルだけ (mass / off / smiles / cid / charge / hform の .npy、DONE、meta.json)。
作業用の _chunks は入れない。容量を節約するため hard link で置く。manifest.json に sha256 (NB 側で照合)。
出力: data/processed/kaggle_assets/casmi26-pubchem-idx/
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/processed/pubchem_idx"
OUT = ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"
FILES = ["mass.npy", "off.npy", "smiles.npy", "cid.npy", "charge.npy", "hform.npy", "DONE", "meta.json"]
SLUG = "casmi26-pubchem-idx"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main():
    assert (SRC / "DONE").exists(), "PubChem 索引が未完成"
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dst = OUT / f
        if not dst.exists():
            os.link(SRC / f, dst)
        assert dst.stat().st_size == (SRC / f).stat().st_size
    man = {"prop": "PROP-016", "source": "PubChem FTP Compound/Extras 2026-09-27 (CID-SMILES 等、PROP-006 で索引化)",
           "license_note": "NCBI Data Usage Policies (台帳: ok・但し書き。規約ページと host 発言は要確認)",
           "sha256": {f: sha(OUT / f) for f in FILES}}
    json.dump(man, open(OUT / "manifest.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"title": SLUG, "id": f"kanekotakafumi/{SLUG}", "licenses": [{"name": "other"}]},
              open(OUT / "dataset-metadata.json", "w"), indent=1)
    print(f"{OUT}: {sum((OUT / f).stat().st_size for f in FILES) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
