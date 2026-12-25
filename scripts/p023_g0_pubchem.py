#!/usr/bin/env python3
"""PROP-023 gate 0 の補足: ChEBI/LM 表 (chebi_lm_v1) の各構造が PubChem 索引 (pubchem_idx) に key で入るか、
train (全 fold + J) ・COCONUT との重なり。Dataset は train 構造を除いた補集合なので J panel では救える分子が構成上 0 になる
→ 「被覆を増やすか (PubChem に無い構造の割合)」を DB 単位で測る。
照合は p006_truth_pc.py と同じ: 質量 ±1 ppm の窓 → 重原子組成 (hform) 一致 → 骨格一致 → metric_key。
出力: experiments/evidence/p023-g0/db_overlap.json・data/processed/candidate_db/chebi_lm_v1_pc.parquet
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p023_g0_pubchem.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import metric_key  # noqa: E402
from casmi.pubchem import IDX_DIR, PubChemIndex, heavy_formula, hform_hash, skeleton  # noqa: E402

P = ROOT / "data/processed"
EV = ROOT / "experiments/evidence/p023-g0"
G = {}


def init():
    G["ix"] = PubChemIndex(IDX_DIR)


def work(t):
    from rdkit import Chem
    key, smi, mass = t
    ix = G["ix"]
    hf = hform_hash(heavy_formula(Chem.MolFromSmiles(smi)))
    w = ix.window([mass], ppm=1.0)
    cand = w[np.asarray(ix.hform[w]) == hf] if len(w) else w
    sk = skeleton(smi)
    for r, s in zip(cand, ix.smiles(cand)):
        if skeleton(s) != sk:
            continue
        if metric_key(s) == key:
            return key, True, int(ix.cid[r]), int(len(w))
    return key, False, -1, int(len(w))


def main():
    db = pd.read_parquet(P / "candidate_db/chebi_lm_v1.parquet")
    assert len(db) > 0
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 16)), initializer=init) as p:
        res = p.map(work, list(zip(db["key"], db["smiles"], db["mass"])), chunksize=64)
    r = pd.DataFrame(res, columns=["key", "in_pubchem", "pc_cid", "pc_win1ppm_n"])
    db = db.merge(r, on="key", validate="one_to_one")
    g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "fold"])
    coco = set(pd.read_parquet(P / "candidate_db/coconut_2026-10.parquet", columns=["key"])["key"])
    db["in_train_all"] = db["key"].isin(set(g["metric_key"]))
    db["in_J"] = db["key"].isin(set(g.loc[g["fold"] == "J", "metric_key"]))
    db["in_coconut"] = db["key"].isin(coco)
    db.to_parquet(P / "candidate_db/chebi_lm_v1_pc.parquet", index=False)
    new = ~db["in_train_all"] & ~db["in_coconut"]
    out = {"n": len(db), "in_pubchem": int(db["in_pubchem"].sum()), "in_pubchem_frac": float(db["in_pubchem"].mean()),
           "in_train_all": int(db["in_train_all"].sum()), "in_J": int(db["in_J"].sum()), "in_coconut": int(db["in_coconut"].sum()),
           "new_vs_train_coconut": int(new.sum()), "new_and_not_in_pubchem": int((new & ~db["in_pubchem"]).sum()),
           "not_in_pubchem_mass_dist": db.loc[~db["in_pubchem"], "mass"].describe().to_dict()}
    json.dump(out, open(EV / "db_overlap.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
