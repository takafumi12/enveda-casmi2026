"""PROP-065 (info): GLACIER の学習コード (ms-pred 708148c) が train の spectrum で公式 ckpt から fine-tune できるかの小さい試し。

段 make: train の enveda-180 [M+H]+ (CE 1 本・J 以外) から N 本を選び、ms-pred の dataset の形 (labels.tsv・spec_files.hdf5・splits/split.tsv)
         と、同式の decoy 表 (pubchem_formulae_inchikey.hdf5 の形、中身は pool_v1 の J 以外の構造) を作る。
         装置は推論 (fwd_glacier.instr_token・Ahmed の gl_runner) と同じく timsTOF → "QTOF"。
その後の段 (MAGMa → 部分式 → 強度の付け足し → train_contr_joint を公式 ckpt から) は scripts/p065_probe.sh が ms-pred の
スクリプトをそのまま呼ぶ (cwd = WORK、ms-pred は data/spec_datasets/<name> を相対で読む)。

実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p065_probe.py make --n 400
出力: data/processed/p065/probe/data/spec_datasets/enveda_mini/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/processed/p065/probe"
NAME = "enveda_mini"


def write_str(h5, name, data):
    ds = h5.create_dataset(name, (1,), dtype=h5py.special_dtype(vlen=str), compression="gzip")
    ds[0] = data


def make(n: int, seed: int):
    dd = WORK / "data/spec_datasets" / NAME
    (dd / "splits").mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "ingest_lib", "adduct", "collision_energy_ev", "normalized_smiles", "inchikey", "molecular_formula", "precursor_mz"])
    rows = pd.read_parquet(ROOT / "data/processed/splits/split_v2/rows.parquet", columns=["row", "group_id", "fold", "label_conflict"])
    d = meta.merge(rows, on="row")
    d = d[(d.ingest_lib == "enveda-180") & (d.adduct == "[M+H]+") & d.fold.ne("J") & ~d.label_conflict
          & d.collision_energy_ev.map(lambda x: x is not None and len(x) == 1)]
    d = d.drop_duplicates("group_id").sample(n=n, random_state=seed).sort_values("row").reset_index(drop=True)
    # group 単位で train / val / test = 80 / 15 / 5 %
    r = np.random.default_rng(seed).random(len(d))
    d["split"] = np.where(r < 0.80, "train", np.where(r < 0.95, "val", "test"))

    # 生の peak を必要な row group だけ読む
    pf = pq.ParquetFile(ROOT / "data/raw/train.parquet")
    need = set(d.row.tolist())
    peaks, off = {}, 0
    for i in range(pf.metadata.num_row_groups):
        nrg = pf.metadata.row_group(i).num_rows
        idx = [x - off for x in need if off <= x < off + nrg]
        if idx:
            t = pf.read_row_group(i, columns=["ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
            for j in idx:
                peaks[j + off] = (np.asarray(t.ms2_mzs.iloc[j]), np.asarray(t.ms2_normalized_intensities.iloc[j]))
        off += nrg
    assert len(peaks) == len(d), f"peak を読めなかった row がある: {len(peaks)}/{len(d)}"

    lab = []
    with h5py.File(dd / "spec_files.hdf5", "w") as h5:
        for x in d.itertuples():
            spec = f"enveda_r{x.row}"
            ce = float(x.collision_energy_ev[0])
            mz, it = peaks[x.row]
            assert len(mz) > 0, f"0 peak: row {x.row}"
            body = "\n".join(f"{a:.5f} {b:.6f}" for a, b in zip(mz, it))
            txt = (f">compound {spec}\n>formula {x.molecular_formula}\n>parentmass {x.precursor_mz:.5f}\n>ionization [M+H]+\n"
                   f">instrumentation QTOF\n\n>collision {ce:g}\n{body}\n")
            write_str(h5, f"{spec}.ms", txt)
            lab.append({"dataset": NAME, "spec": spec, "ionization": "[M+H]+", "formula": x.molecular_formula, "smiles": x.normalized_smiles,
                        "inchikey": x.inchikey, "instrument": "QTOF", "collision_energies": f"['{ce:g}']", "precursor": x.precursor_mz})
    pd.DataFrame(lab).to_csv(dd / "labels.tsv", sep="\t", index=False)
    pd.DataFrame({"name": [l["spec"] for l in lab], "split": d.split.values}).rename(columns={"split": "Fold_0"}).to_csv(dd / "splits/split.tsv", sep="\t", index=False)

    # decoy 表: 式 → [[smiles, inchikey], ...] (pool_v1 の J 以外。J の構造を負例にしない)
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles", "formula", "j_group"])
    pool = pool[pool.j_group.eq(-1) &pool.formula.isin(set(d.molecular_formula))]
    with h5py.File(WORK / "decoys_pool_v1.hdf5", "w") as h5:
        for f, g in pool.groupby("formula"):
            write_str(h5, f, json.dumps([[s, k] for s, k in zip(g.smiles, g.key)]))
    info = {"n": len(d), "split": d.split.value_counts().to_dict(), "ce": d.collision_energy_ev.map(lambda x: x[0]).value_counts().to_dict(),
            "decoy_formulas": int(pool.formula.nunique()), "decoy_structs": int(len(pool)),
            "formulas_with_decoy": round(float(d.molecular_formula.isin(set(pool.formula)).mean()), 3)}
    (WORK / "make_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(info, ensure_ascii=False, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.n, a.seed)
