"""PROP-067 (N8): 外部 panel (E180 の 2 つ・MB116) の正解と、FT の学習集合全体 (E ∪ O ∪ Na ∪ MSG の train/val) の構造との
ECFP4 2048 の最大 Tanimoto。E180 の補助の読みは maxsim_train < 0.7 (兄弟なし) の層で。.venv で動かす。

出力: experiments/evidence/p067-data/e180_sib.parquet (molecule_id, panel, maxsim_train, in_train_struct)
実行: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p067_sib.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p067_data import _fp, _init, _maxsim_w, WORKERS  # noqa: E402
from multiprocessing import Pool  # noqa: E402


def main():
    sel = pd.read_parquet(ROOT / "data/processed/p067/sel.parquet", columns=["group_id", "metric_key"])
    groups = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "normalized_smiles"])
    smi = groups[groups.group_id.isin(set(sel.group_id))].drop_duplicates("group_id").normalized_smiles.tolist()
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["smiles", "key", "fold"])
    msg = msg[msg.fold.isin(["train", "val"])].drop_duplicates("key")
    smi += msg.smiles.tolist()
    keys = set(sel.metric_key.dropna()) | set(msg.key.dropna())
    q = []
    for p in ("e180_400", "e180_rest1172", "mb116"):
        t = pd.read_parquet(ROOT / "data/processed/p033/panels" / p / "truth.parquet")
        q.append(t.assign(panel=p)[["molecule_id", "panel", "smiles", "key"]])
    q = pd.concat(q, ignore_index=True)
    with Pool(WORKERS) as P:
        lib = [f for f in P.map(_fp, smi, chunksize=500) if f is not None]
        qf = P.map(_fp, q.smiles.tolist(), chunksize=50)
    with Pool(WORKERS, initializer=_init, initargs=(lib,)) as P:
        q["maxsim_train"] = P.map(_maxsim_w, qf, chunksize=10)
    q["in_train_struct"] = q.key.isin(keys)
    out = ROOT / "experiments/evidence/p067-data/e180_sib.parquet"
    q.drop(columns=["smiles"]).to_parquet(out, index=False)
    s = {p: {"n": int(len(g)), "sib_ge07": round(float((g.maxsim_train >= 0.7).mean()), 3), "in_train": int(g.in_train_struct.sum())}
         for p, g in q.groupby("panel")}
    (out.parent / "e180_sib.json").write_text(json.dumps({"lib_structs": len(lib), **s}, indent=1))
    print(s)


if __name__ == "__main__":
    main()
