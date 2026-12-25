#!/usr/bin/env python3
"""PROP-055 R1 の組 (R): R1 (PubChem 専用 ranker) を基準 / A-pos の学習表で seed 0-9 学習し、J の基準 / A-pos の表で採点する。

設定は p017_r1.train_ranker と同じ (lambdarank・葉 7・木 100・単調制約・決定的、16 スレッド)、学習行 = 表の r2 <= 50。
model の族: old = 基準の表 (data/processed/p055/r1data/base/train_pc = p017/data/train_pc、R0 (g) で確認済み)。
  seed 0-4 は data/processed/p017/ranker/r1_m50_s* と model の文字列が同一 (R0 (a))
  new = A-pos の表 (data/processed/p055/r1data/apos/train_pc)
出力: data/processed/p055/r1/models/{old,new}_s*.txt、data/processed/p055/r1/scores/<族>_s<seed>_<z>_<jt>.npy (表の r2 <= 50 の行の順)、
  experiments/evidence/p055-r0/r1.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_r1.py
"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p017_feat import pc_features  # noqa: E402
from p017_r1 import train_ranker  # noqa: E402

P = ROOT / "data/processed"
W = P / "p055"
OUT = W / "r1"
EV = ROOT / "experiments/evidence/p055-r0"
M = 50
JT = ["jt0", "jt101", "jt102"]


def main():
    threads = int(os.environ.get("CASMI_MAX_WORKERS", 16))
    assert threads == 16, "r1_m50 は 16 スレッドで学習 (決定的な一致の条件)"
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    feats = json.load(open(ROOT / "experiments/evidence/p017-g0/features.json"))["frozen"]["pc"]
    rep = {"features": feats}
    tabs = {}
    for fam, rule in (("old", "base"), ("new", "apos")):
        tr = pc_features(pd.read_parquet(W / f"r1data/{rule}/train_pc.parquet"))
        tr = tr[tr["r2"] <= M]
        assert tr["is_truth"].any()
        tabs[fam] = tr
        rep[f"train_{fam}"] = {"n_mol": int(tr["qid"].nunique()), "n_rows": len(tr),
                               "n_mol_truth": int(tr.groupby("qid")["is_truth"].any().sum())}
    jt = {(z, j): pc_features(pd.read_parquet(W / f"r1data/{z}/{j}_pc.parquet")) for z in ("base", "apos") for j in JT}
    jt = {k: v[v["r2"] <= M].reset_index(drop=True) for k, v in jt.items()}
    for k, v in jt.items():
        v[["qid", "key", "r2"]].to_parquet(OUT / "scores" / f"keys_{k[0]}_{k[1]}.parquet", index=False)
    rep["models"] = {}
    for fam in ("old", "new"):
        for s in range(10):
            bst = train_ranker(tabs[fam], feats, s, threads)
            path = OUT / "models" / f"{fam}_s{s}.txt"
            bst.save_model(str(path))
            info = {"trees": bst.num_trees()}
            if fam == "old" and s < 5:
                info["identical_to_r1_m50"] = path.read_text() == (P / f"p017/ranker/r1_m50_s{s}.txt").read_text()
                assert info["identical_to_r1_m50"], f"R0 (a) 不通過: R1 old seed {s} が r1_m50 と違う"
            for (z, j), v in jt.items():
                sc = bst.predict(v[feats].to_numpy(np.float32), num_threads=4)
                assert np.isfinite(sc).all() and np.std(sc) > 0
                np.save(OUT / "scores" / f"{fam}_s{s}_{z}_{j}.npy", sc)
            rep["models"][f"{fam}_s{s}"] = info
            print(fam, s, json.dumps(info), flush=True)
    json.dump(rep, open(EV / "r1.json", "w"), ensure_ascii=False, indent=1, default=int)
    print("DONE p055_r1", json.dumps({k: v for k, v in rep.items() if k.startswith("train")}), flush=True)


if __name__ == "__main__":
    main()
