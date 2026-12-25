#!/usr/bin/env python3
"""PROP-009 #4: 既存の arm を、共通採点 (eval_panels.py) に渡せる候補表 (qid / key / pos / source) として作り直す。

- p003-gate0 (forward 並べ替え): A v2 seed 0・t0 の top-25 を score = z(A) + λ·z(fwd) で並べ替え (λ = 1.0 = PROP-003 の
  記述的 λ、J-alt と J-np)。z と同点処理は scripts/p003_eval.py の Panel と同じ。26 位以下と J-c1 は A のまま
- p004-gate0 (class 1 で library 優先 M1、τ = 0.80): 分子の窓内 lib_max ≥ τ なら lib_max 降順 (同点 pidx 昇順)、
  それ以外は A v2 の順位。seed 0-2・t0。τ は事前固定 grid の中央付近の代表値 (gate0 は不採用。表示用)
出力: data/processed/p009_arms/<arm>/t0/cands_s{seed}.parquet
PROP-006 M2 は p006 runner の候補表 (data/processed/p006/m2_cands) をそのまま使う。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p003_eval import zwin  # noqa: E402

CANDS = ROOT / "data/processed/p005_cands/t0"
OUT = ROOT / "data/processed/p009_arms"
LAM = 1.0
TAU = 0.80
K = 25


def p003_arm():
    base = pd.read_parquet(CANDS / "cands_s0.parquet")
    ct = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    ct = ct[ct["in_rerank"]]
    s = pd.read_parquet(ROOT / "data/processed/p003/sims.parquet")
    s = s[s["variant"] == "main"]
    fwd = {m: {(q, int(p)): v for q, p, v in zip(g["qid"], g["pidx"], g["sim"])} for m, g in s.groupby("model")}
    new_pos = {}
    for qid, g in ct.groupby("qid"):
        g = g.sort_values("a_pos")
        za = zwin(g["a_score"].to_numpy(float))
        zf = np.mean([zwin(np.array([fwd[m].get((qid, int(p)), np.nan) for p in g["pidx"]], float))
                      for m in ("ice", "gl")], 0)
        o = np.lexsort((g["a_pos"].to_numpy(), -(za + LAM * zf)))
        for new, k in zip(g["a_pos"].to_numpy()[np.sort(np.arange(len(g)))], g["key"].to_numpy()[o]):
            new_pos[(qid, k)] = new
    assert new_pos, "並べ替え対象が 0"
    b = base.copy()
    keyq = list(zip(b["qid"], b["key"]))
    upd = np.array([new_pos.get(x, -1) for x in keyq])
    m = upd > 0
    # 並べ替え集合の pos は A の top-25 (1..k) の中で入れ替わるだけ
    assert (b.loc[m, "pos"] <= K).all()
    b.loc[m, "pos"] = upd[m]
    assert not b[b["pos"] > 0].duplicated(["qid", "pos"]).any(), "pos の重複"
    d = OUT / "p003-gate0" / "t0"
    d.mkdir(parents=True, exist_ok=True)
    b.to_parquet(d / "cands_s0.parquet", index=False)
    print("p003", int(m.sum()), "行を並べ替え")


def p004_arm():
    f = pd.read_parquet(ROOT / "data/processed/p002/features_molecule.parquet", columns=["qid", "pidx", "lib_max"])
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key"])
    f["key"] = pool["key"].to_numpy()[f["pidx"].to_numpy()]
    for seed in (0, 1, 2):
        base = pd.read_parquet(CANDS / f"cands_s{seed}.parquet")
        b = base.merge(f[["qid", "key", "lib_max", "pidx"]], on=["qid", "key"], how="left")
        real = b["pos"] > 0
        assert b.loc[real, "lib_max"].notna().all(), "特徴表と候補表の key が合わない"
        wmax = b[real].groupby("qid")["lib_max"].max()
        gate = set(wmax.index[wmax >= TAU])
        g = b[real & b["qid"].isin(gate)].sort_values(["qid", "lib_max", "pidx"], ascending=[True, False, True])
        g["pos"] = g.groupby("qid").cumcount() + 1
        b.loc[g.index, "pos"] = g["pos"]
        out = b[["qid", "key", "pos", "source"]]
        assert not out[out["pos"] > 0].duplicated(["qid", "pos"]).any()
        d = OUT / "p004-gate0-tau080" / "t0"
        d.mkdir(parents=True, exist_ok=True)
        out.to_parquet(d / f"cands_s{seed}.parquet", index=False)
        print("p004 seed", seed, "library 優先の分子", len(gate))


if __name__ == "__main__":
    p003_arm()
    p004_arm()
