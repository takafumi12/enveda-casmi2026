"""PROP-082 作り直し b: 足す timsTOF の分子の (正解, decoy) の対の特徴。**.venv_fwd** (gl_runner の kernel)。
特徴は scripts/p082_feat.py (p081_feat.pair_feats と値が一致することを確認済み) で、列・形は p081 の feat/train.parquet と同じ。
候補の B0 が runner の gl_out と一致 (|差| ≤ 1e-9) を assert、対 0 本・全部 0 の列は assert。
出力: data/processed/p082b/feat/tims.parquet
実行: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p082b_feat.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p082_feat as FT  # noqa: E402

P = ROOT / "data/processed/p082b"
_G = {}


def _init(store):
    import p081_feat as F81
    from p075_diag import R
    _G.update(K=FT.Kernels(R), cache=F81.load_pred(store))


def _work(job):
    mid, item, gl = job
    K, cache = _G["K"], _G["cache"]
    cov = FT.covered(K, item)
    assert cov, f"{mid}: [M+H]+ が無い"
    t = item["cands"][0]
    mc, cs = {}, {}
    for c in dict.fromkeys(item["cands"]):
        cs[c] = FT.cand_spec(K, cov, cache, c, mc)
        b0, ref = FT.b0_of(cs[c]), gl.get(c)
        if ref is None:
            assert not np.isfinite(b0), f"{mid}: gl_out が None の候補に点"
        else:
            assert abs(b0 - ref) <= 1e-9, f"{mid}: B0 {b0} と gl_out {ref} がずれる"
    out = []
    for b in item["cands"][1:]:
        if b == t:
            continue
        f = FT.pair_vec(K, cov, cs[t], cs[b])
        if f is None:
            continue
        f.update({"ctx": "train", "mid": mid, "a": t, "b": b, "B0a": FT.b0_of(cs[t]), "B0b": FT.b0_of(cs[b])})
        out.append(f)
    return out


def main():
    mols = pd.read_parquet(P / "mols.parquet").set_index("mid")
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    rows = []
    for s in range(3):
        d = P / f"pred/tims_{s}"
        assert (d / "done.json").exists(), f"予測の保存物が無い {d}"
        gl = json.load(open(d / "gl_out.json"))
        items = json.load(open(P / f"items/tims_{s}.json"))
        jobs = []
        for it in items:
            assert it["cands"][0] == mols.smiles[it["mid"]], f"{it['mid']}: 先頭が正解でない"
            jobs.append((it["mid"], it, gl[it["mid"]]))
        with ProcessPoolExecutor(nw, initializer=_init, initargs=(str(d),)) as ex:
            for r in ex.map(_work, jobs, chunksize=8):
                rows += r
        print("tims", s, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["layer"] = "tims"
    assert len(df), "対が 0 本"
    for c in FT.COLS:
        if c == "s_instr":                                          # timsTOF は gl_runner の装置 token で QTOF (= 0) → 全部 0 が正しい
            assert (df[c] == 0).all(), "timsTOF なのに装置 token が Orbitrap の行がある"
            continue
        assert df[c].abs().sum() > 0, f"特徴 {c} が全部 0"
    (P / "feat").mkdir(parents=True, exist_ok=True)
    df.to_parquet(P / "feat/tims.parquet", index=False)
    print({"rows": len(df), "mols": int(df.mid.nunique())})


if __name__ == "__main__":
    main()
