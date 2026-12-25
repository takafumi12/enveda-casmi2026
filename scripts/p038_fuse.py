#!/usr/bin/env python3
"""PROP-038: 融合 arm の logits (query_spectra の行順、float16) を作る。重みは事前に固定 (等重み、§2.2)。

D の行が NaN (負イオン・precursor > 1000・peak なし) の spectrum は F の行をそのまま使う (差 0)。
  F       = F100×2 (logits_all_avg、s7・s17 の logits 平均であることを assert)
  Fs7D    = 0.5·(F_s7 + D)            … 主 (2 本どうし)
  FD      = 0.5·(F + D)               … 副 (提出の形)
  Fp      = logit(0.5·(σ(F_s7) + σ(F_s17)))   / Fs7Dp = logit(0.5·(σ(F_s7) + σ(D)))   … 副 (確率の平均)
  Dalone  = D、D の無い行は 0 (候補間で定数 = 情報なし)
出力: data/processed/p038/arms/<arm>_<tag>.npy (F・Fp は tag なし)

  scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p038_fuse.py --d data/processed/p038/logits_d0_s0.npy --tag d0s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
F100 = ROOT / "data/processed/p020/f100"
OUT = ROOT / "data/processed/p038/arms"


def sig(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s7 = np.load(F100 / "logits_all_s7.npy").astype(np.float32)
    s17 = np.load(F100 / "logits_all_s17.npy").astype(np.float32)
    F = np.load(F100 / "logits_all_avg.npy").astype(np.float32)
    assert (np.abs(F - (s7 + s17) / 2) <= 1e-3 * np.abs(F) + 2e-2).all(), "logits_all_avg が s7・s17 の平均でない (fp16 の丸めを超える差)"
    D = np.load(a.d).astype(np.float32)
    assert D.shape == F.shape
    has = np.isfinite(D).all(1)
    assert has.any() and (np.isnan(D[~has]).all()), "D の行が一部だけ NaN"
    st = {"d": a.d, "n_rows": int(len(D)), "rows_with_d": int(has.sum()), "rows_without_d": int((~has).sum())}
    arms = {}
    if not (OUT / "F.npy").exists():
        arms["F"] = F
        arms["Fp"] = logit(0.5 * (sig(s7) + sig(s17)))
    x = F.copy(); x[has] = 0.5 * (s7[has] + D[has]); arms[f"Fs7D_{a.tag}"] = x
    x = F.copy(); x[has] = 0.5 * (F[has] + D[has]); arms[f"FD_{a.tag}"] = x
    x = logit(0.5 * (sig(s7) + sig(s17))); x[has] = logit(0.5 * (sig(s7[has]) + sig(D[has]))); arms[f"Fs7Dp_{a.tag}"] = x
    x = np.zeros_like(F); x[has] = D[has]; arms[f"Dalone_{a.tag}"] = x
    for k, v in arms.items():
        assert np.isfinite(v).all()
        np.save(OUT / f"{k}.npy", v.astype(np.float16))
    st["arms"] = list(arms)
    json.dump(st, open(OUT / f"fuse_{a.tag}.json", "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
