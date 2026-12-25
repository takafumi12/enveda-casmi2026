#!/usr/bin/env python3
"""PROP-039: 学習済みの D (scripts/p038_head.py の d1 の .pt) で別の query 表 (rs101・rs102 の抽出) の logits を出す。

Head の形・入力 (spec100 + adduct・装置・CE) は p038_head.py と同じ。.pt の head / backbone を strict に読み込む。
p002 の query_spectra でも回せ、p038_head.py が書いた logits と一致することを --check で確かめる (配線の対照)。
出力: data/processed/p038/logits_<name>_<qtag>.npy (float16 [len(query_spectra), 6930]、D を付けない行は NaN)

  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p039_infer.py \
      --name d1_s0_e2 --qdir data/processed/p005_rs101 --qtag rs101
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.channels.pubfp import ADDUCTS, N_BITS_PUB  # noqa: E402

P = ROOT / "data/processed/p038"
N_AD, N_INS = len(ADDUCTS), 5


def main():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from casmi import dreams as dm

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--qdir", required=True)
    ap.add_argument("--qtag", required=True)
    ap.add_argument("--check", default="", help="比べる既存の logits (同じ qdir で p038_head.py が書いたもの)")
    a = ap.parse_args()
    dev = "cuda"

    class Head(nn.Module):  # p038_head.py と同じ形
        def __init__(self):
            super().__init__()
            din = dm.D_MODEL + N_AD + N_INS + 1
            self.norm = nn.LayerNorm(din)
            self.mlp = nn.Sequential(nn.Linear(din, 2048), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2048, 2048), nn.ReLU(),
                                     nn.Dropout(0.1), nn.Linear(2048, N_BITS_PUB))

        def forward(self, h, ad, ins, ce):
            m = torch.cat([h.float(), F.one_hot(ad, N_AD).float(), F.one_hot(ins, N_INS).float(), (ce / 100.0).unsqueeze(-1)], -1)
            return self.mlp(self.norm(m))

    ck = torch.load(P / "head" / f"{a.name}.pt", map_location="cpu", weights_only=False)
    head = Head()
    head.load_state_dict(ck["head"], strict=True)
    bb = dm.load_ssl(str(ROOT / "data/external/dreams/hf/ssl_model.ckpt"))
    bb.load_state_dict(ck["backbone"], strict=True)
    head, bb = head.to(dev).eval(), bb.to(dev).eval()

    row2idx = np.load(P / "row2idx.npy")
    X = np.load(P / "spec100.npy", mmap_mode="r")
    pp = np.load(ROOT / "data/processed/p008/pp_pub.npz")
    ad, ins, ce = pp["ad"].astype(np.int64), pp["ins"].astype(np.int64), pp["ce"]
    qs = pd.read_parquet(Path(a.qdir) / "query_spectra.parquet")
    rows = qs["row"].to_numpy()
    qi = row2idx[rows]
    ok = np.nonzero(qi >= 0)[0]
    assert len(ok) > 0.5 * len(qs), "D を付けられる行が少なすぎる"
    L = np.full((len(qs), N_BITS_PUB), np.nan, np.float16)

    def T(x, dt=None):
        t = torch.as_tensor(np.asarray(x), device=dev)
        return t if dt is None else t.to(dt)

    with torch.no_grad():
        for s in range(0, len(ok), 512):
            k = ok[s:s + 512]
            rr = rows[k]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = bb(T(X[qi[k]]))[:, 0]
                z = head(h, T(ad[rr], torch.long), T(ins[rr], torch.long), T(ce[rr], torch.float32))
            L[k] = z.float().cpu().numpy().astype(np.float16)
    Lf = L[ok].astype(np.float32)
    assert np.isfinite(Lf).all() and np.abs(Lf).sum() > 0
    if a.check:
        ref = np.load(a.check, mmap_mode="r")
        assert ref.shape == L.shape
        d = np.abs(ref[ok].astype(np.float32) - Lf)
        print(f"check vs {a.check}: 最大差 {d.max():.4f} 平均 {d.mean():.5f} (bf16 の非決定性の範囲か)", flush=True)
        assert np.array_equal(np.isnan(ref[:, 0]), np.isnan(L[:, 0])) and d.mean() < 0.05
    out = P / f"logits_{a.name}_{a.qtag}.npy"
    np.save(out, L)
    print(f"DONE {out} rows {len(qs):,} with D {len(ok):,}", flush=True)


if __name__ == "__main__":
    main()
