#!/usr/bin/env python3
"""PROP-038: ssl_model (凍結) の precursor token 出力 1024 次元を spec100.npy の全行に付ける (bf16、identity の cos ≥ 0.9999)。

出力: data/processed/p038/emb_ssl.npy (float16 [n_ok, 1024]、spec100 と同じ行順) / emb_ssl.json
  CUDA_VISIBLE_DEVICES=2 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p038_embed.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi import dreams as dm  # noqa: E402

P = ROOT / "data/processed/p038"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()
    spec = np.load(P / "spec100.npy", mmap_mode="r")
    n = a.limit or len(spec)
    model = dm.load_ssl(str(ROOT / "data/external/dreams/hf/ssl_model.ckpt")).to("cuda").eval()
    out = np.lib.format.open_memmap(P / ("emb_ssl.npy" if not a.limit else "emb_ssl_test.npy"), mode="w+",
                                    dtype=np.float16, shape=(n, dm.D_MODEL))
    t0 = time.time()
    CH = 65536
    for s in range(0, n, CH):
        e = min(n, s + CH)
        out[s:e] = dm.embed(model, np.asarray(spec[s:e]), bs=a.bs)
        el = time.time() - t0
        print(f"{e:,}/{n:,} {e / el:.0f} spec/s", flush=True)
    out.flush()
    nrm = np.linalg.norm(np.asarray(out[:: max(1, n // 20000)], np.float32), axis=1)
    assert np.isfinite(nrm).all() and (nrm > 0).all(), "埋め込みに 0 / 非有限"
    st = {"n": int(n), "sec": round(time.time() - t0), "norm_median": float(np.median(nrm))}
    json.dump(st, open(P / ("emb_ssl.json" if not a.limit else "emb_ssl_test.json"), "w"), indent=1)
    print(json.dumps(st), "DONE p038 embed", flush=True)


if __name__ == "__main__":
    main()
