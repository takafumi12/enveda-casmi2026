#!/usr/bin/env python3
"""PROP-035 段 2 (案 A): 公式 GLACIER を Kaggle で動かすための private Dataset `casmi26-p035-fwd` を組む (hard link、既存は消さず新規 dir のみ)。

Kaggle image 37c64f は torch 2.10+cu128 で dgl が無い (CPU probe、experiments/evidence/p035-s2/probe/)。手元の公式経路 (.venv_fwd:
torch 2.6.0+cu124・dgl 2.5.0・LinSATNet・rdkit 2025.3.6・pytorch-lightning 2.6.6) の site-packages をそのまま同梱し、GLACIER の
subprocess だけ PYTHONPATH をそこに向ける。中身:
  site/         .venv_fwd の site-packages (*.pth・__pycache__・ms_pred の editable 登録は除く)
  ms_pred_src/  ms-pred commit 708148c の src (MIT、LICENSE つき)
  ckpt/glacier_best.ckpt  公式 GLACIER (MassSpecGym) の ckpt (p003-ckpt-verify で全テンソル一致を確認済みの版)
Ahmed の資産 (casmi26-glacier・casmi26-iceberg の runner・shim・wheel) は含まない。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p035_build_fwd_assets.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p035-fwd")
SLUG = "casmi26-p035-fwd"
SRC = {"site": os.path.join(ROOT, ".venv_fwd/lib/python3.12/site-packages"),
       "ms_pred_src": os.path.join(ROOT, "data/external/ms-pred/src")}
CKPT = os.path.join(ROOT, "data/external/ms-pred-ckpt/glacier/best.ckpt")


def skip(rel: str) -> bool:
    parts = rel.split(os.sep)
    return ("__pycache__" in parts or rel.endswith(".pth") or parts[0].startswith("ms_pred-") or parts[0] == "_virtualenv.py")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    assert not os.path.exists(OUT), f"既に有る (消してから): {OUT}"
    n = size = 0
    for name, src in SRC.items():
        for d, _dirs, files in os.walk(src):
            for f in files:
                p = os.path.join(d, f)
                rel = os.path.relpath(p, src)
                if skip(rel) or os.path.islink(p):
                    continue
                dst = os.path.join(OUT, name, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.link(p, dst)
                n += 1
                size += os.path.getsize(p)
    os.link(os.path.join(ROOT, "data/external/ms-pred/LICENSE"), os.path.join(OUT, "ms_pred_src", "LICENSE"))
    os.makedirs(os.path.join(OUT, "ckpt"), exist_ok=True)
    os.link(CKPT, os.path.join(OUT, "ckpt", "glacier_best.ckpt"))
    vers = sorted(x for x in os.listdir(os.path.join(OUT, "site")) if x.endswith(".dist-info"))
    man = {"prop": "PROP-035", "what": "公式 GLACIER 用の subprocess site (torch 2.6+cu124・dgl 2.5.0・rdkit 2025.3.6 ほか) + ms-pred 708148c src + 公式 ckpt",
           "files": n, "bytes": size, "dist_info": vers,
           "sha256": {"ckpt/glacier_best.ckpt": sha(os.path.join(OUT, "ckpt", "glacier_best.ckpt")),
                      "ms_pred_src/ms_pred/glacier/joint_model.py": sha(os.path.join(OUT, "ms_pred_src/ms_pred/glacier/joint_model.py"))},
           "licenses": "torch BSD-3 / nvidia-* (PyPI、NVIDIA EULA = 要確認) / dgl Apache-2.0 / triton MIT / LinSATNet MIT / rdkit BSD-3 / pytorch-lightning Apache-2.0 / ms-pred MIT"}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    json.dump({"title": SLUG, "id": f"kanekotakafumi/{SLUG}", "licenses": [{"name": "other"}]},
              open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=1)
    print(OUT, n, "files", round(size / 1e9, 2), "GB", file=sys.stderr)


if __name__ == "__main__":
    main()
