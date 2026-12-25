#!/usr/bin/env python3
"""PROP-035 段 1: 公開 engine 2 の資産 5 個を private Dataset `casmi26-p035-e2-assets` の形に組む (hard link)。

中身は PROP-026 で sha256 を固定した p026 資産のうち E2 が開くものだけ (prvsiyan CC0・CC BY・ChEBI/LM (host 可)・megayak CC0)。
元の Dataset 名のサブディレクトリのまま置く (eng_runner は パスに 'casmi26-fp-models-v2' を含む fp_*.pt だけを使う — レビュー B4)。
Ahmed の資産は入れない。manifest.json に sha256 を書き、NB はこの値で照合する。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p035_build_e2_assets.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p035_e2  # noqa: E402

OUT = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p035-e2-assets")
SLUG = "casmi26-p035-e2-assets"
LICENSES = {"casmi26-fp-models-v2": "prvsiyan/casmi26-fp-models-v2 (CC0-1.0)",
            "casmi26-ranker-features": "prvsiyan/casmi26-ranker-features (CC0-1.0)",
            "casmi26-simulated-ranker-rows": "megayak/casmi26-simulated-ranker-rows v4 (CC0-1.0)",
            "coconut-casmi26-candidates": "prvsiyan/coconut-casmi26-candidates (CC BY 4.0、上流 COCONUT CC0)",
            "chebi-lipidmaps-casmi26": "prvsiyan/chebi-lipidmaps-casmi26 (CC-BY-NC-SA-4.0、host 可 discussion 745841)"}


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    want = p035_e2.asset_sha256()
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for rel, s in sorted(want.items()):
        src = os.path.join(p035_e2.P026_ASSETS, rel)
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.link(src, dst)
        assert sha(dst) == s, f"sha256 不一致 {rel}"
    man = {"prop": "PROP-035", "what": "公開 engine 2 (b421 cell 6 の ENG_FILES) が開く資産だけ。Ahmed の資産なし",
           "sources": LICENSES, "sha256": want}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    json.dump({"title": SLUG, "id": f"kanekotakafumi/{SLUG}", "licenses": [{"name": "other"}]},
              open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=1)
    print(OUT, len(want), "files", sum(os.path.getsize(os.path.join(OUT, r)) for r in want) / 1e6, "MB")


if __name__ == "__main__":
    main()
