#!/usr/bin/env python3
"""PROP-039: 受け手 C2 (PROP-035) + D (DreaMS の dfp_* 特徴、ranker X) の提出 NB と push 用 dir を作る。

元 = notebooks/submit_p039_base.ipynb (`scripts/p002_make_nb.py --variant p039c2`、資産 casmi26-p039 = p035 の資産で ranker を X に、
D の重みを足したもの)。p035_make_nb.py と同じ順で GPU ガード・E2・融合のセルを入れ、さらに:
  - 推論の前: `_kw` に dreams_head (資産の dreams_head.pt) を足す (manifest に無ければ止める)
  - 推論の後: D の検査 (D を付けた spectrum ≥ 0.6 × 正イオン・precursor ≤ 1000 の spectrum 数 / dfp_* の付いた分子の割合 / NaN 無し)
usage: .venv/bin/python scripts/p039_make_nb.py --mode {c1,c2} --slug casmi26-p039-c2d-src
  c2 = 資産 casmi26-p039 (自前 engine の ranker X)。c1 = 資産 casmi26-p039c1 (R1 に D の特徴、自前 engine の ranker は A のまま、
  元 = notebooks/submit_p039c1_base.ipynb)。c2 の出力は c1 を足す前と同じバイト列 (smoke 済みの NB を変えない)
出力: data/processed/kaggle_push/<slug>/{<slug>.ipynb, kernel-metadata.json}
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p032_guard  # noqa: E402
import p035_e2  # noqa: E402
import p035_make_nb as m35  # noqa: E402

BASES = {"c2": os.path.join(ROOT, "notebooks/submit_p039_base.ipynb"), "c1": os.path.join(ROOT, "notebooks/submit_p039c1_base.ipynb")}
DATASETS = {m: [f"kanekotakafumi/casmi26-{d}-assets", "kanekotakafumi/casmi26-p035-e2-assets",
                "kanekotakafumi/casmi26-pubchem-idx", "kanekotakafumi/rdkit-2026-3-3-wheel-casmi26"]
            for m, d in (("c2", "p039"), ("c1", "p039c1"))}

CELL_D = '''# [PROP-039] D (fine-tune 済み DreaMS + FP head) の dfp_* 特徴を自前 engine の ranker (X) に渡す
assert assets.get("dreams_head") is not None and os.path.exists(assets["dreams_head"]), "資産に D の重み (dreams_head) が無い"
_cols0 = open(assets["ranker"][0]).read()
assert "dfp_ll_mean" in _cols0, "ranker が X (dfp_* を含む) ではない"
_kw = dict(_kw, dreams_head=str(assets["dreams_head"]))
print("DREAMS", assets["dreams_head"])
'''

CELL_DCHECK = '''# [PROP-039] D の検査 (hidden の rerun のログは見られないので、外れたら止める)
_elig = int(((test["ionization_mode"] == "positive") & (test["precursor_mz"] <= 1000)).sum())
STATS["dreams"] = {k: st.get(k) for k in ("dreams_rows", "dreams_rows_pos", "dreams_rows_total", "dfp_molecules", "dfp_scored_molecules")}
STATS["dreams"]["eligible_rows"] = _elig
print("DREAMS_STATS", STATS["dreams"], flush=True)
assert st.get("dreams_rows", 0) >= 0.6 * _elig, f"D を付けた spectrum が少なすぎる: {st.get('dreams_rows')}/{_elig}"
assert st.get("dfp_scored_molecules", 0) == sub["molecule_id"].nunique(), "dfp を計算しなかった分子がある"
assert st.get("dfp_molecules", 0) >= 0.5 * st.get("dfp_scored_molecules", 1), "dfp の付いた分子が半分未満"
'''

CELL_D_C1 = '''# [PROP-039] D (fine-tune 済み DreaMS + FP head) の d2 特徴を R1 (PubChem 専用 ranker) に渡す (受け手 C1、自前 engine の ranker は A のまま)
assert assets.get("dreams_head") is not None and os.path.exists(assets["dreams_head"]), "資産に D の重み (dreams_head) が無い"
assert "d2_pct" in assets["pubchem"]["features"], "R1 の特徴に D (d2_pct) が無い"
_kw = dict(_kw, dreams_head=str(assets["dreams_head"]))
print("DREAMS", assets["dreams_head"])
'''

CELL_DCHECK_C1 = CELL_DCHECK + '''STATS["dreams"]["r1_d2_molecules"] = st.get("r1_d2_molecules", 0)
assert st.get("r1_d2_molecules", 0) >= 0.5 * st.get("pubchem_ranked_molecules", 1), "R1 で D の特徴が付いた分子が半分未満"
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="c2", choices=["c1", "c2"])
    ap.add_argument("--slug", required=True)
    a = ap.parse_args()
    mode = a.mode
    nb = json.load(open(BASES[mode]))
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    assert "rdkit" in src[2] and "a_infer.predict" in src[7] and "PROP-016 配線の検査" in src[8] and "submission.csv" in src[9], \
        "元 NB のセル並びが想定と違う"
    srcs = p035_e2.sources()
    blob = base64.b64encode(zlib.compress(json.dumps(srcs).encode(), 9)).decode()
    ref = {m: v["keys"] for m, v in json.load(open(m35.P026_ENG)).items()}
    refb = base64.b64encode(zlib.compress(json.dumps(ref).encode(), 9)).decode()
    asha = json.load(open(os.path.join(m35.E2_ASSETS, "manifest.json")))["sha256"]
    assert asha == p035_e2.asset_sha256()
    e2 = (m35.CELL_E2.replace("__MODE__", mode).replace("__SRC__", blob)
          .replace("__SRC_SHA__", json.dumps({k: hashlib.sha256(v.encode()).hexdigest() for k, v in srcs.items()}, indent=1))
          .replace("__ASSET_SHA__", json.dumps(asha, indent=1)).replace("__VISIBLE_SIG__", m35.VISIBLE_SIG).replace("__REF__", refb))
    md = dict(cells[0])
    md["source"] = ("".join(cells[0]["source"]) + f"\n**この版: {mode.upper()} + D** (`{a.slug}`)\n").splitlines(True)
    c = m35.code
    new = [md, c(p032_guard.GUARD_CELL), cells[1], cells[2], c(e2), cells[3], cells[4], cells[5], cells[6],
           c(m35.CELL_MODE), c(CELL_D if mode == "c2" else CELL_D_C1), cells[7], cells[8], c(m35.CELL_CHECK),
           c(CELL_DCHECK if mode == "c2" else CELL_DCHECK_C1), cells[9]]
    for x in new:
        if x["cell_type"] == "code":
            x["outputs"], x["execution_count"] = [], None
    nb["cells"] = new
    nb.get("metadata", {}).pop("language_info", None)
    out = os.path.join(ROOT, "data/processed/kaggle_push", a.slug)
    os.makedirs(out, exist_ok=True)
    json.dump(nb, open(os.path.join(out, f"{a.slug}.ipynb"), "w"), ensure_ascii=False, indent=1)
    md_ = {"id": f"kanekotakafumi/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
           "keywords": [], "dataset_sources": DATASETS[mode], "kernel_sources": [],
           "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"], "model_sources": [], "docker_image": m35.IMAGE}
    json.dump(md_, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
    print(out, len(new), "cells")


if __name__ == "__main__":
    main()
