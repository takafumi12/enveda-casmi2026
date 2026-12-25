"""PROP-062 2 段目 (G0-1b、E180 を物差しに): 攻めの list の上位 10 本を全部 GLACIER で点付けし直す (1 run)。**.venv_fwd 専用、GPU**。

    CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p062_g01_gl.py

- 対象: p059 の再生の各 panel で、元の gl_out に点のある分子 (= [M+H]+ を持つ、GL の届く分子)
- 候補: 最終 list (`A+p4+q1q2+mf`) の上位 10 本 ∪ 融合 list (`p059_diag.fused_new`、cell 19 の GL の前) の上位 10 本 (noGL19 の記述用)
- 入力の作り = 本番の cell 15 と同じ: `ice_fuse.build_ice_input(te, cands)` → [M+H]+ の spectrum だけ (v29) → `gl_fuse.run_gl`
- 出力: data/processed/p062/g01/<panel>/gl_work/gl_out.json (+ meta)。正解・順位は見ない
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets"
ICE_PKG, GL_PKG = AS / "casmi26-iceberg", AS / "casmi26-glacier"
sys.path.insert(0, str(ICE_PKG))
sys.path.insert(0, str(GL_PKG))
import fuse as ice_fuse  # noqa: E402
import gl_fuse  # noqa: E402

OUT = ROOT / "data/processed/p062/g01"
PANELS = {"mb116": "mb116", "e180_400": "e180_400", "e180_rest1172": "e180_rest1172"}


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "0"), "GPU 0 を避けて CUDA_VISIBLE_DEVICES を明示する"
    meta = {}
    for panel, pdir in PANELS.items():
        t0 = time.time()
        w = ROOT / f"data/processed/p059/local/{panel}/kroot/kaggle/working"
        fin = pd.read_parquet(w / "p059_variants.parquet")
        fin = dict(zip(*fin[fin.variant == "A+p4+q1q2+mf"][["molecule_id", "smiles"]].T.values))
        diag = pd.read_parquet(w / "p059_diag.parquet").set_index("molecule_id")
        gl_old = json.load(open(w / "gl_work/gl_out.json"))
        cands = {}
        for mid, s in fin.items():
            g = gl_old.get(str(mid)) or {}
            if not any(v is not None for v in g.values()):
                continue
            L = [x for x in s.split(";") if x and x != "CCO"][:10]
            F = [x for x in str(diag.at[mid, "fused_new"]).split(";") if x][:10]
            cands[mid] = list(dict.fromkeys(L + F))
        assert len(cands) > 50, f"{panel}: GL の届く分子が少なすぎる ({len(cands)})"
        te = pd.read_parquet(ROOT / f"data/processed/p033/panels/{pdir}/test.parquet")
        items = ice_fuse.build_ice_input(te, cands)
        items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]
        items = [it for it in items if it["spectra"]]
        assert len(items) == len(cands), f"{panel}: [M+H]+ の spectrum が無い分子がある {len(items)}/{len(cands)}"
        wd = OUT / panel / "gl_work"
        wd.mkdir(parents=True, exist_ok=True)
        site = w / "ice_site"
        assert (site / ".ice_site_ok").exists(), f"site が無い: {site}"
        res = gl_fuse.run_gl(str(GL_PKG), items, workdir=str(wd), device="cuda", budget_s=1e6, site=str(site),
                             wheels=str(ICE_PKG / "wheels"), python=sys.executable)
        n_sc = sum(v is not None for d in res.values() for v in d.values())
        n_c = sum(len(it["cands"]) for it in items)
        assert n_sc > 0.95 * n_c, f"{panel}: 点の付いた候補が少ない {n_sc}/{n_c}"
        meta[panel] = dict(n_mol=len(items), n_cand=n_c, n_scored=n_sc, seconds=round(time.time() - t0, 1))
        print(panel, meta[panel], flush=True)
    json.dump(meta, open(OUT / "gl_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
