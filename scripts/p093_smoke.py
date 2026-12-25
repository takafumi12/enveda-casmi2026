"""PROP-093: 提出物そのもの (data/processed/kaggle_push/casmi26-p093-src/casmi26-p093.ipynb) の engine 2 のセルを手元で exec する smoke。

置き換えるのは '/kaggle/working' → 作業 dir、'/kaggle/input' → 入力 dir (engine 2 の資産 + PCL + BIO + p093 の資産のリンク)、
'workers=os.cpu_count()' → affinity のコア数 (run_limited の上限を守る、Kaggle の NB では置き換えない) だけ。
  --panel visible --commit : 可視 12 分子で commit の分岐 (IS_RERUN False) → セル末尾の assert (B2・C9) が通るか
  --panel e180_400         : hidden の分岐 (IS_RERUN True) → eng_lists が手元の engine (p093_e2 --mode live の出力) と全分子一致 (提出物 = 手元の検査)
  --fault                  : p093 の資産を壊した dir (mixer.txt を空に) で exec → 例外で止まること (黙って本線に戻らない、B2 の故障注入)
出力: data/processed/p093/smoke/<name>/、experiments/evidence/p093-smoke/<name>.json
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \\
           scripts/p093_smoke.py --panel visible --commit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
NB = os.path.join(DATA, "processed/kaggle_push/casmi26-p093-src/casmi26-p093.ipynb")
EV = os.path.join(ROOT, "experiments/evidence/p093-smoke")
PANELS = {"visible": (os.path.join(DATA, "processed/p086/visible_comp"), os.path.join(DATA, "processed/p033/local/commit12")),
          "e180_400": (os.path.join(DATA, "processed/p033/panels/e180_400"), os.path.join(DATA, "processed/p042/local/e180_400_ref"))}


def main(panel: str, commit: bool, fault: bool) -> dict:
    name = f"{panel}_{'commit' if commit else 'hidden'}" + ("_fault" if fault else "")
    work = os.path.join(DATA, "processed/p093/smoke", name)
    if os.path.exists(work):
        shutil.rmtree(work)
    kw, inp = os.path.join(work, "kaggle_working"), os.path.join(work, "kaggle_input")
    os.makedirs(kw); os.makedirs(inp)
    # 入力: p093_e2 (live) が張った engine 2 の資産のリンク (実体のパス) をそのまま張り、p093 の資産を足す
    src_inp = os.path.join(DATA, "processed/p093/e2/live/e2k25/e180_400/kroot/input")
    assert os.path.isdir(src_inp), f"先に p093_e2 --mode live を回す: {src_inp}"
    for d in os.listdir(src_inp):
        os.symlink(str(Path(os.path.join(src_inp, d)).resolve()), os.path.join(inp, d))
    adir = os.path.join(DATA, "processed/p093/assets")
    if fault:
        bad = os.path.join(work, "assets_fault")
        shutil.copytree(adir, bad, symlinks=False, ignore=shutil.ignore_patterns("ref_emb.npz", "ms2ds"))
        os.symlink(os.path.join(adir, "ref_emb.npz"), os.path.join(bad, "ref_emb.npz"))
        os.symlink(os.path.join(adir, "ms2ds"), os.path.join(bad, "ms2ds"))
        open(os.path.join(bad, "mixer.txt"), "w").write("")
        adir = bad
    os.symlink(adir, os.path.join(inp, "casmi26-ms2ds"))
    nb = json.load(open(NB))
    cell = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"
            and "".join(c["source"]).startswith("# Our engine (two-ranker + BIO + AFIX) in a subprocess")]
    assert len(cell) == 1
    ncpu = len(os.sched_getaffinity(0))
    s = cell[0]
    assert s.count("workers=os.cpu_count()") >= 1
    s = s.replace("/kaggle/working", kw).replace("/kaggle/input", inp).replace("workers=os.cpu_count()", f"workers={ncpu}")
    comp, pcw = PANELS[panel]
    pc = json.load(open(os.path.join(pcw, "kroot/kaggle/working/pc_lists.json")))
    g = dict(os=os, sys=sys, json=json, time=time, subprocess=subprocess, glob=glob, COMP=comp, IS_RERUN=not commit, PC=pc,
             __name__="__smoke__")
    t0 = time.time()
    err = None
    try:
        exec(compile(s, "engine_cell", "exec"), g)
    except Exception as e:     # noqa: BLE001 — 故障注入では例外が期待どおり
        err = repr(e)[:500]
    out = dict(name=name, secs=round(time.time() - t0), error=err, p93=g.get("P93_LOG"), n_lists=len(g.get("ENG") or {}))
    if fault:
        out["ok"] = err is not None
    else:
        out["ok"] = err is None and bool((g.get("P93_LOG") or {}).get("loaded"))
        if panel == "e180_400" and out["ok"]:
            ref = json.load(open(os.path.join(DATA, "processed/p093/e2/live/e2k25/e180_400/eng_lists.json")))
            eng = g["ENG"]
            bad = [m for m in ref if eng.get(m) != ref[m]]
            out.update(vs_local_live=dict(n=len(eng), n_ref=len(ref), mismatch=len(bad), ex=bad[:5]))
            out["ok"] = not bad and len(eng) == len(ref)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, f"{name}.json"), "w"), indent=1, ensure_ascii=False)
    print("[p093 smoke]", json.dumps(out, ensure_ascii=False), flush=True)
    assert out["ok"], out
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=sorted(PANELS), required=True)
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--fault", action="store_true")
    a = ap.parse_args()
    main(a.panel, a.commit, a.fault)
