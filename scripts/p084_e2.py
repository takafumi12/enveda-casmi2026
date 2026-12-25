"""PROP-084 ④: 本線 p071 の engine 2 (新 BIO = sergiomalv) に PubChemLite の 17 行 (ahmed v14 の逐語) を足した版を手元の panel で回す。

- engine 2 のソース = b421 cell 6 (p035_e2.sources、sha256 固定) の casmi_engine.py を ahmed v14 の casmi_engine.py に替えたもの。
  v14 の casmi_engine.py = 本線の casmi_engine.py + 17 行 (それ以外一致) を assert (p084_parts.engine_sources)
- 入力: p071_e2 と同じ置き方 (kroot/input に E2 の資産 + 新 BIO) に、PCL Dataset を Kaggle と同じ名前のサブディレクトリで足す
- 「PCL なし」の list は PROP-071 の data/processed/p071/e2/new/<panel>/eng_lists.json をそのまま使う (同じ engine・同じ BIO)
- engine 2 のログの `+ PubChemLite CC0 N new structures` の N = 356,820 と `skipped` が無いことを assert
出力: <work>/eng_lists.json・eng_runner.log・meta.json (secs = engine 2 の時間、p071 の meta の secs と比べて hidden の見積に使う)
usage:
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p084_e2.py \
      --comp data/processed/p033/panels/mb116 --work data/processed/p084/e2/pcl/mb116
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p035_e2 as E2  # noqa: E402
import p071_e2 as E71  # noqa: E402
import p084_parts as Q  # noqa: E402


def run(comp: str, work: str) -> dict:
    comp, work = os.path.abspath(comp), os.path.abspath(work)
    assert "/p084/" in work, "work dir は data/processed/p084/ の下に限る"
    out = os.path.join(work, "eng_lists.json")
    assert not os.path.exists(out), f"{out} が既にある (やり直すなら dir ごと消す)"
    inp, eng = os.path.join(work, "kroot", "input"), os.path.join(work, "eng")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(eng, exist_ok=True)
    name, bdir = E71.BIO["new"]
    for d in E2.E2_DIRS:
        if d == "chebi-lipidmaps-casmi26":
            continue
        dst = os.path.join(inp, d)
        if not os.path.islink(dst):
            os.symlink(os.path.join(E2.P026_ASSETS, d), dst)
    for nm, src in ((name, bdir), (Q.PCL_DS_NAME, Q.PCL_LOCAL)):
        dst = os.path.join(inp, nm)
        if not os.path.islink(dst):
            os.symlink(src, dst)
    assert len(glob.glob(os.path.join(inp, "**", "bio_fp.npy"), recursive=True)) == 1
    hits = glob.glob(os.path.join(inp, "**", "pubchemlite_fp.npy"), recursive=True)
    assert len(hits) == 1, hits
    pcl_sha = {f: E71._sha_file(os.path.join(Q.PCL_LOCAL, f)) for f in Q.PCL_SHA}
    assert pcl_sha == Q.PCL_SHA, pcl_sha
    src = Q.engine_sources()
    ncpu = len(os.sched_getaffinity(0))
    for k, v in src.items():
        v = v.replace("/kaggle/input", inp)
        if k == "eng_runner.py":
            assert v.count("workers=os.cpu_count()") == 1
            v = v.replace("workers=os.cpu_count()", f"workers={ncpu}")
        open(os.path.join(eng, k), "w").write(v)
    t0 = time.time()
    cmd = [sys.executable, os.path.join(eng, "eng_runner.py"), os.path.join(comp, "test.parquet"),
           os.path.join(comp, "train.parquet"), os.path.join(comp, "sample_submission.csv"), out]
    r = subprocess.run(cmd, cwd=eng, env=dict(os.environ), capture_output=True, text=True)
    open(os.path.join(work, "eng_runner.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.load(open(out))
    assert res and all(v["smiles"] for v in res.values()), "engine 2 の list が空"
    assert "PubChemLite CC0 skipped" not in r.stdout, "PCL の読み込みが黙って落ちた"
    n = re.findall(r"\+ PubChemLite CC0 ([0-9,]+) new structures", r.stdout)
    assert len(n) == 1 and int(n[0].replace(",", "")) == Q.N_PCNEW, n
    pool = re.findall(r"pool ([0-9,]+) structures", r.stdout)
    meta = dict(pcl_sha256=pcl_sha, pcl_new=int(n[0].replace(",", "")), pool=pool[-1] if pool else None,
                secs=round(time.time() - t0), workers=ncpu, n=len(res), comp=comp,
                log_times=[l for l in r.stdout.splitlines() if l.startswith("[")][:40])
    json.dump(meta, open(os.path.join(work, "meta.json"), "w"), indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    print(run(a.comp, a.work), flush=True)
