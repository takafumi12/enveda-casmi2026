"""PROP-071 gate 0: 本線の engine 2 (b421 cell 6 = p068-src code 4 と sha256 一致) を BIO の Dataset だけ替えて手元の panel で回す。

p035_e2.run_local と同じ置き方 (kroot/input に E2 の資産 5 個のシンボリックリンク) で、`chebi-lipidmaps-casmi26` の 1 個だけを
--bio で選ぶ:
  old = prvsiyan/chebi-lipidmaps-casmi26 (p026 資産、本線と同じ)
  new = sergiomalv/casmi-chebi-lmsd-structures (CC BY 4.0、Dataset 名のサブディレクトリで置く = Kaggle と同じ形)
engine 2 は find('bio_fp.npy') で名前だけで探すので、同時に置くのは 1 組だけ (assert)。
出力: <work>/eng_lists.json ({molecule_id: {smiles, keys}}、p042 の eng_lists.json と同じ形)・eng_runner.log・meta.json
usage:
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p071_e2.py \
      --bio new --comp data/processed/p033/panels/mb116 --work data/processed/p071/e2/new/mb116
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p035_e2 as E2  # noqa: E402

BIO = {"old": ("chebi-lipidmaps-casmi26", os.path.join(E2.P026_ASSETS, "chebi-lipidmaps-casmi26")),
       "new": ("casmi-chebi-lmsd-structures", os.path.join(ROOT, "data/external/sergiomalv_chebi_lmsd"))}
BIO_FILES = ("bio_fp.npy", "bio_mass.npy", "bio_meta.pkl")


def _sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def run(bio: str, comp: str, work: str) -> dict:
    comp = os.path.abspath(comp)
    work = os.path.abspath(work)
    assert "/p071/" in work, "work dir は data/processed/p071/ の下に限る"
    out = os.path.join(work, "eng_lists.json")
    assert not os.path.exists(out), f"{out} が既にある (やり直すなら dir ごと消す)"
    inp = os.path.join(work, "kroot", "input")
    eng = os.path.join(work, "eng")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(eng, exist_ok=True)
    name, bdir = BIO[bio]
    for d in E2.E2_DIRS:
        if d == "chebi-lipidmaps-casmi26":
            continue
        dst = os.path.join(inp, d)
        if not os.path.islink(dst):
            os.symlink(os.path.join(E2.P026_ASSETS, d), dst)
    dst = os.path.join(inp, name)
    if not os.path.islink(dst):
        os.symlink(bdir, dst)
    hits = sorted(glob.glob(os.path.join(inp, "**", "bio_fp.npy"), recursive=True))
    assert len(hits) == 1 and os.path.dirname(os.path.realpath(hits[0])) == os.path.realpath(bdir), hits
    bio_sha = {f: _sha_file(os.path.join(bdir, f)) for f in BIO_FILES}
    src = E2.sources()  # b421 cell 6 (= p068-src code 4) の sha256 を assert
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
    bio_line = [l for l in r.stdout.splitlines() if "ChEBI/LIPID MAPS" in l]
    assert len(bio_line) == 1, bio_line
    rd = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"],
                        capture_output=True, text=True).stdout.strip()
    meta = dict(bio=bio, bio_dataset=name, bio_sha256=bio_sha, bio_log=bio_line[0].strip(),
                secs=round(time.time() - t0), rdkit=rd, workers=ncpu, n=len(res), comp=comp)
    json.dump(meta, open(os.path.join(work, "meta.json"), "w"), indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bio", choices=sorted(BIO), required=True)
    ap.add_argument("--comp", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    print(run(a.bio, a.comp, a.work), flush=True)
