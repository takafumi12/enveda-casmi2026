#!/usr/bin/env python3
"""PROP-006 §2.1: PubChem CID-SMILES.gz → 質量索引 (規則は `casmi.pubchem`)。

1. pigz で展開しながら 20 万行ずつ worker に渡し、`process_smiles` の結果を chunk ファイルに書く (再開可能)
2. 全 chunk を結合し、(質量, SMILES ハッシュ) で並べて同じ SMILES を 1 行に (最小 CID を残す)
3. data/processed/pubchem_idx/ に mmap 用の配列と meta.json、最後に DONE

  scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p006_build_pubchem.py \
      --smiles data/external/pubchem/CID-SMILES.gz
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.pubchem import IDX_DIR, OK, process_smiles  # noqa: E402

CHUNK = 200_000


def lines(path: str, limit: int | None):
    p = subprocess.Popen(["pigz", "-dc", path], stdout=subprocess.PIPE, bufsize=1 << 24)
    buf, n = [], 0
    for ln in p.stdout:
        buf.append(ln)
        n += 1
        if len(buf) == CHUNK:
            yield buf
            buf = []
        if limit and n >= limit:
            break
    if buf:
        yield buf
    p.stdout.close()
    if not limit:
        assert p.wait() == 0, "pigz の展開が失敗"


def work(args):
    i, buf, cdir = args
    f = cdir / f"c{i:05d}.npz"
    if f.exists():
        return i, json.loads(str(np.load(f, allow_pickle=False)["stats"]))
    cid, mass, ch, hf, sh, smi = [], [], [], [], [], []
    st = Counter()
    for ln in buf:
        c, s = ln.decode().rstrip("\n").split("\t", 1)
        r, ss, m, q, h = process_smiles(s)
        st[r] += 1
        if r != OK:
            continue
        b = ss.encode()
        cid.append(int(c))
        mass.append(m)
        ch.append(q)
        hf.append(h)
        sh.append(int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=True))
        smi.append(b)
    lens = np.array([len(b) for b in smi], np.int64)
    tmp = cdir / f"c{i:05d}.tmp.npz"
    np.savez(tmp, cid=np.array(cid, np.int64), mass=np.array(mass, np.float64), charge=np.array(ch, np.int8),
             hform=np.array(hf, np.int64), shash=np.array(sh, np.int64), lens=lens,
             smi=np.frombuffer(b"".join(smi), np.uint8), stats=json.dumps(st))
    tmp.rename(f)
    return i, dict(st)


def merge(cdir: Path, out: Path, stats: Counter, src: str, t0: float):
    files = sorted(cdir.glob("c*[0-9].npz"))
    parts = {k: [] for k in ["cid", "mass", "charge", "hform", "shash", "lens", "smi"]}
    for f in files:
        z = np.load(f)
        for k in parts:
            parts[k].append(z[k])
    a = {k: np.concatenate(v) for k, v in parts.items()}
    n = len(a["mass"])
    assert n > int(os.environ.get("P006_MIN_ROWS", 1_000_000)), f"索引の行数が少なすぎる ({n})"
    starts = np.zeros(n + 1, np.int64)
    np.cumsum(a["lens"], out=starts[1:])
    print(f"結合 {n:,} 行 {time.time() - t0:.0f}s", flush=True)
    # (質量, SMILES ハッシュ, CID) で並べ、同じ (質量, SMILES ハッシュ) の先頭 (= 最小 CID) を残す
    o = np.lexsort((a["cid"], a["shash"], a["mass"]))
    m, sh = a["mass"][o], a["shash"][o]
    keep = np.ones(n, bool)
    keep[1:] = (m[1:] != m[:-1]) | (sh[1:] != sh[:-1])
    o = o[keep]
    print(f"SMILES 重複除去 {n:,} → {len(o):,} {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "mass.npy", a["mass"][o])
    np.save(out / "cid.npy", a["cid"][o])
    np.save(out / "charge.npy", a["charge"][o])
    np.save(out / "hform.npy", a["hform"][o])
    lens = a["lens"][o]
    off = np.zeros(len(o) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    np.save(out / "off.npy", off)
    smi = np.empty(int(off[-1]), np.uint8)
    src_smi = a["smi"]
    st = starts[o]
    # 行ごとのコピーをベクトル化 (出力位置 → 入力位置)。全行の添字配列は 30 GB になるので 500 万行ずつ
    B = 5_000_000
    for b0 in range(0, len(o), B):
        b1 = min(b0 + B, len(o))
        a0, a1 = int(off[b0]), int(off[b1])
        idx = np.repeat(st[b0:b1] - off[b0:b1], lens[b0:b1]) + np.arange(a0, a1, dtype=np.int64)
        smi[a0:a1] = src_smi[idx]
    np.save(out / "smiles.npy", smi)
    meta = {"source": src, "rows_in": int(sum(stats.values())), "reasons": dict(stats), "rows_ok": n,
            "rows_unique_smiles": int(len(o)), "n_charged": int((a["charge"][o] != 0).sum()),
            "mass_min": float(a["mass"][o][0]), "mass_max": float(a["mass"][o][-1]),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0)}
    json.dump(meta, open(out / "meta.json", "w"), ensure_ascii=False, indent=1)
    (out / "DONE").touch()
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--out", default=str(IDX_DIR))
    ap.add_argument("--limit", type=int, default=0, help="先頭 N 行だけ (試験用)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    a = ap.parse_args()
    out = Path(a.out)
    assert not (out / "DONE").exists(), f"既に完成した索引がある: {out} (上書きしない)"
    cdir = out / "_chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = Counter()
    # Pool.imap は generator を先読みして全行をメモリに積むので、未完了を 2 × workers 個までに抑えて投入する
    pending, k = [], 0
    with get_context("spawn").Pool(a.workers) as p:
        def drain(limit):
            nonlocal k
            while len(pending) > limit:
                _, st = pending.pop(0).get()
                stats.update(st)
                k += 1
                if k % 20 == 0:
                    print(f"  chunk {k} 行 {sum(stats.values()):,} ok {stats[OK]:,} {time.time() - t0:.0f}s", flush=True)
        for i, b in enumerate(lines(a.smiles, a.limit or None)):
            pending.append(p.apply_async(work, ((i, b, cdir),)))
            drain(2 * a.workers)
        drain(0)
    print(f"処理済 {dict(stats)} {time.time() - t0:.0f}s", flush=True)
    merge(cdir, out, stats, a.smiles, t0)


if __name__ == "__main__":
    main()
