#!/usr/bin/env python3
"""PROP-035 段 2: PubChem の popularity (log1p(#SID) + log1p(#PMID)) を NCBI の一次ファイルから作り、自前 pubchem_idx の行順に並べる。

公開 dmitriigluzdov/casmi26-pubchem-popularity-prior は行順が Ahmed の tier に従属するので使わない (p035-s0)。
- #SID = CID-SID.gz の CID ごとの行数、#PMID = CID-PMID.gz の (CID, PMID) の異なる組の数 (type 列は見ない)
- pubchem_idx の 1 行 = 同じ (質量, stereo 除去後 SMILES) の CID の束 (p006_build_pubchem.py の重複除去)。束の中の CID の数を**合計**してから log1p
  (_chunks/*.npz の cid・mass・shash から p006 と同じ lexsort で束を作り直し、束の先頭 CID が cid.npy と一致することを assert)
出力: data/processed/pubchem_pop/{pop.npy (float16、pubchem_idx の行順), meta.json}
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p035_build_pop.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PC = ROOT / "data/external/pubchem"
IDX = ROOT / "data/processed/pubchem_idx"
OUT = ROOT / "data/processed/pubchem_pop"


def count_by_cid(path: Path, dedupe_pairs: bool, chunk: int = 50_000_000) -> np.ndarray:
    cnt = np.zeros(1, np.int64)
    pairs = []
    for df in pd.read_csv(path, sep="\t", header=None, usecols=[0, 1], names=["cid", "x"], dtype=np.int64,
                          chunksize=chunk, compression="gzip"):
        c = df["cid"].to_numpy()
        if dedupe_pairs:
            pairs.append(np.unique((c << 32) | df["x"].to_numpy()))
        else:
            b = np.bincount(c)
            if len(b) > len(cnt):
                cnt = np.pad(cnt, (0, len(b) - len(cnt)))
            cnt[:len(b)] += b
        print(f"  {path.name}: {len(c):,} 行", flush=True)
    if dedupe_pairs:
        u = np.unique(np.concatenate(pairs))
        cnt = np.bincount(u >> 32).astype(np.int64)
    return cnt


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    sid = count_by_cid(PC / "CID-SID.gz", dedupe_pairs=False)
    print(f"SID 済 {time.time() - t0:.0f}s、CID 上限 {len(sid):,}、SID 行 {int(sid.sum()):,}", flush=True)
    pmid = count_by_cid(PC / "CID-PMID.gz", dedupe_pairs=True)
    print(f"PMID 済 {time.time() - t0:.0f}s、(CID, PMID) {int(pmid.sum()):,}", flush=True)
    files = sorted((IDX / "_chunks").glob("c*[0-9].npz"))
    a = {k: np.concatenate([np.load(f)[k] for f in files]) for k in ("cid", "mass", "shash")}
    o = np.lexsort((a["cid"], a["shash"], a["mass"]))
    m, sh = a["mass"][o], a["shash"][o]
    head = np.ones(len(o), bool)
    head[1:] = (m[1:] != m[:-1]) | (sh[1:] != sh[:-1])
    grp = np.cumsum(head) - 1
    idx_cid = np.load(IDX / "cid.npy", mmap_mode="r")
    assert grp[-1] + 1 == len(idx_cid), (grp[-1] + 1, len(idx_cid))
    assert np.array_equal(a["cid"][o][head], np.asarray(idx_cid)), "束の先頭 CID が pubchem_idx と違う"
    c = a["cid"][o]

    def gsum(arr):
        v = np.where(c < len(arr), arr[np.minimum(c, len(arr) - 1)], 0)
        return np.bincount(grp, weights=v, minlength=len(idx_cid))

    s_sum, p_sum = gsum(sid), gsum(pmid)
    pop = (np.log1p(s_sum) + np.log1p(p_sum)).astype(np.float16)
    assert np.isfinite(pop).all() and (pop > 0).mean() > 0.5, "pop がほぼ 0 (読み込みの失敗)"
    np.save(OUT / "pop.npy", pop)
    meta = {"n_rows": int(len(pop)), "frac_pop_gt0": float((pop > 0).mean()), "pop_mean": float(pop.astype(np.float32).mean()),
            "pop_q": {q: float(np.quantile(pop.astype(np.float32), q)) for q in (0.5, 0.9, 0.99)},
            "n_cid_rows_ok": int(len(o)), "sid_rows": int(sid.sum()), "pmid_pairs": int(pmid.sum()),
            "definition": "log1p(Σ#SID) + log1p(Σ#PMID)、Σ は pubchem_idx の 1 行に束ねた CID 全部", "sources": "NCBI PubChem Compound Extras CID-SID (2026-09-27) / CID-PMID (2025-08-29)",
            "secs": round(time.time() - t0)}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
