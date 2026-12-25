#!/usr/bin/env python3
"""PROP-039 gate 0: J の query spectrum が GeMS_A10 (DreaMS ssl の事前学習集合) に入っているかの照合。

照合元 = data/processed/p002/query_spectra.parquet (t0) の J-np・J-alt・J-e180 のうち DreaMS を付けた spectrum
         (p038 の spec100.npy = 正イオン・precursor ≤ 1000、先頭行が [precursor, 1.1]) + 配線の対照に train fold 0-4 の 2,000 本。
照合先 = data/external/dreams/gems/data/GeMS_A/GeMS_A10.hdf5 (23.5M、spectrum [N, 2, 128]、precursor_mz、name = MSV の dataset_file)。
一致の判定 (spectrum ごと、§2.1): 両方とも強度上位 60 peak・√強度 (base で正規化)、±0.01 Da の peak 対
  を強度の積の大きい順に一意に割り当てた cosine (matchms の CosineGreedy と同じ型)。
  窓 = |Δprecursor| ≤ 0.01 Da (L1 は ≤ 0.005 を別に記録)。偶然一致の床 = 中心を +5 Da ずらした窓で同じ照合。
出力: experiments/evidence/p039-g0/gems_match.parquet (spectrum ごと: qid・row・set・prec・max_cos・max_cos_005・best_name・
      shift_max_cos・n_win・n_win_shift) と selftest.json。読み (率・gate) は scripts/p039_g0.py (.venv)。

  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_gems/bin/python scripts/p039_gems.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GEMS = ROOT / "data/external/dreams/gems/data/GeMS_A/GeMS_A10.hdf5"
OUT = ROOT / "experiments/evidence/p039-g0"
TOL_MZ, WIN, WIN1, SHIFT, NPK = 0.01, 0.01, 0.005, 5.0, 60
SETS = ["J-np", "J-alt", "J-e180"]
BLOCK = 45933  # spectrum の chunk の行数 (読み出しの単位)


def topk(mz: np.ndarray, it: np.ndarray, k: int = NPK):
    m = (mz > 0) & (it > 0)
    mz, it = mz[m], it[m]
    if len(mz) > k:
        o = np.argsort(-it, kind="stable")[:k]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    mz, it = mz[o], np.sqrt(it[o] / it.max())
    return mz.astype(np.float64), it / np.linalg.norm(it)


def cosine(a, b) -> float:
    """a, b = (mz 昇順, 単位長の √強度)。±TOL_MZ の peak 対を強度の積の大きい順に一意に割り当てる (貪欲)。"""
    am, ai = a
    bm, bi = b
    if len(am) == 0 or len(bm) == 0:
        return 0.0
    lo = np.searchsorted(bm, am - TOL_MZ, "left")
    hi = np.searchsorted(bm, am + TOL_MZ, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    ia = np.repeat(np.arange(len(am)), cnt)
    ib = np.concatenate([np.arange(l, h) for l, h in zip(lo, hi) if h > l])
    w = ai[ia] * bi[ib]
    if len(set(ia.tolist())) == len(ia) and len(set(ib.tolist())) == len(ib):
        return float(w.sum())
    used_a, used_b, tot = set(), set(), 0.0
    for k in np.argsort(-w, kind="stable"):
        x, y = int(ia[k]), int(ib[k])
        if x in used_a or y in used_b:
            continue
        used_a.add(x)
        used_b.add(y)
        tot += w[k]
    return float(tot)


def load_queries():
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    row2idx = np.load(ROOT / "data/processed/p038/row2idx.npy")
    spec = np.load(ROOT / "data/processed/p038/spec100.npy", mmap_mode="r")
    qs["set"] = q["set"].reindex(qs["qid"]).to_numpy()
    j = qs[qs["set"].isin(SETS)].copy()
    j["si"] = row2idx[j["row"].to_numpy()]
    j = j[j["si"] >= 0].reset_index(drop=True)
    # 配線の対照: train fold 0-4 (J でない) の正イオン spectrum 2,000 本
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row"])
    jrows = set(qs["row"])
    cand = np.nonzero(row2idx >= 0)[0]
    rng = np.random.default_rng(0)
    ctrl = np.array([r for r in rng.choice(cand, 4000, replace=False) if r not in jrows][:2000])
    assert len(meta) == len(row2idx) and len(ctrl) == 2000
    c = pd.DataFrame({"qid": "ctrl", "row": ctrl, "set": "train-ctrl", "si": row2idx[ctrl]})
    allq = pd.concat([j, c], ignore_index=True)
    sp = spec[allq["si"].to_numpy()]
    allq["prec"] = sp[:, 0, 0].astype(np.float64)
    peaks = [topk(s[1:, 0], s[1:, 1]) for s in sp]
    assert len(allq) > 5000 and (allq["prec"] > 0).all(), "照合元が空か precursor が 0"
    print(f"照合元 {len(allq):,} spectrum: {allq['set'].value_counts().to_dict()}", flush=True)
    return allq, peaks


_G = {}


def _init(qprec, qpeaks):
    _G["qprec"], _G["qpeaks"] = qprec, qpeaks


def work(args):
    lo, hi = args
    qprec, qpeaks = _G["qprec"], _G["qpeaks"]
    order = np.argsort(qprec)
    sp = qprec[order]
    n = len(qprec)
    best = np.zeros(n)
    best005 = np.zeros(n)
    bname = np.full(n, -1, np.int64)
    sbest = np.zeros(n)
    nwin = np.zeros(n, np.int64)
    nwin_s = np.zeros(n, np.int64)
    with h5py.File(GEMS, "r") as f:
        pm = f["precursor_mz"][lo:hi].astype(np.float64)
        # この block の行のうち、どれかの窓 (通常 or +5 Da) に入る行
        sel = []
        for shift in (0.0, SHIFT):
            a = np.searchsorted(sp + shift, pm - WIN, "left")
            b = np.searchsorted(sp + shift, pm + WIN, "right")
            sel.append((a, b))
        hit = np.nonzero((sel[0][1] > sel[0][0]) | (sel[1][1] > sel[1][0]))[0]
        if len(hit) == 0:
            return lo, best, best005, bname, sbest, nwin, nwin_s
        S = f["spectrum"][lo:hi]
    for g in hit:
        gp = topk(S[g, 0], S[g, 1])
        for k, shift in enumerate((0.0, SHIFT)):
            a, b = sel[k][0][g], sel[k][1][g]
            for t in range(a, b):
                qi = order[t]
                c = cosine(qpeaks[qi], gp)
                if k == 0:
                    nwin[qi] += 1
                    if c > best[qi]:
                        best[qi], bname[qi] = c, lo + g
                    if abs(pm[g] - qprec[qi]) <= WIN1 and c > best005[qi]:
                        best005[qi] = c
                else:
                    nwin_s[qi] += 1
                    sbest[qi] = max(sbest[qi], c)
    return lo, best, best005, bname, sbest, nwin, nwin_s


def selftest(f) -> dict:
    """故障注入 (R9): 自分自身 → 1、m/z ±0.005・強度 10% のノイズ → ≥ 0.99、m/z +5 Da → 低い。"""
    rng = np.random.default_rng(1)
    S = f["spectrum"][:2000]
    res = {"self": [], "noise": [], "shift5": []}
    for g in rng.choice(2000, 50, replace=False):
        mz, it = S[g, 0], S[g, 1]
        if (it > 0).sum() < 5:
            continue
        a = topk(mz, it)
        res["self"].append(cosine(a, a))
        nz = topk(np.where(mz > 0, mz + rng.uniform(-0.005, 0.005, mz.shape), 0), it * rng.uniform(0.9, 1.1, it.shape))
        res["noise"].append(cosine(nz, a))
        res["shift5"].append(cosine(topk(np.where(mz > 0, mz + 5, 0), it), a))
    out = {k: {"min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} for k, v in res.items()}
    assert out["self"]["min"] > 0.999, out
    assert out["noise"]["min"] > 0.97, out
    assert out["shift5"]["max"] < 0.9, out
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    allq, peaks = load_queries()
    with h5py.File(GEMS, "r") as f:
        N = f["precursor_mz"].shape[0]
        st = selftest(f)
        print("selftest", st, flush=True)
    qprec = allq["prec"].to_numpy()
    jobs = [(lo, min(lo + BLOCK, N)) for lo in range(0, N, BLOCK)]
    nw = int(os.environ.get("CASMI_MAX_WORKERS", 8))
    n = len(allq)
    best, best005, sbest = np.zeros(n), np.zeros(n), np.zeros(n)
    bname = np.full(n, -1, np.int64)
    nwin, nwin_s = np.zeros(n, np.int64), np.zeros(n, np.int64)
    with get_context("spawn").Pool(nw, initializer=_init, initargs=(qprec, peaks)) as pool:
        for i, (lo, b, b5, bn, sb, w, ws) in enumerate(pool.imap_unordered(work, jobs)):
            up = b > best
            best[up], bname[up] = b[up], bn[up]
            best005 = np.maximum(best005, b5)
            sbest = np.maximum(sbest, sb)
            nwin += w
            nwin_s += ws
            if i % 50 == 0:
                print(f"block {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    assert nwin.sum() > 0, "窓に入った GeMS の行が 0 (precursor の単位か読み込みの誤り)"
    with h5py.File(GEMS, "r") as f:
        names = f["name"]
        bn = [names[i].decode() if i >= 0 else "" for i in bname]
    allq = allq.drop(columns=["si"]).assign(max_cos=best, max_cos_005=best005, best_name=bn, shift_max_cos=sbest,
                                           n_win=nwin, n_win_shift=nwin_s)
    allq.to_parquet(OUT / "gems_match.parquet")
    summ = {"n_gems": int(N), "selftest": st, "sec": round(time.time() - t0),
            "by_set": {s: {"n": int(len(g)), "L2_spec": float((g["max_cos"] >= 0.95).mean()),
                           "L1_spec": float((g["max_cos_005"] >= 0.99).mean()),
                           "shift_L2_spec": float((g["shift_max_cos"] >= 0.95).mean()),
                           "median_n_win": float(g["n_win"].median())}
                       for s, g in allq.groupby("set")}}
    (OUT / "gems_scan.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    ctrl = allq[allq["set"] == "train-ctrl"]
    assert (ctrl["max_cos"] >= 0.95).sum() > 0, "train の対照で一致が 0 (読み込み・前処理の誤りを疑う)"
    print(f"DONE p039 gems {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
