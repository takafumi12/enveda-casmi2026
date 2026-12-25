#!/usr/bin/env python3
"""PROP-017 G0-T: 提出経路の 1 分子あたりの増分時間 (R0 比) と、NB 経路と gate の表の parity。

T-alt の分子ごとに、提出 NB と同じ関数で (各 worker 1 コア):
  t_pc(m) = casmi.pubchem_cands.pubchem_list(..., n=m) の秒 (m = 5 (R0)、20、50、100)
  t_mf(m) = PubChem の上位 m 本の MetFrag (fragment_masses + explained、scripts/p002_metfrag.py と同じ式) の秒
  増分 Δ(m) = t_pc(m) + t_mf(m) − t_pc(5)   (類縁・ranker・較正は数 ms で無視できる — 別に 1 回測って記録)
規則 (§2.4、事前登録): Δp99_手元 ≤ 16.7 s (= (32,400 / 1.5 − 3,665) / (400 × 2 × 1.34)) を満たす m だけ残す。
parity (先頭 100 分子): pubchem_list(n=m) の key = gate の表 (talt_t0_k1cmp_v2 の r2 上位 m) の key、MetFrag の値 = 表の mf_mean。
出力: experiments/evidence/p017-g0/time.json・time_mol.parquet
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p017_time.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from p017_data import a_natural  # noqa: E402

from casmi.channels.metfrag import explained, fragment_masses, ion_masses  # noqa: E402
from casmi.oof import oof_half  # noqa: E402
from casmi.pool import neutral_mass  # noqa: E402
from casmi.pubchem import PubChemIndex  # noqa: E402
from casmi.pubchem_cands import pubchem_list  # noqa: E402
from casmi.spectra import Store  # noqa: E402

P = ROOT / "data/processed"
TD = P / "p010/talt"
OUT = ROOT / "experiments/evidence/p017-g0"
MS = (5, 20, 50, 100)
LIMIT = 16.7
G = {}


def mf_scores(smiles, specs):
    out = []
    for s in smiles:
        f = fragment_masses(s).astype(np.float64)
        vals = []
        for (mz, it), pm, ps in specs:
            v, _ = explained(mz.astype(np.float64), it.astype(np.float64), pm, ion_masses(f, ps))
            if np.isfinite(v):
                vals.append(v)
        out.append(float(np.mean(vals)) if vals else np.nan)
    return out


def work(task):
    qid, masses, la, lp, ak, rows = task
    ix, bits = G["ix"], G["bits"]
    st = G["store"]
    specs = [(st.get(r), st.precursor_mz[r], G["pos"][r]) for r in rows]
    rec = {"qid": qid}
    lists = {}
    for m in MS:
        t0 = time.perf_counter()
        lst, _ = pubchem_list(ix, masses, la, lp, ak, bits, k1=2000, n=m)
        rec[f"t_pc_{m}"] = time.perf_counter() - t0
        lists[m] = lst
        if m > 5:
            t0 = time.perf_counter()
            mfv = mf_scores([s for s, _ in lst], specs)
            rec[f"t_mf_{m}"] = time.perf_counter() - t0
            if m == 100:
                lists["mf100"] = mfv
    return rec, {m: [k for _, k in v] for m, v in lists.items() if m != "mf100"}, lists.get("mf100")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 16)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    q = pd.read_parquet(TD / "queries.parquet").set_index("qid")
    if a.limit:
        q = q.iloc[:a.limit]
    qs = pd.read_parquet(TD / "query_spectra.parquet")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    meta = pd.read_parquet(P / "train_meta.parquet", columns=["row", "precursor_mz", "adduct", "ionization_mode"])
    m_of = pd.Series(neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"]), index=meta["row"])
    lrows = np.load(TD / "fpnet_logit_rows.npy")
    lpos = pd.Series(np.arange(len(lrows)), index=lrows)
    LA = [np.load(TD / f"fpnet_h{h}_logits.npy", mmap_mode="r") for h in (0, 1)]
    LP = [np.load(TD / f"logits_h{h}.npy", mmap_mode="r") for h in (0, 1)]
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key", "smiles"])
    anat = a_natural(q, pd.read_parquet(TD / "cand.parquet", columns=["qid", "pidx"]))
    G.update(ix=PubChemIndex(), bits=np.load(P / "p008/public/coco/fp_bits.npy"), store=Store(),
             pos=(meta["ionization_mode"] == "positive").to_numpy())
    tasks = []
    for qid, info in q.iterrows():
        p = pos[qid]
        rows = qs["row"].to_numpy()[p]
        h = int(oof_half(info["group_id"], 0))
        pa = lpos.reindex(rows).to_numpy().astype(np.int64)
        px = anat.get(qid, np.zeros(0, np.int64))
        ak = dict(zip(pool["key"].to_numpy()[px], pool["smiles"].to_numpy()[px]))
        tasks.append((qid, m_of.reindex(rows).to_numpy(), LA[1 - h][pa].astype(np.float32), LP[1 - h][p].astype(np.float32), ak, rows))
    recs, keys, mfs = [], {}, {}
    with get_context("fork").Pool(a.workers) as pl:
        for i, (r, k, mf) in enumerate(pl.imap_unordered(work, tasks, chunksize=1)):
            recs.append(r)
            keys[r["qid"]] = k
            mfs[r["qid"]] = mf
            if i % 100 == 0:
                print(f"  {i}/{len(tasks)} {time.time() - t_start:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    res = {"n_mol": len(df), "limit_dp99_local": LIMIT, "m": {}}
    for m in MS[1:]:
        d = df[f"t_pc_{m}"] + df[f"t_mf_{m}"] - df["t_pc_5"]
        df[f"d_{m}"] = d
        res["m"][m] = {"d_p50": round(float(d.median()), 2), "d_p99": round(float(d.quantile(.99)), 2),
                       "t_pc_p99": round(float(df[f"t_pc_{m}"].quantile(.99)), 2), "t_mf_p99": round(float(df[f"t_mf_{m}"].quantile(.99)), 2),
                       "kaggle_hours_est": round((3665 + 400 * 2 * 1.34 * float(d.quantile(.99))) * 1.5 / 3600, 2),
                       "pass": bool(d.quantile(.99) <= LIMIT)}
    res["t_pc_5_p99"] = round(float(df["t_pc_5"].quantile(.99)), 2)
    # parity (先頭 100 分子): NB 経路の key = gate の表の key、MetFrag = 表の mf
    tab = pd.read_parquet(P / "p017/data/talt_pc.parquet", columns=["qid", "key", "r2", "mf"]).sort_values(["qid", "r2"])
    tk = tab.groupby("qid")["key"].apply(list).to_dict()
    tm = tab.groupby("qid")["mf"].apply(list).to_dict()
    ids = sorted(keys)[:100]
    bad_k = [u for u in ids if any(keys[u][m] != tk.get(u, [])[:m] for m in MS)]
    mf_diff = [np.nanmax(np.abs(np.nan_to_num(np.array(mfs[u]), nan=0.0) - np.array(tm[u][:len(mfs[u])])))
               for u in ids if u in tm and mfs[u] is not None and len(mfs[u])]
    res["parity"] = {"n_mol": len(ids), "key_mismatch": len(bad_k), "key_mismatch_examples": bad_k[:5],
                     "mf_max_abs_diff": round(float(np.max(mf_diff)), 6) if mf_diff else None}
    res["seconds"] = round(time.time() - t_start)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "time_mol.parquet", index=False)
    json.dump(res, open(OUT / "time.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    assert not bad_k, f"NB 経路と gate の表の key が違う {bad_k[:3]}"


if __name__ == "__main__":
    main()
