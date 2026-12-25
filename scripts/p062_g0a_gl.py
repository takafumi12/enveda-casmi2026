"""PROP-062 G0-1a §3.1b: PROP-003 の GLACIER 予測を、攻めの gl_runner の点 (entropy) に付け直す。**.venv_fwd 専用** (numba)。

    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p062_g0a_gl.py

- 対象: PROP-003 の fwd_req の J-alt / J-np、[M+H]+ の spectrum だけ (攻めの v29 と同じ)、variant main (候補) と decoy (候補の同式 decoy)
- query = train の生の peak → gl_runner.prep_spectrum。予測 = job ごとに gl_runner.post (同 m/z は MAX、上位 100)、
  CE 成分が 2 本以上なら gl_runner.merge (和)。→ prep_query → entropy_sim (0.01 Da / 20 ppm)。分子 = spectrum の平均
- 攻めとの違い (PROP §3.1b): CE は PROP-003 の予測をそのまま (攻めは平均 CE の 5 eV 丸め 1 本)
- 出力: data/processed/p062/g0a/gl_entropy.parquet (qid, pidx, variant, sim, n_spec)。正解・順位は見ない
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
P003 = ROOT / "data/processed/p003"
OUT = ROOT / "data/processed/p062/g0a"
GLR = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier/gl_runner.py"


def load_glr():
    spec = importlib.util.spec_from_file_location("gl_runner_p062", GLR)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = None
PRED = None
QUERY = None


def _init(pred_path, query_path):
    global G, PRED, QUERY
    G = load_glr()
    PRED = pd.read_pickle(pred_path)
    QUERY = pd.read_pickle(query_path)


def _work(chunk):
    out = []
    for (qid, row), g in chunk:
        qm, qp = QUERY[row]
        for (pidx, variant), h in g.groupby(["pidx", "variant"], sort=False):
            parts = [PRED.get(j) for j in h["job"]]
            if any(p is None for p in parts) or not parts:
                out.append((qid, row, pidx, variant, np.nan)); continue
            pr = parts[0] if len(parts) == 1 else G.merge(parts)
            pm, pp = G.prep_query(np.asarray(pr[0], np.float64), np.asarray(pr[1], np.float64),
                                  G.FLOOR, G.TOPK, G.POWER, G.ENTW)
            s = G.entropy_sim(qm, qp, pm, pp, G.TOL, G.PPM)
            out.append((qid, row, pidx, variant, float(s) if np.isfinite(s) else np.nan))
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    g = load_glr()
    req = pd.read_parquet(P003 / "fwd_req.parquet")
    req = req[(req.adduct == "[M+H]+") & req.variant.isin(["main", "decoy"]) & req.qid.str.match(r"^J-(alt|np):")]
    assert len(req) > 0
    print("req", len(req), "qid", req.qid.nunique(), "rows", req.row.nunique(), flush=True)
    # 予測: job → post 済み (mz, it)
    pred = pd.read_parquet(P003 / "pred_glacier.parquet")
    pred = pred[pred.job.isin(set(req.job)) & (pred.status == "ok")]
    pm = {}
    for j, mz, it in zip(pred.job, pred.mz, pred.it):
        sp = np.column_stack([np.asarray(mz, np.float64), np.asarray(it, np.float64)])
        u, v = g.post(sp)
        if len(u):
            pm[int(j)] = (u, v)
    assert len(pm) > 0.99 * req.job.nunique(), f"予測の欠け {len(pm)} / {req.job.nunique()}"
    # query: train の生の peak (行位置で引く)
    rows = np.array(sorted(req.row.unique()), np.int64)
    tbl = pq.read_table(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"])
    sub = tbl.take(rows).to_pandas()
    assert (sub.adduct == "[M+H]+").all(), "fwd_req の adduct と train の行がずれている"
    qd = {}
    for r, mz, it, prec in zip(rows, sub.ms2_mzs, sub.ms2_normalized_intensities, sub.precursor_mz):
        qd[int(r)] = g.prep_spectrum({"mz": mz, "it": it, "prec": prec})
    del tbl, sub
    assert sum(len(v[0]) > 0 for v in qd.values()) > 0.9 * len(qd), "query が空の行が多すぎる"
    pp_, qp_ = OUT / "_pred.pkl", OUT / "_query.pkl"
    pd.to_pickle(pm, pp_); pd.to_pickle(qd, qp_)
    groups = list(req.groupby(["qid", "row"], sort=False))
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    chunks = [groups[i::nw * 4] for i in range(nw * 4)]
    res = []
    with ProcessPoolExecutor(nw, initializer=_init, initargs=(pp_, qp_)) as ex:
        for r in ex.map(_work, chunks):
            res.extend(r)
    ss = pd.DataFrame(res, columns=["qid", "row", "pidx", "variant", "sim"])
    assert np.isfinite(ss.sim).mean() > 0.95, "点が NaN の行が多すぎる"
    ss.to_parquet(OUT / "gl_entropy_spec.parquet", index=False)
    mol = ss.groupby(["qid", "pidx", "variant"]).agg(sim=("sim", "mean"), n_spec=("sim", lambda x: int(np.isfinite(x).sum())))
    mol = mol.reset_index()
    mol.loc[mol.n_spec == 0, "sim"] = np.nan
    mol.to_parquet(OUT / "gl_entropy.parquet", index=False)
    pp_.unlink(); qp_.unlink()
    meta = dict(n_spec_rows=len(ss), n_mol_rows=len(mol), n_qid=int(mol.qid.nunique()),
                frac_finite=float(np.isfinite(mol.sim).mean()), seconds=round(time.time() - t0, 1),
                sim_describe={k: float(v) for k, v in mol.groupby("variant").sim.median().items()})
    json.dump(meta, open(OUT / "gl_entropy_meta.json", "w"), indent=1)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
