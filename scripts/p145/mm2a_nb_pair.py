"""PROP-145 §6.4: 手元 GPU の smoke の NB の出力 (MM2-A の 2 区画 mm2a_0・mm2a_1、787 分子) を採点し、LB の対と同じ形の差を並べる (記述)。

  p145 = data/processed/p145/smoke/<区画>   (casmi26-p145-src、off の 1 項、LB 0.393)
  p143 = data/processed/p143/smoke/<区画>   (casmi26-p143-src 版 A、LB 0.384)
  d136 = data/processed/p136/smoke_d/<区画> (δ_R = casmi26-p136d-src、LB 0.401)
上流の run ごとの揺れ (engine 1 の adduct 同点・lib≈0 の行の順、p145-smoke の mismatch_cause.json) で動いた分子を分けて、
p145 − p143 の差のうち揺れの分子が持つ分を数える (揺れの寄与の上限の記述)。
採点は casmi.metric の key (rank_of_truth)。paired 差の 95% CI は分子の bootstrap 2,000 回。
出力: experiments/evidence/p145-lb/mm2a_nb_pair.json (集計だけ、分子 id は揺れの分子の id だけ = 合成の MM2-A の id)
usage: PYTHONPATH=src scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p145/mm2a_nb_pair.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.metric import metric_key, paired_delta_ci, rank_of_truth

PR = Path("/path/to/enveda/data/processed")
EVI = Path(__file__).resolve().parents[2] / "experiments/evidence"
LANES = ["mm2a_0", "mm2a_1"]
ARMS = {"p145": "p145/smoke", "p143": "p143/smoke", "d136": "p136/smoke_d"}
LB = {"p145": 0.393, "p143": 0.384, "d136": 0.401}
OUT = EVI / "p145-lb/mm2a_nb_pair.json"


def rr_of(sub_csv: Path, truth: pd.DataFrame) -> pd.Series:
    s = pd.read_csv(sub_csv)
    assert len(s) == len(truth), (sub_csv, len(s), len(truth))
    m = dict(zip(s.molecule_id, s.smiles))
    out = {}
    for mid, key in zip(truth.molecule_id, truth.key):
        sm = m[mid]
        g = [] if not isinstance(sm, str) else sm.split(";")
        assert g, (sub_csv, mid, "候補 0 件")
        r = rank_of_truth(g, {key})
        out[mid] = 0.0 if r is None else 1.0 / r
    return pd.Series(out)


def pair(x: pd.Series, y: pd.Series) -> dict:
    d, (lo, hi) = paired_delta_ci(y.to_numpy(), x.to_numpy())       # = x − y
    dd = x - y
    return dict(n=int(len(x)), d=round(float(d), 5), ci95=[round(float(lo), 5), round(float(hi), 5)],
                moved=int(dd.abs().gt(1e-9).sum()), up=int(dd.gt(1e-9).sum()), down=int(dd.lt(-1e-9).sum()),
                sum_rr=round(float(dd.sum()), 4))


def main() -> None:
    mc = json.load(open(EVI / "p145-smoke/mismatch_cause.json"))["identity_by_upstream"]
    rows = {a: [] for a in ARMS}
    jit = set()
    for lane in LANES:
        truth = pd.read_parquet(PR / f"p111/judge/comp/{lane}/truth.parquet")
        assert all(metric_key(s) == k for s, k in zip(truth.smiles.head(50), truth.key.head(50))), lane
        for a, d in ARMS.items():
            p = PR / d / lane / "kroot/kaggle/working/submission.csv"
            assert p.exists(), p
            rows[a].append(rr_of(p, truth))
        u = mc[lane]
        jit |= set(u["bad_mols"]) | set(u["el_diff_mols"]) | set(u["A_diff_mols"])
    rr = {a: pd.concat(v) for a, v in rows.items()}
    idx = rr["p145"].index
    assert all(rr[a].index.equals(idx) for a in rr)
    jm = idx.isin(sorted(jit))
    res = dict(prop="PROP-145", id="submission-p145-lb", what="smoke の NB の出力を MM2-A で採点 (記述)", n_mol=int(len(idx)), lanes=LANES,
               mrr={a: round(float(v.mean()), 5) for a, v in rr.items()}, lb=LB, pairs={})
    for x, y in [("p145", "p143"), ("p143", "d136"), ("p145", "d136")]:
        r = pair(rr[x], rr[y])
        r["lb"] = round(LB[x] - LB[y], 3)
        r["upstream_jitter_mols"] = pair(rr[x][jm], rr[y][jm])
        r["clean_mols"] = pair(rr[x][~jm], rr[y][~jm])
        res["pairs"][f"{x}-{y}"] = r
    res["jitter_mols"] = dict(n=int(jm.sum()), ids=sorted(jit), note="mismatch_cause.json の bad_mols・el_diff_mols・A_diff_mols (p145 対 p143 の smoke で上流が動いた分子)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
