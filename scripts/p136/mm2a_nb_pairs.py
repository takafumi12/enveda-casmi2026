"""PROP-136 §7: smoke の NB の出力 (MM2-A の 2 lane、C1 型の外部 panel) を採点し、LB の対と同じ形の差を並べる (記述)。

読む NB の出力 (どれも手元 GPU の smoke、同じ問い・同じ comp):
  alpha_d(P)   = data/processed/p136/smoke_p/<lane>      (検査 3、LB 0.396)
  alpha_d(R_s) = data/processed/p136/smoke_a/<lane>      (土台の腕、LB 0.407)
  delta_R      = data/processed/p136/smoke_d/<lane>      (δ_R(NPf)+守り、LB 0.401)
NP_full+守り (LB 0.377) の NB は MM2-A で回していないので、d_δ の対はここでは作れない (GPU が要る)。

採点は casmi.metric の key (rank_of_truth)。分子の単位の bootstrap 2,000 回で paired 差の 95% CI。
出力: experiments/evidence/p136-s3/mm2a_nb_pairs.json (分子ごとの表は書かない)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.metric import metric_key, paired_delta_ci, rank_of_truth

ROOT = Path("/path/to/enveda/data/processed")
LANES = ["mm2a_0", "mm2a_1"]
ARMS = {"alpha_d_P": "p136/smoke_p", "alpha_d_Rs": "p136/smoke_a", "delta_R": "p136/smoke_d"}
LB = {"alpha_d_P": 0.396, "alpha_d_Rs": 0.407, "delta_R": 0.401}
OUT = Path(__file__).resolve().parents[2] / "experiments/evidence/p136-s3/mm2a_nb_pairs.json"


def rr_of(sub_csv: Path, truth: pd.DataFrame) -> pd.Series:
    s = pd.read_csv(sub_csv)
    assert len(s) == len(truth), (sub_csv, len(s), len(truth))
    m = dict(zip(s.molecule_id, s.smiles))
    out = {}
    for mid, key in zip(truth.molecule_id, truth.key):
        sm = m[mid]
        guesses = [] if not isinstance(sm, str) else sm.split(";")
        assert guesses, (sub_csv, mid, "候補 0 件")
        r = rank_of_truth(guesses, {key})
        out[mid] = 0.0 if r is None else 1.0 / r
    return pd.Series(out)


def main() -> None:
    rows = {a: [] for a in ARMS}
    for lane in LANES:
        truth = pd.read_parquet(ROOT / f"p111/judge/comp/{lane}/truth.parquet")
        # truth の key が公式の key と同じ作りかを先に確かめる
        chk = [metric_key(s) == k for s, k in zip(truth.smiles.head(50), truth.key.head(50))]
        assert all(chk), (lane, "truth の key が metric_key と違う")
        for a, d in ARMS.items():
            p = ROOT / d / lane / "kroot/kaggle/working/submission.csv"
            assert p.exists(), p
            rows[a].append(rr_of(p, truth))
    rr = {a: pd.concat(v) for a, v in rows.items()}
    idx = rr["delta_R"].index
    for a in rr:
        assert rr[a].index.equals(idx)
    res = {"n_mol": int(len(idx)), "lanes": LANES, "mrr": {a: float(v.mean()) for a, v in rr.items()}, "lb": LB, "pairs": {}}
    for x, y in [("delta_R", "alpha_d_Rs"), ("alpha_d_P", "alpha_d_Rs"), ("delta_R", "alpha_d_P")]:
        d, (lo, hi) = paired_delta_ci(rr[y].to_numpy(), rr[x].to_numpy())  # = x − y
        res["pairs"][f"{x}-{y}"] = {
            "local_mm2a": round(float(d), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "lb": round(LB[x] - LB[y], 3),
            "moved_frac": round(float((rr[x] - rr[y]).abs().gt(1e-9).mean()), 3),
        }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
