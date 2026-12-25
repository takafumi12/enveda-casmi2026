#!/usr/bin/env python3
"""PROP-010 G0-1 / G0-2: ベースライン (A') の被覆内の正解順位分布から、希釈 δ を算術で出す。

- 固定枠 (PROP-006 M2 と同じ 4, 6, 8, 10, 12 に 5 本): 元の順位 r → 枠以外の r 番目の位置
- δ(m): 正解の上に PubChem 候補が m 本入る (r → r + m)
- どちらも @25 で打ち切る (r ≤ 25 でも新しい順位 > 25 なら 0 点)
δ = 被覆内の分子あたりの rr の変化。分子ごとに (抽出, seed) で平均してから分子 bootstrap。

  .venv/bin/python scripts/p010_g0_arith.py --cands-dir data/processed/p008/own_cands --out experiments/evidence/p010-g0/arith_jalt.json
  (T-alt は --queries と --panel T-alt で同じ計算)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import (MAX_RANK, boot_ci, coverage_keys, covered_flags, ranks_from_candidates,  # noqa: E402
                          truth_rank_from_candidates)
from eval_panels import baseline_sources  # noqa: E402

SLOTS = (4, 6, 8, 10, 12)
MS = (1, 2, 5)


def slot_map(r: np.ndarray, slots=SLOTS) -> np.ndarray:
    """元の順位 r (1 始まり、0 = 候補に無い) → 枠に差し込んだ後の順位。"""
    free = [p for p in range(1, MAX_RANK + len(slots) + 1) if p not in set(slots)]
    out = np.zeros_like(r)
    ok = (r >= 1) & (r <= len(free))
    out[ok] = np.asarray(free)[r[ok] - 1]
    out[r > len(free)] = r[r > len(free)] + len(slots)
    return out


def rr(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= MAX_RANK), 1.0 / np.maximum(r, 1), 0.0)


def deltas(rank: np.ndarray) -> dict[str, np.ndarray]:
    base = rr(rank)
    d = {"slot": rr(slot_map(rank)) - base}
    for m in MS:
        d[f"m{m}"] = np.where(rank >= 1, rr(rank + m), 0.0) - base
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands-dir", required=True, help="<dir>/<抽出>/cands_s<seed>.parquet")
    ap.add_argument("--queries", default=str(ROOT / "data/processed/p002/queries.parquet"))
    ap.add_argument("--panels", default="J-alt,J-np,J-c1")
    ap.add_argument("--extractions", default="t0,t101,t102")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--cover", default="", help="J 以外 (T-alt) の被覆: parquet (qid / base_cov)。p006_truth_pc の出力")
    ap.add_argument("--dump", default="", help="分子ごとの δ を <dump>/<panel>.parquet に (G0-2 の比の bootstrap 用)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = pd.read_parquet(a.queries).set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    rng = np.random.default_rng(0)
    res = {"slots": list(SLOTS), "ms": list(MS), "cands_dir": a.cands_dir, "panels": {}}
    for p in a.panels.split(","):
        cover = coverage_keys(srcs, j_keys, p)[0] if p.startswith("J-") else None
        if cover is not None:
            cov = covered_flags(q, p, cover)
        else:   # fold 内自然被覆 (PROP-006 §2.4): p006_truth_pc の base_cov
            bc = pd.read_parquet(a.cover, columns=["qid", "base_cov"]).set_index("qid")["base_cov"]
            cov = bc.reindex(q.index[q["set"] == p])
            assert cov.notna().all(), f"{p}: 被覆の表に無い分子"
            cov = cov.astype(bool)
        assert cov.any(), f"{p}: 被覆内の分子が 0"
        per = []           # (抽出, seed) ごとの分子 × 量
        dist = []
        for e in a.extractions.split(","):
            for s in a.seeds.split(","):
                f = Path(a.cands_dir) / e / f"cands_s{s}.parquet"
                c = pd.read_parquet(f)
                if not c["qid"].isin(q.index[q["set"] == p]).any():
                    continue
                if cover is not None:
                    r = ranks_from_candidates(c, q, p, cover, declared)
                else:
                    qq = q[q["set"] == p]
                    r = truth_rank_from_candidates(c[c["qid"].isin(qq.index) & (c["pos"] > 0)], qq)
                rk = r.reindex(cov.index)[cov].to_numpy()
                d = deltas(rk)
                per.append(pd.DataFrame(d, index=cov.index[cov]))
                dist.append(rk)
        assert per, f"{p}: 候補表が 1 本も無い"
        mol = pd.concat(per).groupby(level=0).mean()
        if a.dump:
            Path(a.dump).mkdir(parents=True, exist_ok=True)
            mol.to_parquet(Path(a.dump) / f"{p}.parquet")
        rk = np.concatenate(dist)
        out = {"n_runs": len(per), "n_covered_mol": int(len(mol)),
               "rank_dist": {"1": float((rk == 1).mean()), "2-3": float(((rk >= 2) & (rk <= 3)).mean()),
                             "4-25": float(((rk >= 4) & (rk <= 25)).mean()), "圏外": float(((rk == 0) | (rk > 25)).mean())},
               "mrr_given_c": float(rr(rk).mean())}
        for k in mol.columns:
            out[f"delta_{k}"] = float(mol[k].mean())
            out[f"delta_{k}_ci"] = boot_ci(mol[k].to_numpy(), rng)
        res["panels"][p] = out
        print(p, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
                             if not k.endswith("_ci")}, ensure_ascii=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
