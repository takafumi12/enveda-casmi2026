#!/usr/bin/env python3
"""PROP-005 ノイズ床 (v2、R-2 B6 の単位): J-alt 自然被覆 MRR。

run = (ranker seed s ∈ 0-4, spectrum 抽出 seed t ∈ {t0 = split_v2 の抽出, t101, t102})。A v2 と同じ特徴・学習設定。
入力は eval_panels.py と同じ候補表 (data/processed/p005_cands/{t}/cands_s{s}.parquet、source 検査つき)。

判定の単位 (司令決定): arm は 3 抽出すべてで評価し、ranker seed ごとに「抽出平均の paired 差」を取る。
床 = 同じ設定の 2 ranker seed の「3 抽出平均 MRR」どうしの差の RMS (5 seed → 10 対)。
差の符号は対の並べ方で決まって意味が無いので RMS (平均まわりの SD は使わない)。参考に旧単位 (1 run 対、15 run → 105 対) も出す。
出力: experiments/evidence/p005-noise/noise_floor_v2.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402

EXTRACTIONS = ["t0", "t101", "t102"]
SEEDS = [0, 1, 2, 3, 4]


def rms(d) -> float:
    d = np.asarray(d, float)
    return float(np.sqrt((d ** 2).mean()))


def main():
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    srcs, jk = baseline_sources()
    cover, _ = coverage_keys(srcs, jk, "J-alt")
    declared = {s.name for s in srcs}
    mrr = {}
    for t in EXTRACTIONS:
        for s in SEEDS:
            c = pd.read_parquet(ROOT / f"data/processed/p005_cands/{t}/cands_s{s}.parquet")
            r = ranks_from_candidates(c, q, "J-alt", cover, declared)
            mrr[(s, t)] = float(natural_table(q, r, cover, "J-alt")["rr"].mean())
    ex_mean = {s: float(np.mean([mrr[(s, t)] for t in EXTRACTIONS])) for s in SEEDS}
    d_ex = [ex_mean[a] - ex_mean[b] for a, b in itertools.combinations(SEEDS, 2)]
    d_run = [mrr[a] - mrr[b] for a, b in itertools.combinations(sorted(mrr), 2)]
    d_seed_t0 = [mrr[(a, "t0")] - mrr[(b, "t0")] for a, b in itertools.combinations(SEEDS, 2)]
    res = {"runs": {f"s{s}_{t}": v for (s, t), v in mrr.items()},
           "extraction_mean_by_seed": ex_mean,
           "floor_unit": "1 ranker seed 対の『3 抽出平均』の差",
           "floor_rms": rms(d_ex), "two_x_floor": 2 * rms(d_ex), "n_pairs": len(d_ex), "max_abs": float(np.abs(d_ex).max()),
           "floor_if_mean_of_k_seeds": {k: rms(d_ex) / np.sqrt(k) for k in (1, 3, 5)},
           "reference_old_unit_1run_pairs_rms": rms(d_run),
           "reference_t0_only_seed_pairs_rms": rms(d_seed_t0),
           "extraction_level_shift": {t: float(np.mean([mrr[(s, t)] for s in SEEDS])) for t in EXTRACTIONS}}
    out = ROOT / "experiments/evidence/p005-noise"
    json.dump(res, open(out / "noise_floor_v2.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
