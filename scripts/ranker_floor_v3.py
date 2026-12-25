#!/usr/bin/env python3
"""ranker 床の測り直し (ranker-floor-v3、PROP-011 §7-6 の続き): A' と同じ lambdarank を seed 0-19 で学習した 20 本から

  (1) 1 本ずつ方式の床 = seed 対 (190 組) の「3 抽出平均 MRR の差」の RMS (p005-noise-floor-v2 と同じ単位)
  (2) 5 本平均方式の床 = 互いに素な 5 本組 (score 平均) どうしの MRR 差の RMS。固定組 {0-4, 5-9, 10-14, 15-19} の 6 対と、
      ランダムな 5/5 分割 (互いに素な 2 組) の分布
  (3) 水準: 1 本・3 本平均・5 本平均の MRR (提出 NB は seed 0-2 の平均)
J-alt は抽出 t0/t101/t102 の平均、J-np・J-c1 は t0 のみ (特徴表が t0 だけ)。

採点は高速版 (score → 正解の順位を分子内で数える、同点は pidx 昇順 = 候補表と同じ規則)。
identity: 単体 seed の rr が eval の経路 (ranks_from_candidates + natural_table) と全分子で一致することを assert。

  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/ranker_floor_v3.py --out experiments/evidence/ranker-floor-v3/
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates, rr_from_rank  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import P008, CandExporter  # noqa: E402

D = ROOT / "data/processed/ranker_floor_v3/A_cands"
SEEDS = list(range(20))
EXS = ["t0", "t101", "t102"]
PANEL_EX = {"J-alt": EXS, "J-np": ["t0"], "J-c1": ["t0"]}
N_RANDOM = 200


class FastScorer:
    """1 (panel, 抽出) の score 表 → 分子ごとの自然被覆 rr。"""

    def __init__(self, sc: pd.DataFrame, q, panel, cover, ex: CandExporter):
        pq = q.index[q["set"] == panel]
        m = sc["qid"].isin(pq).to_numpy()
        self.mask = m
        d = sc.loc[m, ["qid", "pidx"]].reset_index(drop=True)
        tk = {u: truth_keyset(s) for u, s in zip(pq, q.loc[pq, "truth_smiles"])}
        keys = ex.key[d["pidx"].to_numpy()]
        d["truth"] = np.fromiter((k in tk[u] for u, k in zip(d["qid"], keys)), bool, len(d))
        self.d = d
        self.idx = pq
        self.cov = natural_table(q, pd.Series(0, index=pq), cover, panel)["covered"].to_numpy()

    def rr(self, s: np.ndarray) -> np.ndarray:
        d = self.d.assign(s=s[self.mask])
        d = d.sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
        d["pos"] = d.groupby("qid").cumcount() + 1
        r = d[d["truth"]].groupby("qid")["pos"].min().reindex(self.idx).fillna(0).to_numpy()
        return rr_from_rank(r) * self.cov


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ex = CandExporter()
    q = ex.q.set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    cover = {p: coverage_keys(srcs, j_keys, p)[0] for p in PANEL_EX}
    res = {"seeds": SEEDS, "panel_extractions": PANEL_EX}

    # score 行列 (抽出ごとに seed × 行)
    S, scorers = {}, {}
    for e in EXS:
        base = None
        mats = []
        for s in SEEDS:
            x = pd.read_parquet(D / e / f"scores_s{s}.parquet")
            if base is None:
                base = x[["qid", "pidx"]]
            assert (x["qid"].to_numpy() == base["qid"].to_numpy()).all() and (x["pidx"].to_numpy() == base["pidx"].to_numpy()).all()
            mats.append(x["s"].to_numpy())
        S[e] = np.stack(mats)
        for p, exs in PANEL_EX.items():
            if e in exs:
                scorers[(p, e)] = FastScorer(base, q, p, cover[p], ex)

    # identity: 単体 seed の rr = 候補表 → eval の経路
    ident = {}
    for (p, e), sc in scorers.items():
        for s in (0, 7, 19):
            c = pd.read_parquet(D / e / f"cands_s{s}.parquet")
            ref = natural_table(q, ranks_from_candidates(c, q, p, cover[p], declared), cover[p], p)["rr"].to_numpy()
            n = int((np.abs(sc.rr(S[e][s]) - ref) > 1e-12).sum())
            ident[f"{p}:{e}:{s}"] = n
            assert n == 0, f"高速採点が eval の経路と {n} 分子で不一致 ({p}:{e}:{s})"
    res["identity_fast_vs_eval_mismatch"] = ident
    # A' (own_cands) との再現: seed 0-4 の J-alt MRR (LightGBM の再現性の記録)
    rep = {}
    for s in range(5):
        for e in EXS:
            c = pd.read_parquet(P008 / f"own_cands/{e}/cands_s{s}.parquet")
            ref = natural_table(q, ranks_from_candidates(c, q, "J-alt", cover["J-alt"], declared), cover["J-alt"], "J-alt")["rr"]
            rep[f"{e}:{s}"] = {"own_cands": float(ref.mean()), "v3": float(scorers[("J-alt", e)].rr(S[e][s]).mean())}
    res["reproduce_aprime"] = rep

    def mrr(panel, subset) -> float:
        """seed 集合の score 平均 (1 本ならその seed) の MRR を panel の抽出で平均。"""
        return float(np.mean([scorers[(panel, e)].rr(S[e][list(subset)].mean(0)).mean() for e in PANEL_EX[panel]]))

    for p in PANEL_EX:
        single = {s: mrr(p, [s]) for s in SEEDS}
        sv = np.array(list(single.values()))
        diffs1 = [single[x] - single[y] for x, y in itertools.combinations(SEEDS, 2)]
        groups = [list(range(i, i + 5)) for i in range(0, 20, 5)]
        g5 = [mrr(p, g) for g in groups]
        diffs5_fixed = [g5[i] - g5[j] for i, j in itertools.combinations(range(4), 2)]
        diffs5_spec = [g5[0] - g5[1], g5[2] - g5[3]]
        g3 = [mrr(p, list(range(i, i + 3))) for i in (0, 5, 10, 15)]   # 3 本平均 (提出 NB の seed 0-2 型)
        rand5, rand_lv = [], []
        for _ in range(N_RANDOM):
            perm = rng.permutation(20)
            x, y = mrr(p, perm[:5]), mrr(p, perm[5:10])
            rand5.append(x - y)
            rand_lv += [x, y]
        rand1 = []
        for _ in range(N_RANDOM):   # 同じ乱数規則で 1 本ずつの差も (比較用)
            i, j = rng.choice(20, 2, replace=False)
            rand1.append(single[i] - single[j])
        r = {"single": {"by_seed": single, "mean": float(sv.mean()), "sd": float(sv.std(ddof=1)),
                        "floor_rms_all_pairs": rms(diffs1), "n_pairs": len(diffs1),
                        "floor_rms_first5_pairs": rms([single[x] - single[y] for x, y in itertools.combinations(range(5), 2)])},
             "bag5": {"groups": {f"{g[0]}-{g[-1]}": v for g, v in zip(groups, g5)}, "mean": float(np.mean(g5)),
                      "floor_rms_fixed_6pairs": rms(diffs5_fixed), "floor_rms_spec_2pairs": rms(diffs5_spec),
                      "diffs_spec": diffs5_spec,
                      "random": {"n": N_RANDOM, "rms": rms(rand5), "abs_q50": float(np.quantile(np.abs(rand5), .5)),
                                 "abs_q90": float(np.quantile(np.abs(rand5), .9)), "abs_q95": float(np.quantile(np.abs(rand5), .95)),
                                 "level_mean": float(np.mean(rand_lv)), "level_sd": float(np.std(rand_lv, ddof=1))}},
             "bag3": {"groups": {f"{i}-{i + 2}": v for i, v in zip((0, 5, 10, 15), g3)}, "mean": float(np.mean(g3))},
             "single_random_pairs_rms": rms(rand1)}
        r["level_bag5_minus_single"] = r["bag5"]["random"]["level_mean"] - r["single"]["mean"]
        r["level_bag3_minus_single"] = r["bag3"]["mean"] - r["single"]["mean"]
        res[p] = r
        print(p, json.dumps({"single_floor": round(r["single"]["floor_rms_all_pairs"], 4), "single_sd": round(r["single"]["sd"], 4),
                             "bag5_floor_fixed": round(r["bag5"]["floor_rms_fixed_6pairs"], 4),
                             "bag5_floor_random": round(r["bag5"]["random"]["rms"], 4),
                             "mrr_single": round(r["single"]["mean"], 4), "mrr_bag3": round(r["bag3"]["mean"], 4),
                             "mrr_bag5": round(r["bag5"]["random"]["level_mean"], 4)}), flush=True)
    json.dump(res, open(out / "floor_v3.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
