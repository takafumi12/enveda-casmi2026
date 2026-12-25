#!/usr/bin/env python3
"""PROP-055 設計段 (設計レビュー B2): 2×2 の交互作用 I の検出力を、仮定 (√2 倍) から既存の seed の実測に置き換える。学習はしない。

自前の組 (S): 既存の旧 ranker (ranker_floor_v3 の A_s0-19 = A'v3 と同じ学習、4 組の 5 本平均) で、J-alt の
  d_b = rr(A-pos の J 特徴) − rr(ctl の J 特徴) (3 抽出の分子ごとの平均、p049 の R-b と同じ経路) を組 b ごとに出す。
  I の帰無の形 = d_b − d_b' (ranker を替えても合わせ直しの効き目が 0 のときの I)。これの分子ごとの差で
  gate_power の規則 (CI 下端 > 0 / CI 上端 < X) を当てる。新 ranker は学習行の 9% だけが違うので seed の組替えより
  churn は小さい見込み → この形は保守側。
  churn の形 = rr(A-pos, 組 b) − rr(A-pos, 組 b') (S11 − S10 の帰無の形)。
R1 の組 (R): seed の model が無い (学習は承認後) ので、R1 − R0 の J-alt の分子ごとの差 (p017-judge の strata) を形の代用にする。
出力: experiments/evidence/p055-design/power.json
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p055_power.py
"""
import itertools
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from gate_power import power  # noqa: E402
from p011_common import CandExporter  # noqa: E402

P = os.path.join(ROOT, "data/processed")
EV = os.path.join(ROOT, "experiments/evidence/p055-design")
TAGS = ["t0", "t101", "t102"]
BAGS = {"b0": range(0, 5), "b1": range(5, 10), "b2": range(10, 15), "b3": range(15, 20)}
DELTAS = [0.0, 0.0005, 0.0009, 0.0015]
NSIM = 2000


def ci_upper_below(d, x, n_sim=NSIM, seed=0):
    """帰無の形 (中心化) で、正規近似の CI 上端 < x となる確率 (= 「打ち消しの上限が x 未満」と言える確率)。"""
    d = np.asarray(d, float) - np.mean(d)
    rng = np.random.default_rng(seed)
    n = len(d)
    ok = 0
    for _ in range(n_sim):
        s = d[rng.integers(0, n, n)]
        ok += (s.mean() + 1.96 * s.std(ddof=1) / np.sqrt(n)) < x
    return ok / n_sim


def main():
    os.makedirs(EV, exist_ok=True)
    q = pd.read_parquet(os.path.join(P, "p002/queries.parquet")).set_index("qid")
    ex = CandExporter()
    srcs, j_keys = baseline_sources()
    cover = coverage_keys(srcs, j_keys, "J-alt")[0]
    declared = {s.name for s in srcs}
    models = {s: lgb.Booster(model_file=os.path.join(P, f"ranker_floor_v3/models/A_s{s}.txt")) for s in range(20)}
    cols = models[0].feature_name()
    rr = {}                                            # rr[(var, bag)] = 分子ごとの J-alt rr (3 抽出平均)
    for var in ["ctl", "apos"]:
        per = {b: [] for b in BAGS}
        for tag in TAGS:
            f = pd.read_parquet(os.path.join(P, f"p049/feat/{var}/{tag}.parquet"))
            pr = {s: m.predict(f[cols], num_iteration=m.best_iteration) for s, m in models.items()}
            for b, ss in BAGS.items():
                c = ex.export(f, np.mean([pr[s] for s in ss], 0), ["J-alt"])
                r = ranks_from_candidates(c, q, "J-alt", cover, declared)
                per[b].append(natural_table(q, r, cover, "J-alt")["rr"])
            print(var, tag, "done", flush=True)
        for b in BAGS:
            rr[(var, b)] = pd.concat(per[b], axis=1).mean(1)
    # 組 b0 = A'v3 run1 と同じ seed → p049 の rb_apos_mean − rb_ctl_mean と一致するはず (identity)
    pm = pd.read_parquet(os.path.join(ROOT, "experiments/evidence/p049-g0/per_molecule.parquet"))
    pm = pm[pm["set"] == "J-alt"]
    d0 = (rr[("apos", "b0")] - rr[("ctl", "b0")]).reindex(pm.index)
    ref = pm["rb_apos_mean"] - pm["rb_ctl_mean"]
    idmax = float((d0 - ref).abs().max())
    assert idmax < 1e-12, f"組 b0 が p049 の R-b と一致しない (max {idmax})"
    d = {b: (rr[("apos", b)] - rr[("ctl", b)]) for b in BAGS}
    out = {"identity_b0_vs_p049_max_abs": idmax, "S10_minus_S00_by_bag": {b: float(v.mean()) for b, v in d.items()},
           "n_mol": int(len(d["b0"])), "nonzero_by_bag": {b: int((v != 0).sum()) for b, v in d.items()}, "pairs": {}}
    rows = []
    for a, b in itertools.combinations(BAGS, 2):
        inull = (d[a] - d[b]).to_numpy()
        churn = (rr[("apos", a)] - rr[("apos", b)]).to_numpy()
        rho = float(np.corrcoef(d[a], d[b])[0, 1])
        e = {"rho_d": rho, "I_null_mean": float(inull.mean()), "I_null_sd": float(inull.std(ddof=1)),
             "I_null_se": float(inull.std(ddof=1) / np.sqrt(len(inull))), "I_null_nonzero": int((inull != 0).sum()),
             "churn_mean": float(churn.mean()), "churn_se": float(churn.std(ddof=1) / np.sqrt(len(churn))),
             "power_I_ci_lower_gt0": {str(x): float(power(inull, x, n_sim=NSIM)["pass_prob"]) for x in DELTAS},
             "p_upper_below_0019": ci_upper_below(inull, 0.0019), "p_upper_below_0010": ci_upper_below(inull, 0.0010)}
        out["pairs"][f"{a}-{b}"] = e
        rows.append(e)
        print(a, b, json.dumps(e), flush=True)
    keys = ["rho_d", "I_null_se", "churn_se", "p_upper_below_0019", "p_upper_below_0010"]
    out["median_over_pairs"] = {k: float(np.median([r[k] for r in rows])) for k in keys}
    out["median_power_I"] = {str(x): float(np.median([r["power_I_ci_lower_gt0"][str(x)] for r in rows])) for x in DELTAS}
    # R の組: R1 − R0 の J-alt の分子ごとの差 (p017-judge) を形の代用に
    s = json.load(open(os.path.join(ROOT, "experiments/strata/p017-judge.json")))["panels"]["J-alt"]["mol"]
    dr = np.asarray(s["d"], float)
    out["R_proxy"] = {"source": "experiments/strata/p017-judge.json J-alt mol.d (R1 − R0、5 本平均)",
                      "n": int(len(dr)), "nonzero": int((dr != 0).sum()), "sd": float(dr.std(ddof=1)),
                      "se": float(dr.std(ddof=1) / np.sqrt(len(dr))),
                      "power_ci_lower_gt0": {str(x): float(power(dr, x, n_sim=NSIM)["pass_prob"])
                                             for x in [0.0, 0.0003, 0.0005, 0.001]},
                      "p_harm_false_close": float(ci_upper_below(dr, 0.0))}   # CI 上端 < 0 の偽の閉じ (δ = 0)
    json.dump(out, open(os.path.join(EV, "power.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["median_over_pairs", "median_power_I", "R_proxy"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
