#!/usr/bin/env python3
"""gate の通過確率を「計算」する (見積もりを推論でなく計算に — infra-forecast-calibration)。

分子ごとの差 d (strata json の panels[p].mol.d、または parquet の 1 列) を **中心化** (平均 0 = 帰無) してから、
期待効果 δ を分子に足し (一様、または層ごとに指定)、gate の規則を bootstrap で n_sim 回当てはめる。
  1 回の模擬: 分子を復元抽出 (--half なら先に半数を非復元で選ぶ) → 平均 m と CI (正規近似 m ± 1.96·sd/√n、
  --inner-boot B なら分子 bootstrap の 2.5% 点) → 規則 (CI 下端 > 0、かつ m ≥ --min-diff) を満たすか
出力: δ での通過確率と、δ = 0 のときの偽通過率 (どちらも模擬の割合と二項 SE)。

  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/gate_power.py --mol-parquet experiments/evidence/p018-g0/g01_per_molecule.parquet \\
      --col trans --delta 0.015
  ... --strata experiments/strata/p016-judge.json --panel J-alt --delta 0.004 --min-diff 0.0036
  層別の δ: --delta-by '{"timsTOF 参照あり": 0.002, "なし": 0.006}' --layer-axis tims_ref (層は strata_v1_t0.parquet)
python から: from gate_power import power
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def power(d: np.ndarray, delta: float | np.ndarray = 0.0, half: bool = False, min_diff: float = 0.0,
          n_sim: int = 4000, inner_boot: int = 0, seed: int = 0) -> dict:
    """d: 分子ごとの差 (観測)。delta: スカラーか分子ごとの配列 (層別の δ)。返り値: 通過確率と SE。"""
    d = np.asarray(d, float)
    assert len(d) >= 10 and np.isfinite(d).all(), "分子の差が少ないか非有限"
    base = d - d.mean()                                  # 帰無 (平均 0) の形を保つ
    eff = base + (np.broadcast_to(delta, d.shape) if np.ndim(delta) else delta)
    rng = np.random.default_rng(seed)
    n = len(d) // 2 if half else len(d)
    ok = 0
    for _ in range(n_sim):
        pop = eff[rng.choice(len(d), n, replace=False)] if half else eff
        x = pop[rng.integers(0, len(pop), n)]
        m = x.mean()
        if inner_boot:
            bm = x[rng.integers(0, n, (inner_boot, n))].mean(1)
            lo = np.quantile(bm, 0.025)
        else:
            lo = m - 1.96 * x.std(ddof=1) / np.sqrt(n)
        ok += (lo > 0) and (m >= min_diff)
    p = ok / n_sim
    return {"pass_prob": p, "se": float(np.sqrt(p * (1 - p) / n_sim)), "n_mol_used": n, "n_sim": n_sim,
            "sd_d": float(d.std(ddof=1)), "se_mean": float(d.std(ddof=1) / np.sqrt(n))}


def load_d(a) -> tuple[np.ndarray, np.ndarray]:
    if a.strata:
        m = json.load(open(a.strata))["panels"][a.panel]["mol"]
        assert "d" in m, f"{a.strata} の {a.panel} に分子ごとの差 (mol.d) が無い (paired の strata json を渡す)"
        return np.asarray(m["qid"]), np.asarray(m["d"], float)
    t = pd.read_parquet(a.mol_parquet)
    qcol = "qid" if "qid" in t.columns else t.columns[0]
    return t[qcol].to_numpy(), t[a.col].to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata")
    ap.add_argument("--panel", default="J-alt")
    ap.add_argument("--mol-parquet")
    ap.add_argument("--col", default="d")
    ap.add_argument("--delta", type=float, default=0.0, help="一様な期待効果")
    ap.add_argument("--delta-by", default=None, help='層ごとの δ (JSON)。--layer-axis の層名をキーに')
    ap.add_argument("--layer-axis", default="tims_ref")
    ap.add_argument("--half", action="store_true", help="分子を半分にした gate")
    ap.add_argument("--min-diff", type=float, default=0.0, help="規則の大きさの条件 (例 2 × 床)")
    ap.add_argument("--n-sim", type=int, default=4000)
    ap.add_argument("--inner-boot", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    q, d = load_d(a)
    delta = a.delta
    if a.delta_by:
        lay = pd.read_parquet(ROOT / "data/processed/strata/strata_v1_t0.parquet")[a.layer_axis].reindex(q)
        assert lay.notna().all(), f"層 {a.layer_axis} が無い分子がある (strata_v1_t0 は J の分子だけ)"
        delta = lay.map(json.loads(a.delta_by)).fillna(0.0).to_numpy(float)
    kw = dict(half=a.half, min_diff=a.min_diff, n_sim=a.n_sim, inner_boot=a.inner_boot)
    r = {"input": a.strata or a.mol_parquet, "col_or_panel": a.panel if a.strata else a.col, "n_mol": int(len(d)),
         "observed_mean": float(d.mean()), "delta": a.delta if not a.delta_by else json.loads(a.delta_by),
         "rule": {"ci_lower_gt0": True, "min_diff": a.min_diff, "half": a.half,
                  "ci": f"inner bootstrap {a.inner_boot}" if a.inner_boot else "正規近似"},
         "power": power(d, delta, **kw), "false_pass_at_delta0": power(d, 0.0, **kw)}
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
