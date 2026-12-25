#!/usr/bin/env python3
"""PROP-011 §3 の判定 (事前登録) を arm ごとに出す。eval_panels.py と同じ関数 (casmi.evalv2) で rr を作り、以下を追加する:

  床      : 同一 arm の ranker seed 対 (10 組) の「3 抽出平均 J-alt MRR の差」の RMS (p005-noise-floor-v2 と同じ単位)。
            tie 閾値 = 2 × max(A' の床 0.0015, arm の床)
  J-alt   : seed i 同士の paired 差 (3 抽出平均) を seed 5 本で平均。CI = seed 平均した分子ごとの差の bootstrap
  J-c1    : t0 の seed 5 本の rr を分子ごとに平均した 1 本の paired 差と CI。損益分岐 w* = Δalt / (Δalt − Δc1) (Δc1 < 0 のとき。
            class 1 の比率が w* を超えると損) を分子 bootstrap で CI
  J-np    : J-c1 と同じ単位
  層      : J-alt を (i) G0-① の主の対象 (被覆内・lvmax > 0・lib 最良 ≠ 正解・FPNet が正解を上) / (ii) lvmax = 0 /
            (iii) それ以外 に分け、抽出ごとに分子の層を決めて paired 差 (seed 平均) を出す (機序の記録、採否には使わない)
  bag     : seed 5 本の score 平均 1 本の J-alt MRR (記録のみ — B2)

  .venv/bin/python scripts/p011_judge.py --arm B12:data/processed/p011/B12_cands --base data/processed/p008/own_cands \
      --feat-prefix own --out experiments/evidence/p011-b12/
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

from casmi.evalv2 import boot_ci, coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import P008, CandExporter  # noqa: E402
from p011_gate0 import mol_table  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
EXS = ["t0", "t101", "t102"]
FLOOR_APRIME = 0.0015
NB = 2000


def rr_table(cdir: Path, q, panel, cover, declared, exs) -> dict:
    out = {}
    for e in exs:
        for s in SEEDS:
            c = pd.read_parquet(cdir / e / f"cands_s{s}.parquet")
            out[(e, s)] = natural_table(q, ranks_from_candidates(c, q, panel, cover, declared), cover, panel)["rr"]
    return out


def floor_rms(rr: dict) -> float:
    m = {s: np.mean([rr[(e, s)].mean() for e in EXS]) for s in SEEDS}
    return float(np.sqrt(np.mean([(m[a] - m[b]) ** 2 for a, b in itertools.combinations(SEEDS, 2)])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="名前:候補表 dir")
    ap.add_argument("--base", required=True, help="候補表 dir (A')")
    ap.add_argument("--feat-prefix", default="own", help="層 (i)-(iii) の定義に使う特徴表 (base 側の FPNet)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    name, adir = a.arm.split(":", 1)
    adir, bdir = Path(adir), Path(a.base)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    q = CandExporter().q.set_index("qid")
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    cov = {p: coverage_keys(srcs, j_keys, p)[0] for p in ["J-alt", "J-c1", "J-np"]}
    res = {"arm": name, "arm_dir": str(adir), "base_dir": str(bdir)}

    # ---- J-alt
    ra = rr_table(adir, q, "J-alt", cov["J-alt"], declared, EXS)
    rb = rr_table(bdir, q, "J-alt", cov["J-alt"], declared, EXS)
    fl_arm, fl_base = floor_rms(ra), floor_rms(rb)
    tie = 2 * max(FLOOR_APRIME, fl_arm)
    d_seed = {s: pd.concat([ra[(e, s)] - rb[(e, s)] for e in EXS], axis=1).mean(axis=1) for s in SEEDS}
    d = pd.concat(d_seed.values(), axis=1).mean(axis=1)
    by_ex = {e: float(np.mean([(ra[(e, s)] - rb[(e, s)]).mean() for s in SEEDS])) for e in EXS}
    jalt = {"n_mol": int(len(d)), "arm_mrr": float(np.mean([v.mean() for v in ra.values()])),
            "base_mrr": float(np.mean([v.mean() for v in rb.values()])), "diff": float(d.mean()),
            "diff_ci": boot_ci(d.to_numpy(), rng), "diff_by_seed": {s: float(v.mean()) for s, v in d_seed.items()},
            "diff_by_extraction": by_ex, "floor_arm": fl_arm, "floor_base_recomputed": fl_base, "tie_threshold": tie,
            "arm_seed_sd": float(np.std([np.mean([ra[(e, s)].mean() for e in EXS]) for s in SEEDS], ddof=1))}
    res["J-alt"] = jalt

    # ---- J-c1 / J-np (t0、seed 平均の 1 本)
    side = {}
    for p in ["J-c1", "J-np"]:
        xa = pd.concat(rr_table(adir, q, p, cov[p], declared, ["t0"]).values(), axis=1)
        xb = pd.concat(rr_table(bdir, q, p, cov[p], declared, ["t0"]).values(), axis=1)
        dp = xa.mean(axis=1) - xb.mean(axis=1)
        side[p] = dp
        res[p] = {"n_mol": int(len(dp)), "arm_mrr": float(xa.mean(axis=1).mean()), "base_mrr": float(xb.mean(axis=1).mean()),
                  "diff": float(dp.mean()), "diff_ci": boot_ci(dp.to_numpy(), rng),
                  "diff_by_seed": {s: float((xa.iloc[:, i] - xb.iloc[:, i]).mean()) for i, s in enumerate(SEEDS)}}
    # 損益分岐 w* (R-2 B2: 象限ごとに定義)。class 1 比率 w での期待差 = w·Δc1 + (1 − w)·Δc2 = 0 の w = Δc2 / (Δc2 − Δc1)。
    #   象限 c2_gain_c1_loss: w < w* で B が得 (PROP-004 と同じ向き) / c2_loss_c1_gain: w > w* で B が得 (逆向き)
    #   class 2 側の基準は 3 つ: J-alt 自然被覆 / J-alt 固定被覆 (A' の被覆内の差) / J-np (J-c1 と同じ構造 — group で対にして同時 bootstrap)
    covered_alt = natural_table(q, pd.Series(0, index=d.index), cov["J-alt"], "J-alt")["covered"].to_numpy()
    jc1 = side["J-c1"]
    g_c1 = q.loc[jc1.index, "group_id"].to_numpy()
    jnp = side["J-np"]
    g_np = q.loc[jnp.index, "group_id"].to_numpy()
    c1_by_g = pd.Series(jc1.to_numpy(), index=g_c1)
    assert set(g_np) <= set(g_c1), "J-np の構造が J-c1 に無い"

    def be(c2, c1):
        if np.sign(c2) == np.sign(c1) or c2 == 0 or c1 == 0:
            return np.nan, ("both_gain" if c2 > 0 and c1 > 0 else "both_loss" if c2 < 0 and c1 < 0 else "zero")
        return c2 / (c2 - c1), ("c2_gain_c1_loss" if c2 > 0 else "c2_loss_c1_gain")

    def be_ci(sampler, point_q):
        ws, same = [], 0
        for _ in range(NB):
            c2, c1 = sampler()
            w, qd = be(c2, c1)
            if qd == point_q:
                same += 1
                ws.append(w)
        ci = [float(np.quantile(ws, .025)), float(np.quantile(ws, .975))] if ws else [float("nan")] * 2
        return ci, same / NB

    dc = jc1.to_numpy()
    bases = {"jalt_natural": d.to_numpy(), "jalt_fixed": d.to_numpy()[covered_alt]}
    res["wstar"] = {"note": "w* = Δc2 / (Δc2 − Δc1)。quadrant c2_gain_c1_loss は class 1 比率 < w* で B が得、c2_loss_c1_gain は > w* で B が得。"
                            "frac_same_quadrant = bootstrap で点推定と同じ象限に入った割合 (CI はその標本だけ)"}
    for k, x in bases.items():
        w, qd = be(x.mean(), dc.mean())
        ci, fr = be_ci(lambda: (x[rng.integers(0, len(x), len(x))].mean(), dc[rng.integers(0, len(dc), len(dc))].mean()), qd)
        res["wstar"][k] = {"point": w, "quadrant": qd, "ci": ci, "frac_same_quadrant": fr, "d_c2": float(x.mean()), "d_c1": float(dc.mean())}
    xn, yn = jnp.to_numpy(), c1_by_g.reindex(g_np).to_numpy()
    w, qd = be(xn.mean(), yn.mean())

    def samp_np():
        i = rng.integers(0, len(xn), len(xn))
        return xn[i].mean(), yn[i].mean()
    ci, fr = be_ci(samp_np, qd)
    res["wstar"]["jnp_paired_250"] = {"point": w, "quadrant": qd, "ci": ci, "frac_same_quadrant": fr,
                                      "d_c2": float(xn.mean()), "d_c1": float(yn.mean()), "note": "J-c1 を J-np と同じ 250 構造に限り、構造で対にして bootstrap"}

    # ---- 判定 (§3)
    c1_ci = res["J-c1"]["diff_ci"]
    np_ci = res["J-np"]["diff_ci"]
    cond1 = jalt["diff_ci"][0] > 0 and jalt["diff"] >= tie
    cond2 = not (np_ci[1] < 0)   # 有意に逆符号 (負) でない
    w0 = res["wstar"]["jalt_natural"]
    cond3 = (c1_ci[0] <= 0 <= c1_ci[1]) or c1_ci[0] > 0 or (w0["quadrant"] == "c2_gain_c1_loss" and w0["ci"][0] >= 0.5)
    res["judge"] = {"cond1_jalt": cond1, "cond2_jnp": cond2, "cond3_jc1_noninferior": cond3,
                    "verdict_preA2": ("positive" if cond1 and cond2 and cond3 else
                                      "rejected" if jalt["diff_ci"][1] < 0 else "tie"),
                    "note": "A'' 上の符号一致 (§3) は別に確認。J-c1 は t0 のみ (3 抽出は未構築 — 要確認)"}

    # ---- 層 (i)-(iii)
    lay = {}
    for e in EXS:
        f = pd.read_parquet(P008 / (a.feat_prefix if e == "t0" else f"{a.feat_prefix}_rs{e[1:]}") / "features_molecule.parquet",
                            columns=["qid", "pidx", "is_truth", "lib_max", "fp_ll_mean_rk"])
        f = f[f["qid"].isin(q.index[q["set"] == "J-alt"])]
        m = mol_table(f).reindex(q.index[q["set"] == "J-alt"])
        covered = natural_table(q, pd.Series(0, index=m.index), cov["J-alt"], "J-alt")["covered"]
        layer = np.where(m["target"].fillna(False).astype(bool) & covered, "i",
                         np.where(m["lvmax"].fillna(0) <= 0, "ii", "iii"))
        de = pd.concat([ra[(e, s)] - rb[(e, s)] for s in SEEDS], axis=1).mean(axis=1)
        lay[e] = pd.DataFrame({"layer": layer, "d": de.reindex(m.index).to_numpy()}, index=m.index)
    L = pd.concat(lay.values(), keys=EXS, names=["extraction", "qid"]).reset_index()
    res["layers"] = {}
    for k, g in L.groupby("layer"):
        mol = g.groupby("qid")["d"].mean()   # 分子クラスタ (抽出で層が変わる分子は各抽出の値を使う)
        res["layers"][k] = {"n_units": int(len(g)), "n_mol_avg": float(len(g) / len(EXS)),
                            "diff_mean": float(g["d"].mean()), "sum_contrib_per1500": float(g["d"].sum() / len(EXS) / 1500),
                            "diff_ci_mol": boot_ci(mol.to_numpy(), rng)}

    # ---- bag (記録のみ)
    bag = {}
    ex = CandExporter()
    for e in EXS:
        sc = [pd.read_parquet(adir / e / f"scores_s{s}.parquet") for s in SEEDS] if (adir / e / "scores_s0.parquet").exists() else None
        if not sc:
            break
        base = sc[0][["qid", "pidx"]].copy()
        for x in sc[1:]:
            assert (x["qid"].to_numpy() == base["qid"].to_numpy()).all() and (x["pidx"].to_numpy() == base["pidx"].to_numpy()).all()
        s_bag = np.mean([x["s"].to_numpy() for x in sc], axis=0)
        c = ex.export(base, s_bag, ["J-alt"])
        bag[e] = float(natural_table(q, ranks_from_candidates(c, q, "J-alt", cov["J-alt"], declared),
                                     cov["J-alt"], "J-alt")["rr"].mean())
    if bag:
        res["bag_jalt"] = {"by_extraction": bag, "mean": float(np.mean(list(bag.values()))),
                           "single_seed_mean": jalt["arm_mrr"], "note": "記録のみ (判定は単体 seed 同士)"}
    json.dump(res, open(out / "judge.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ["J-alt", "J-c1", "J-np", "wstar", "judge"]}, ensure_ascii=False, default=float)[:3000])
    print(json.dumps(res["layers"], ensure_ascii=False), json.dumps(res.get("bag_jalt"), ensure_ascii=False))


if __name__ == "__main__":
    main()
