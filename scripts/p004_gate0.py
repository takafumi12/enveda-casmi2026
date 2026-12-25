#!/usr/bin/env python3
"""PROP-004 ① gate 0: class 1 で library 優先 (M1) にしたときの損益分岐 w* (既存の A v2 出力の並べ替えのみ)。

M1(τ): 分子の窓内 lib_max (候補の lib_max の最大) ≥ τ なら library 単独の順位、それ以外は A v2 の順位。
  library 単独の順位 = 候補を lib_max 降順・同点は pidx 昇順 (PROP-002 の library 単独 0.905 と同じ定義)。
  感度として同点を A のスコアで割る版 (lib_tiebreakA) も出す (判定には使わない)。
τ grid は事前固定 {0.70, 0.75, 0.80, 0.85, 0.90, 0.95} (PROP-004 §2 #1)。
主の対: 同じ 250 構造の 2 モード (J-c1 の np 部分 = class 1 モード / J-np = class 2 モード)。
  Δc1 = MRR(M1) − MRR(A) on J-c1np250、Δc2 = 同 on J-np、w* = −Δc2 / (Δc1 − Δc2)。
  定義域 (R-2 S4): Δc1 ≤ 0 なら w* = 未定義 (どの比率でも得しない、"undef_c1_nogain")、Δc2 ≥ 0 なら w* = 0。
  CI は 250 構造を同じ index で再標本化する paired bootstrap (B = 2000) — Δc1・Δc2・w* を同じ標本で計算。
副: J-c1 全 271、J-alt (Δalt と J-alt を c2 側にした w*_alt)。
oracle (参考、gate に使わない — R-2 C1): class 1 モードは分子ごとに library と A の良い方、class 2 モードは A。
A の seed 0 / 1 / 2 それぞれと、3 seed 平均の reciprocal rank で計算する。

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p004_gate0.py --out experiments/evidence/p004-gate0/
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
P002 = ROOT / "data" / "processed" / "p002"
TAUS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
SEEDS = [0, 1, 2]
NB = 2000
RNG_SEED = 20261003


def rr(rank: np.ndarray) -> np.ndarray:
    return np.where((rank >= 1) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def truth_rank(d: pd.DataFrame, keys: list[str], asc: list[bool]) -> pd.Series:
    d = d.sort_values(["qid"] + keys, ascending=[True] + asc)
    pos = d.groupby("qid").cumcount() + 1
    return pos[d["is_truth"].to_numpy()].groupby(d.loc[d["is_truth"], "qid"]).min()


def wstar(dc1: float, dc2: float) -> tuple[float, str]:
    if dc1 <= 0:
        return float("nan"), "undef_c1_nogain"
    if dc2 >= 0:
        return 0.0, "c2_nolos"
    return float(-dc2 / (dc1 - dc2)), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    fm = pd.read_parquet(P002 / "features_molecule.parquet", columns=["qid", "pidx", "is_truth", "lib_max"])
    panels = ["J-c1", "J-np", "J-alt"]
    fm = fm[fm["qid"].str.split(":").str[0].isin(panels)]
    all_q = {p: q.index[q["set"] == p] for p in panels}
    # 分子の gate 変数 = 窓内 lib_max の最大 (候補 0 の分子は特徴表に無い → -inf で A 側 = rank 0 のまま)
    mol_libmax = fm.groupby("qid")["lib_max"].max()
    for p in panels:
        n_in = mol_libmax.reindex(all_q[p]).notna().sum()
        assert n_in >= len(all_q[p]) - 5, f"{p}: 特徴表に無い分子が多すぎる ({len(all_q[p]) - n_in})"
    assert (mol_libmax.reindex(all_q["J-c1"]) > 0).mean() > 0.9, "J-c1 の lib_max がほぼ 0 — 配線を確認"
    lib_rank = truth_rank(fm, ["lib_max", "pidx"], [False, True])

    # A の順位 (seed 別) と、同点を A スコアで割る library 順位
    a_rank, lib_rank_tbA = {}, {}
    for s in SEEDS:
        r = pd.read_parquet(P002 / "ranker" / f"ranks_s{s}.parquet")["rank_full"]
        a_rank[s] = r
        sc = pd.read_parquet(P002 / "ranker" / f"scores_s{s}.parquet", columns=["unit", "pidx", "s"])
        sc = sc[sc["unit"].str.split(":").str[0].isin(panels)].rename(columns={"unit": "qid"})
        d = fm.merge(sc, on=["qid", "pidx"], how="left")
        assert d["s"].notna().all(), f"seed {s}: A スコアの欠損 {d['s'].isna().sum()}"
        lib_rank_tbA[s] = truth_rank(d, ["lib_max", "s", "pidx"], [False, False, True])

    def vec(series, idx):
        return series.reindex(idx).fillna(0).to_numpy()

    # 250 構造の対応: J-c1 の np 部分 (query_lib = enveda-np-examples) と J-np を molecule_id で
    jc1 = q.loc[all_q["J-c1"]]
    jc1np = jc1[jc1["query_lib"] == "enveda-np-examples"]
    mids = sorted(jc1np["molecule_id"])
    assert sorted(q.loc[all_q["J-np"], "molecule_id"]) == mids and len(mids) == 250, "J-np と J-c1 の np 部分が一致しない"
    idx_c1 = pd.Index(["J-c1:" + m for m in mids])
    idx_np = pd.Index(["J-np:" + m for m in mids])
    rng = np.random.default_rng(RNG_SEED)
    bidx = rng.integers(0, 250, (NB, 250))
    idx_alt = all_q["J-alt"]
    bidx_alt = rng.integers(0, len(idx_alt), (NB, len(idx_alt)))
    idx_c1all = all_q["J-c1"]
    bidx_c1all = rng.integers(0, len(idx_c1all), (NB, len(idx_c1all)))

    def rr_sets(variant: str):
        """seed 別 + 3 seed 平均の (A の rr, library の rr) を panel ごとに返す。"""
        res = {}
        for key in SEEDS + ["mean"]:
            ss = SEEDS if key == "mean" else [key]
            res[key] = {}
            for name, idx in [("c1np", idx_c1), ("np", idx_np), ("alt", idx_alt), ("c1all", idx_c1all)]:
                ra = np.mean([rr(vec(a_rank[s], idx)) for s in ss], axis=0)
                if variant == "lib":
                    rl = np.repeat(rr(vec(lib_rank, idx))[None], len(ss), 0).mean(0)
                else:
                    rl = np.mean([rr(vec(lib_rank_tbA[s], idx)) for s in ss], axis=0)
                # M1 の rr は seed ごとに作って平均 (switch 判定は seed 非依存)
                res[key][name] = {"A_parts": [rr(vec(a_rank[s], idx)) for s in ss],
                                  "L_parts": [rr(vec(lib_rank if variant == "lib" else lib_rank_tbA[s], idx))
                                              for s in ss],
                                  "A": ra, "L": rl, "g": vec(mol_libmax, idx)}
        return res

    report = {"taus": TAUS, "n": {"c1np": 250, "np": 250, "alt": len(idx_alt), "c1all": len(idx_c1all)},
              "B": NB, "variants": {}}
    for variant in ["lib", "lib_tiebreakA"]:
        R = rr_sets(variant)
        vres = {}
        for key in SEEDS + ["mean"]:
            P = R[key]
            kres = {"A_mrr": {k: float(P[k]["A"].mean()) for k in P},
                    "lib_only_mrr": {k: float(P[k]["L"].mean()) for k in P}, "tau": {}}
            # oracle (参考): class 1 モードは分子ごと max(lib, A)、class 2 モードは A (Δ = 0)
            orc = np.mean([np.maximum(a_, l_) for a_, l_ in zip(P["c1np"]["A_parts"], P["c1np"]["L_parts"])], 0)
            kres["oracle"] = {"c1np_mrr": float(orc.mean()), "dc1": float((orc - P["c1np"]["A"]).mean()),
                              "dc2": 0.0, "wstar": 0.0}
            for tau in TAUS:
                d = {}
                for k in P:
                    sw = P[k]["g"] >= tau
                    m1 = np.mean([np.where(sw, l_, a_) for a_, l_ in zip(P[k]["A_parts"], P[k]["L_parts"])], 0)
                    d[k] = m1 - P[k]["A"]
                    d[k + "_switch"] = float(sw.mean())
                dc1, dc2, dalt, dc1all = (float(d[k].mean()) for k in ["c1np", "np", "alt", "c1all"])
                ws, ws_case = wstar(dc1, dc2)
                ws_alt, ws_alt_case = wstar(dc1, dalt)
                bc1, bc2 = d["c1np"][bidx].mean(1), d["np"][bidx].mean(1)
                bws = np.array([wstar(x, y)[0] for x, y in zip(bc1, bc2)])
                n_undef = int(np.isnan(bws).sum())
                # 未定義 (Δc1 ≤ 0) は「どの比率でも得しない」= w* = +∞ 側として分位を取る
                bws_f = np.where(np.isnan(bws), np.inf, bws)
                balt = d["alt"][bidx_alt].mean(1)
                kres["tau"][f"{tau:.2f}"] = {
                    "dc1_c1np": dc1, "dc1_c1np_ci": [float(np.quantile(bc1, .025)), float(np.quantile(bc1, .975))],
                    "dc2_np": dc2, "dc2_np_ci": [float(np.quantile(bc2, .025)), float(np.quantile(bc2, .975))],
                    "dalt": dalt, "dalt_ci": [float(np.quantile(balt, .025)), float(np.quantile(balt, .975))],
                    "dc1_c1all": dc1all,
                    "dc1_c1all_ci": [float(np.quantile(d["c1all"][bidx_c1all].mean(1), q_)) for q_ in (.025, .975)],
                    "wstar": ws, "wstar_case": ws_case,
                    "wstar_ci": [float(np.quantile(bws_f, q_, method="inverted_cdf")) for q_ in (.025, .975)],
                    "wstar_boot_undef_frac": n_undef / NB,
                    "p_wstar_le_0.5": float((bws_f <= 0.5).mean()),
                    "wstar_alt": ws_alt, "wstar_alt_case": ws_alt_case,
                    "switch_frac": {k: d[k + "_switch"] for k in ["c1np", "np", "alt", "c1all"]},
                }
            vres[str(key)] = kres
        report["variants"][variant] = vres

    # 事前登録規則 (§3): 主 = variant lib、主の対 (J-c1np250 × J-np) の点推定 w*。τ grid 全点で w* > 0.5 なら閉じる
    def closes(vr):
        w = [vr["tau"][f"{t:.2f}"]["wstar"] for t in TAUS]
        return all((not np.isfinite(x)) or x > 0.5 for x in w), w
    gate = {}
    for key in ["0", "1", "2", "mean"]:
        c, w = closes(report["variants"]["lib"][key])
        gate[key] = {"close": c, "wstar_by_tau": w}
    report["gate"] = gate
    json.dump(report, open(out / "gate0.json", "w"), ensure_ascii=False, indent=1, default=float)

    # 表示
    for variant in ["lib", "lib_tiebreakA"]:
        print(f"== variant {variant}")
        for key in ["0", "mean"]:
            vr = report["variants"][variant][key]
            print(f" seed {key}: A {json.dumps({k: round(v, 4) for k, v in vr['A_mrr'].items()})} "
                  f"lib {json.dumps({k: round(v, 4) for k, v in vr['lib_only_mrr'].items()})} "
                  f"oracle dc1 {vr['oracle']['dc1']:.4f}")
            for t, r in vr["tau"].items():
                print(f"  τ={t} Δc1 {r['dc1_c1np']:+.4f} {np.round(r['dc1_c1np_ci'], 4)} Δc2 {r['dc2_np']:+.4f} "
                      f"{np.round(r['dc2_np_ci'], 4)} Δalt {r['dalt']:+.4f} Δc1all {r['dc1_c1all']:+.4f} "
                      f"w* {r['wstar']:.3f} ({r['wstar_case']}) CI {np.round(r['wstar_ci'], 3)} "
                      f"w*alt {r['wstar_alt']:.3f} sw {json.dumps({k: round(v, 3) for k, v in r['switch_frac'].items()})}")
    print("gate", json.dumps(gate))


if __name__ == "__main__":
    main()
