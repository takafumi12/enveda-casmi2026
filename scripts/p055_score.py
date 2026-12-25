#!/usr/bin/env python3
"""PROP-055 判定 (線は p055-prereg / p055-prereg-fix、J はこの 1 回): 2×2 × 2 組の採点、交互作用 I・床・CI・規則 M / M-U。

自前の組 S (scripts/p055_rank.py の score): J の z ∈ {ctl, apos} (p049/feat) × ranker ∈ {old = A_s0-9, new = apos_s0-9}。
  arm の点 = seed の score の平均 → CandExporter → 自然被覆の rr (eval_panels と同じ関数)。J-alt は 3 抽出の分子ごとの平均
R1 の組 R (scripts/p055_r1.py の score): J の表 ∈ {base, apos} × R1 ∈ {old, new}。R1 の上位 50 本の点の平均順に
  p017_build_arm.build_one で固定枠 (A' 側 = p020/base_f100_ap_bag) → 自然被覆の rr。被覆と宣言は基準も PubChem を含む
  (eval_panels --base-has-extra と同じ)。追加の候補源の key = J の表 (両 z) の上位 50 本 ∪ p020 の和集合
I = (X11 − X01) − (X10 − X00)。判定の arm = seed 0-4 の 5 本平均。
床 = 旧と新の 10 seed を独立に 5/5 に分ける 100 回 (seed 55) で RMS(I_a − I_b)/√2 (S11 − S10 なども同じ式)。
CI = 分子の復元抽出 2,000 回 seed 55。
規則: M = I の J-alt の点 >= 2 × 床 かつ CI 下端 > 0 / M-U = M でなく CI 上端 < +0.0019 / それ以外 = 判別できず
R0 (b): S00 (old 0-4 × ctl) = p049 の ctl の R-b、R00 (old 0-4 × base) = p020/judge_f100r1/s_all の候補表。R0 (d): J-np・J-c1 の R の差 = 0
出力: experiments/evidence/p055-j/{judge.json, per_molecule.parquet, floor.json}
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p055_score.py
"""
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.environ["P017_BASE"] = str(ROOT / "data/processed/p020/base_f100_ap_bag")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.evalv2 import Source, coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import CandExporter  # noqa: E402
from p017_build_arm import build_one  # noqa: E402

P = ROOT / "data/processed"
W = P / "p055"
EV = ROOT / "experiments/evidence/p055-j"
TAGS = ["t0", "t101", "t102"]
JT = {"t0": "jt0", "t101": "jt101", "t102": "jt102"}
NAT = ["J-alt", "J-np", "J-c1"]
SEED, NB, NSPLIT, X_LINE = 55, 2000, 100, 0.0019
FP_ALONE_APOS = 0.0047       # p049-g0 の R-a J-alt (A-pos − ctl)
G = {}


def ci(d):
    d = np.asarray(d, float)
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(d):
    d = np.asarray(d, float)
    return {"n": int(len(d)), "mean": float(d.mean()), "ci": ci(d), "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum())}


def to_panels(per_tag):
    """{tag: {panel: Series}} → {panel: Series} (J-alt は 3 抽出の平均)。"""
    out = {p: per_tag["t0"][p] for p in ("J-np", "J-c1")}
    out["J-alt"] = pd.concat([per_tag[t]["J-alt"] for t in TAGS], axis=1).mean(axis=1)
    return out


@lru_cache(maxsize=None)
def rr_S(fam, seeds, z):
    per = {}
    for e in TAGS:
        pre = {"old": "old", "new": "apos"}[fam]      # p055_rank.py は新 ranker を族名 apos で保存している
        sc = np.mean([np.load(W / "rank/scores" / f"{pre}_s{s}_{z}_{e}.npy") for s in seeds], 0)
        panels = ["J-alt", "J-np", "J-c1"] if e == "t0" else ["J-alt"]
        c = G["ex"].export(G["skeys"][e], sc, panels)
        per[e] = {p: natural_table(G["q"], ranks_from_candidates(c, G["q"], p, G["cov_s"][p], G["decl_s"]), G["cov_s"][p], p)["rr"]
                  for p in panels}
    return to_panels(per)


def r_arm(fam, seeds, z, e):
    k = G["rkeys"][(z, JT[e])]
    sc = np.mean([np.load(W / "r1/scores" / f"{fam}_s{s}_{z}_{JT[e]}.npy") for s in seeds], 0)
    o = k.assign(sc=sc).sort_values(["qid", "sc", "r2"], ascending=[True, False, True])
    return build_one(e, o.groupby("qid")["key"].apply(list).to_dict())


@lru_cache(maxsize=None)
def rr_R(fam, seeds, z):
    per = {}
    for e in TAGS:
        arm = r_arm(fam, seeds, z, e)
        panels = ["J-alt", "J-np", "J-c1"] if e == "t0" else ["J-alt"]
        per[e] = {p: natural_table(G["q"], ranks_from_candidates(arm, G["q"], p, G["cov_r"][p], G["decl_r"]), G["cov_r"][p], p)["rr"]
                  for p in panels}
    return to_panels(per)


def quad(fn, old, new):
    """{arm: {panel: Series}} の 4 arm (old/new は seed の tuple)。"""
    return {"00": fn("old", old, G["z0"][fn]), "10": fn("old", old, G["z1"][fn]),
            "01": fn("new", new, G["z0"][fn]), "11": fn("new", new, G["z1"][fn])}


def contrasts(A, p):
    d = {k: A[k][p] for k in A}
    return {"I": (d["11"] - d["01"]) - (d["10"] - d["00"]), "x10_00": d["10"] - d["00"], "x11_01": d["11"] - d["01"],
            "x11_10": d["11"] - d["10"], "x01_00": d["01"] - d["00"], "x11_00": d["11"] - d["00"]}


def floor(fn):
    rng = np.random.default_rng(SEED)
    diffs = {k: [] for k in ("I", "x11_10", "x11_00", "x10_00")}
    t = time.time()
    n = 0
    for i in range(NSPLIT):
        po, pn = rng.permutation(10), rng.permutation(10)
        oa, ob = tuple(sorted(po[:5].tolist())), tuple(sorted(po[5:].tolist()))
        na, nb = tuple(sorted(pn[:5].tolist())), tuple(sorted(pn[5:].tolist()))
        ca, cb = contrasts(quad(fn, oa, na), "J-alt"), contrasts(quad(fn, ob, nb), "J-alt")
        for k in diffs:
            diffs[k].append(float(ca[k].mean() - cb[k].mean()))
        n += 1
        if time.time() - t > 2 * 3600 and n >= 30:   # prereg: 2 h を超えたら 30 回で止める
            break
    return {k: {"rms_over_sqrt2": float(np.sqrt(np.mean(np.square(v))) / np.sqrt(2)), "n_split": n} for k, v in diffs.items()}


def verdict(Ip, fl):
    m = Ip["mean"] >= 2 * fl and Ip["ci"][0] > 0
    if m:
        return "M (打ち消しあり)"
    return "M-U (上限 < +0.0019)" if Ip["ci"][1] < X_LINE else "判別できず"


def main():
    t0 = time.time()
    EV.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    srcs, j_keys = baseline_sources()
    G.update(q=q, ex=CandExporter(), decl_s={s.name for s in srcs},
             cov_s={p: coverage_keys(srcs, j_keys, p)[0] for p in NAT},
             skeys={e: pd.read_parquet(W / "rank/scores" / f"keys_{e}.parquet") for e in TAGS},
             rkeys={(z, j): pd.read_parquet(W / "r1/scores" / f"keys_{z}_{j}.parquet") for z in ("base", "apos") for j in JT.values()})
    ek = set(pd.read_parquet(P / "p020/judge_f100r1/pubchem_keys_union.parquet")["key"])
    for v in G["rkeys"].values():
        ek |= set(v["key"])
    extra = Source("pubchem", "structure_db", frozenset(ek))
    G.update(cov_r={p: coverage_keys(srcs + [extra], j_keys, p)[0] for p in NAT}, decl_r=G["decl_s"] | {"pubchem"},
             z0={rr_S: "ctl", rr_R: "base"}, z1={rr_S: "apos", rr_R: "apos"})
    rep = {"R0": {}}
    main5 = (0, 1, 2, 3, 4)
    # R0 (b)
    pm = pd.read_parquet(ROOT / "experiments/evidence/p049-g0/per_molecule.parquet")
    s00 = rr_S("old", main5, "ctl")
    for p in NAT:
        ref = pm.loc[pm["set"] == p, "rb_ctl_mean"]
        rep["R0"][f"S00_vs_p049_ctl_{p}"] = float((s00[p].reindex(ref.index) - ref).abs().max())
        assert rep["R0"][f"S00_vs_p049_ctl_{p}"] < 1e-12, f"R0 (b) 不通過: S00 {p}"
    for e in TAGS:
        a = r_arm("old", main5, "base", e).reset_index(drop=True)
        b = pd.read_parquet(P / f"p020/judge_f100r1/s_all/{e}/cands_s0.parquet").reset_index(drop=True)
        same = len(a) == len(b) and all((a[k].astype(object).fillna("").to_numpy() == b[k].astype(object).fillna("").to_numpy()).all()
                                        for k in ("qid", "key", "pos", "source"))
        rep["R0"][f"R00_vs_p020_{e}"] = bool(same)
        assert same, f"R0 (b) 不通過: R00 {e} が p020/judge_f100r1/s_all と違う"
    print("R0 (b)", json.dumps(rep["R0"]), f"{time.time() - t0:.0f}s", flush=True)
    S, R = quad(rr_S, main5, main5), quad(rr_R, main5, main5)
    # R0 (d): R の組の J-np・J-c1 の差 = 0
    for p in ("J-np", "J-c1"):
        rep["R0"][f"R_{p}_max_abs_diff"] = float(max((R[k][p] - R["00"][p]).abs().max() for k in R))
    print("R0 (d)", json.dumps({k: v for k, v in rep["R0"].items() if k.startswith("R_")}), flush=True)
    rep["levels"] = {grp: {k: {p: float(A[k][p].mean()) for p in NAT} for k in A} for grp, A in (("S", S), ("R", R))}
    t1 = time.time()
    fl = {"S": floor(rr_S), "R": floor(rr_R)}
    rep["floor"] = fl
    rep["floor_seconds"] = round(time.time() - t1)
    print("床", json.dumps(fl), f"{time.time() - t0:.0f}s", flush=True)
    # 層: 露出 (A-pos で J の z が変わる分子、t0 の layer)
    sel0 = pd.read_parquet(P / "p049/sel_t0.parquet")
    lay = sel0.groupby("qid")["layer"].first()
    mol = []
    for grp, A in (("S", S), ("R", R)):
        rep[grp] = {}
        for p in NAT:
            c = contrasts(A, p)
            rep[grp][p] = {k: summ(v) for k, v in c.items()}
            exq = lay.reindex(c["I"].index).isin(["posnon", "posnon+neg"]).to_numpy()
            rep[grp][p]["layers"] = {k: {"exposed": summ(v[exq]), "not_exposed": summ(v[~exq])}
                                     for k, v in c.items() if k in ("I", "x11_10", "x10_00")}
            for k, v in c.items():
                mol.append(pd.DataFrame({"grp": grp, "panel": p, "contrast": k, "qid": v.index, "d": v.to_numpy()}))
        Ip = rep[grp]["J-alt"]["I"]
        rep[grp]["verdict"] = verdict(Ip, fl[grp]["I"]["rms_over_sqrt2"])
        rep[grp]["two_floor"] = 2 * fl[grp]["I"]["rms_over_sqrt2"]
        # 抽出ごとの I の符号 (S は 3 抽出の分子ごとの差の平均の前の値)
    # 伝わりの比
    rep["transfer_ratio"] = {"S10_minus_S00_over_fp": rep["S"]["J-alt"]["x10_00"]["mean"] / FP_ALONE_APOS,
                             "S11_minus_S01_over_fp": rep["S"]["J-alt"]["x11_01"]["mean"] / FP_ALONE_APOS,
                             "S11_minus_S00_over_fp": rep["S"]["J-alt"]["x11_00"]["mean"] / FP_ALONE_APOS,
                             "I_S_ci_upper_over_fp": rep["S"]["J-alt"]["I"]["ci"][1] / FP_ALONE_APOS}
    # R7: J の t0 の露出分子で、正解が PubChem の上位 50 に入る / 出る
    b = pd.read_parquet(W / "r1data/base/jt0_pc.parquet")
    a = pd.read_parquet(W / "r1data/apos/jt0_pc.parquet")
    tb = b[(b["r2"] <= 50) & b["is_truth"]]["qid"].unique()
    ta = a[(a["r2"] <= 50) & a["is_truth"]]["qid"].unique()
    rep["R7_jt0_truth_top50"] = {"base": len(tb), "apos": len(ta), "enter": len(set(ta) - set(tb)), "leave": len(set(tb) - set(ta))}
    moved = (set(ta) ^ set(tb))
    xr = contrasts(R, "J-alt")["x11_10"]
    rep["R7_x11_10_split"] = {"moved": summ(xr[xr.index.isin(moved)]) if len(moved) else None,
                              "others": summ(xr[~xr.index.isin(moved)])}
    pd.concat(mol, ignore_index=True).to_parquet(EV / "per_molecule.parquet", index=False)
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(EV / "judge.json", "w"), ensure_ascii=False, indent=1, default=float)
    out = {g: {"verdict": rep[g]["verdict"], "I": rep[g]["J-alt"]["I"], "two_floor": rep[g]["two_floor"],
               "x11_10": rep[g]["J-alt"]["x11_10"]["mean"], "x10_00": rep[g]["J-alt"]["x10_00"]["mean"]} for g in ("S", "R")}
    print("DONE p055_score", json.dumps(out, default=float), json.dumps(rep["transfer_ratio"]), flush=True)


if __name__ == "__main__":
    main()
