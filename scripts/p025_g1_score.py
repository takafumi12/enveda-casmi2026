#!/usr/bin/env python3
"""PROP-025 gate 1: FPNet 単独 (強制挿入、fp_ll_mean_rk の順位) の MRR@25 を arm 間で paired に比べる (採点は p024_g0_score.py と同じ)。

arm (feat_<name> = experiments/evidence/p025-g1/feat.sh の出力、全 query 共通の 1 本の logits):
  C7 / C17 = C' (新コード、一様 decoy、decoy 乱数分離、J key 除外、cosine 45k) の seed 7 / 17
  H7 / H17 = H (Tc 近傍 16 + モデル難例 16 + 一様 31、他は C' と同じ) の seed 7 / 17 (H17 は走らせた場合のみ)
  ckpt は last (45k、主) と best-by-val (参考) の 2 種 → name = <arm>_<last|best>
事前固定の読み (§3): 主 = last の J-alt で、seed ごとの paired 差 (H_s − C_s) の平均。点推定 ≥ +0.007 → 進める / 未満 → 閉じる。
  J-np は paired CI の上端 ≥ 0 (有意に負でない)。床 = C7 − C17 (seed 違い、参考)。層別 Δ は p025-g0 の層で (事前宣言)。
出力: experiments/evidence/p025-g1/{alone.json, per_molecule.parquet, curves.png}
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p025_g1_score.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.evalv2 import boot_ci  # noqa: E402

G1 = ROOT / "data/processed/p025/g1"
OUT = ROOT / "experiments/evidence/p025-g1"
SETS = ["J-alt", "J-np", "J-c1", "J-e180"]
THR = 0.007
SEEDS = [7, 17]

q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")


def rr_of(name):
    p = G1 / f"feat_{name}/features_molecule.parquet"
    f = pd.read_parquet(p, columns=["qid", "is_truth", "fp_ll_mean_rk"])
    assert len(f) > 0 and f["is_truth"].any(), f"空の特徴表: {p}"
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    return pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)


def layers():
    """p025-g0 の層 (F100+R1 の J-alt t0): tc07 = 最上位誤答が Tc ≥ 0.7 で FPNet も誤答が上 / iso = 同式・Tc < 0.7 で FPNet も誤答が上 /
    other = 正解が 1 位でないがそれ以外 / rest = 正解 1 位 or 被覆外 (表に無い)。"""
    m = pd.read_parquet(ROOT / "experiments/evidence/p025-g0/per_molecule.parquet")
    m = m[(m["ex"] == "t0") & (m["panel"] == "J-alt")].set_index("qid")
    lab = pd.Series("other", index=m.index)
    lab[(m["top1_tc"] >= 0.7) & m["top1_fp_above"]] = "tc07"
    lab[m["top1_same_formula"] & (m["top1_tc"] < 0.7) & m["top1_fp_above"]] = "iso"
    return lab


def main():
    names = sorted(p.name[5:] for p in G1.glob("feat_*") if (p / "features_molecule.parquet").exists())
    for need in ("C7_last", "C17_last", "H7_last"):
        assert need in names, f"必要な arm が無い: {need} ({names})"
    rr = {n: rr_of(n) for n in names}
    res = {"arms": names, "rule": {"threshold": THR, "reading": "点推定 (CI は併記)、主 = last の J-alt、seed ごとの H−C' の平均"},
           "mrr": {}, "diff": {}}
    rng = np.random.default_rng(0)
    mol = []
    lab = layers()
    for s in SETS:
        ids = q.index[q["set"] == s]
        v = {n: rr[n].reindex(ids).fillna(0.0) for n in names}
        res["mrr"][s] = {n: round(float(v[n].mean()), 4) for n in names} | {"n_mol": int(len(ids))}
        for ck in ("last", "best"):
            pairs = [(f"H{sd}_{ck}", f"C{sd}_{ck}") for sd in SEEDS if f"H{sd}_{ck}" in v and f"C{sd}_{ck}" in v]
            if pairs:
                d = np.mean([(v[a] - v[b]).to_numpy() for a, b in pairs], 0)
                res["diff"].setdefault(s, {})[f"H-C'_{ck}"] = {"d": round(float(d.mean()), 4), "ci95": [round(x, 4) for x in boot_ci(d, rng)],
                                                              "seeds": [p[0] for p in pairs],
                                                              "per_seed": {a: round(float((v[a] - v[b]).mean()), 4) for a, b in pairs}}
                if s == "J-alt":
                    dd = pd.Series(d, index=ids)
                    lb = lab.reindex(ids).fillna("rest")
                    res["layers_J-alt_" + ck] = {k: {"n": int((lb == k).sum()), "d": round(float(dd[lb == k].mean()), 4),
                                                     "ci95": [round(x, 4) for x in boot_ci(dd[lb == k].to_numpy(), rng)]}
                                                 for k in ["tc07", "iso", "other", "rest"]}
            if f"C7_{ck}" in v and f"C17_{ck}" in v:
                d = (v[f"C7_{ck}"] - v[f"C17_{ck}"]).to_numpy()
                res["diff"].setdefault(s, {})[f"floor_C7-C17_{ck}"] = {"d": round(float(d.mean()), 4),
                                                                       "ci95": [round(x, 4) for x in boot_ci(d, rng)]}
        mol.append(pd.DataFrame({"qid": ids, "set": s} | {n: v[n].to_numpy() for n in names}))
    pd.concat(mol).to_parquet(OUT / "per_molecule.parquet", index=False)
    ja = res["diff"]["J-alt"]["H-C'_last"]
    jn = res["diff"]["J-np"]["H-C'_last"]
    res["verdict"] = {"J-alt_d_last": ja["d"], "pass_threshold": ja["d"] >= THR, "J-np_ci_upper_ge0": jn["ci95"][1] >= 0,
                      "reading": "進める" if ja["d"] >= THR and jn["ci95"][1] >= 0 else "閉じる"}
    # 学習曲線と decoy の統計
    runs = {}
    for js in sorted((G1 / "fpnet").glob("fp_*_h0_g1*.json")):
        d = json.load(open(js))
        runs[d["name"]] = {"hist": d["hist"], "hashes": d.get("hashes"), "tc_stats": d.get("tc_stats"),
                           "neg_stats": d.get("neg_stats_cum")}
    for v in ["single", "merged"]:
        hs = {n: r["hashes"] for n, r in runs.items() if f"_{v}_" in n}
        for sd in SEEDS:
            pair = [hs.get(f"fp_{v}_h0_g1C{sd}"), hs.get(f"fp_{v}_h0_g1H{sd}")]
            if all(pair):
                assert pair[0] == pair[1], f"{v} seed {sd}: C' と H の batch hash が違う {pair}"
                res.setdefault("hash_match", {})[f"{v}_s{sd}"] = True
    res["runs"] = {n: {"best": max(x["val_hardneg_top1"] for x in r["hist"]),
                       "best_step": max(r["hist"], key=lambda x: x["val_hardneg_top1"])["step"],
                       "last": r["hist"][-1]["val_hardneg_top1"], "last_step": r["hist"][-1]["step"],
                       "tc_stats": r["tc_stats"], "neg_stats": r["neg_stats"]} for n, r in runs.items()}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    col = {"C7": "#2a78d6", "C17": "#7fb2ea", "H7": "#eb6834", "H17": "#f4a77d"}
    for j, v in enumerate(["single", "merged"]):
        ax = axes[j]
        for arm, c in col.items():
            r = runs.get(f"fp_{v}_h0_g1{arm}")
            if r:
                ax.plot([x["step"] for x in r["hist"]], [x["val_hardneg_top1"] for x in r["hist"]], color=c, lw=2, label=arm)
        ax.set_title(f"{v}: val hard-neg top-1 (uniform decoys)", fontsize=11)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("PROP-025 gate 1: C' (uniform) vs H (Tc-near + model-hard), half 0, cosine 45k", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=120)
    json.dump(res, open(OUT / "alone.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("mrr", "diff", "verdict") if k in res}
                     | {k: v for k, v in res.items() if k.startswith("layers")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
