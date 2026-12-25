#!/usr/bin/env python3
"""PROP-024 gate 0: FPNet 単独 (強制挿入、fp_ll_mean_rk の順位) の MRR@25 を、half 0 の 1 対どうしで paired に比べる。

arm (feat_<name> = experiments/evidence/p024-g0/feat.sh の出力、全 query 共通の 1 本の logits):
  aprime_h0 = A' の half 0 の対 (patience 停止)。own_h0gate を全行再現 (identity 検査)
  full_best = 同じ設定で patience なし 80k 完走、best-by-val の checkpoint (主)
  full_last = 同 80k step の最終 checkpoint (参考)
  f100_s7   = F100 の seed 7 の対 (学習 fold 全量、1 対どうしの比較用)
採点は scripts/p008_fpnet_alone.py と同じ (正解行の fp_ll_mean_rk の最小、25 位以内で 1/rank、分母 = set の全分子)。
事前固定の読み: full_best − aprime_h0 の J-alt 点推定 < 0.007 → 学習量が主 / ≥ 0.007 → 焼きなましの寄与あり。
出力: experiments/evidence/p024-g0/{alone.json, per_molecule.parquet, curves.png, curves.json}
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p024_g0_score.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.evalv2 import boot_ci  # noqa: E402

G0 = ROOT / "data/processed/p024/g0"
OUT = ROOT / "experiments/evidence/p024-g0"
SETS = ["J-alt", "J-np", "J-c1", "J-e180"]
THR = 0.007
F100X2_GAIN = 0.038  # PROP-020 §6.2: FPNet 単独 J-alt、F100×2 − A' (2 half 平均) (experiments/evidence/p020-judge/fpnet_alone.json)

q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")


def rr_of(name):
    p = G0 / f"feat_{name}/features_molecule.parquet"
    f = pd.read_parquet(p, columns=["qid", "is_truth", "fp_ll_mean_rk"])
    assert len(f) > 0 and f["is_truth"].any(), f"空の特徴表: {p}"
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    return pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)


arms = [a for a in ["aprime_h0", "full_best", "full_last", "f100_s7"] if (G0 / f"feat_{a}/features_molecule.parquet").exists()]
assert {"aprime_h0", "full_best"} <= set(arms), arms
rr = {a: rr_of(a) for a in arms}
res = {"arms": arms, "mrr": {}, "diff": {}, "rule": {"threshold": THR, "reading": "点推定 (CI は併記)"}}
mol = []
rng = np.random.default_rng(0)
for s in SETS:
    ids = q.index[q["set"] == s]
    v = {a: rr[a].reindex(ids).fillna(0.0) for a in arms}  # 正解が候補に無い分子は 0 (分母 = set の全分子)
    res["mrr"][s] = {a: round(float(v[a].mean()), 4) for a in arms} | {"n_mol": int(len(ids))}
    for a, b in [("full_best", "aprime_h0"), ("full_last", "aprime_h0"), ("f100_s7", "aprime_h0"), ("f100_s7", "full_best")]:
        if a in v and b in v:
            d = (v[a] - v[b]).to_numpy()
            res["diff"].setdefault(s, {})[f"{a}-{b}"] = {"d": round(float(d.mean()), 4),
                                                         "ci95": [round(x, 4) for x in boot_ci(d, rng)]}
    mol.append(pd.DataFrame({"qid": ids, "set": s} | {a: v[a].to_numpy() for a in arms}))
pd.concat(mol).to_parquet(OUT / "per_molecule.parquet", index=False)

ja = res["diff"]["J-alt"]
d_ann = ja["full_best-aprime_h0"]["d"]
res["verdict"] = "焼きなましの寄与あり" if d_ann >= THR else "学習量が主"
res["share"] = {"of_f100x2_gain_0.038": round(d_ann / F100X2_GAIN, 3)}
if "f100_s7-aprime_h0" in ja:  # 1 対どうし (同じ seed 7、half 0 の対 vs 全量の対) の伸びに対する割合
    res["share"]["of_f100_1pair_gain"] = round(d_ann / ja["f100_s7-aprime_h0"]["d"], 3)

# 学習曲線 (val hard-neg top-1 vs step、lr)。val の集合は half 0 の 2% (A' と完走版で同じ)、F100 は別集合で直接比べない
FP = ROOT / "data/processed/p008/fpnet"
runs = {"A' h0 (patience)": FP / "fp_{v}_h0.json", "full h0 (80k)": G0 / "fpnet/fp_{v}_h0_full.json",
        "F100 s7 (other val)": FP / "fp_{v}_all_s7.json"}


def lr_at(s, lr=3e-4, warm=2000, steps=80000):
    if s < warm:
        return lr * s / warm
    p = (s - warm) / (steps - warm)
    return lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


curves = {}
for v in ["single", "merged"]:
    for k, pat in runs.items():
        p = Path(str(pat).format(v=v))
        if p.exists():
            h = json.load(open(p))["hist"]
            b = max(h, key=lambda x: x["val_hardneg_top1"])
            curves[f"{v}|{k}"] = {"step": [x["step"] for x in h], "val": [x["val_hardneg_top1"] for x in h],
                                  "last_step": h[-1]["step"], "best_step": b["step"], "best": round(b["val_hardneg_top1"], 4),
                                  "lr_at_stop_frac": round(lr_at(h[-1]["step"]) / 3e-4, 3)}
# A' と完走版の同 step の val の一致 (停止規則以外が同じかの検査: 共通区間の最大差)
for v in ["single", "merged"]:
    a, c = curves.get(f"{v}|A' h0 (patience)"), curves.get(f"{v}|full h0 (80k)")
    if a and c:
        m = dict(zip(c["step"], c["val"]))
        dd = [abs(m[s] - x) for s, x in zip(a["step"], a["val"]) if s in m]
        res.setdefault("curve_match", {})[v] = {"n_common": len(dd), "max_abs_diff": round(max(dd), 4) if dd else None}
res["curves"] = {k: {kk: vv for kk, vv in c.items() if kk not in ("step", "val")} for k, c in curves.items()}
json.dump(curves, open(OUT / "curves.json", "w"), ensure_ascii=False)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

col = {"A' h0 (patience)": "#2a78d6", "full h0 (80k)": "#eb6834", "F100 s7 (other val)": "#1baf7a"}
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for j, v in enumerate(["single", "merged"]):
    ax = axes[0, j]
    for k in runs:
        c = curves.get(f"{v}|{k}")
        if not c:
            continue
        ax.plot(c["step"], c["val"], color=col[k], lw=2, label=f"{k}: best {c['best']:.3f} @ {c['best_step'] // 1000}k")
        ax.plot([c["best_step"]], [c["best"]], "o", ms=8, color=col[k], mec="white", mew=2)
        if k.startswith("A'"):
            ax.axvline(c["last_step"], color=col[k], lw=1, ls="--")
            ax.text(c["last_step"], ax.get_ylim()[0], f" stop {c['last_step'] // 1000}k (lr {c['lr_at_stop_frac']:.0%})",
                    color="#555", fontsize=8, va="bottom")
    ax.set_title(f"{v}: val hard-neg top-1", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    s = np.arange(0, 80001, 500)
    axes[1, j].plot(s, [lr_at(x) for x in s], color="#666", lw=2)
    axes[1, j].set_ylabel("lr")
    axes[1, j].set_xlabel("step")
    axes[1, j].grid(alpha=0.25)
fig.suptitle("PROP-024 gate 0: FPNet half 0, patience stop vs 80k full anneal", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "curves.png", dpi=120)
json.dump(res, open(OUT / "alone.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("mrr", "diff", "verdict", "share") if k in res} | {"curve_match": res.get("curve_match")},
                 ensure_ascii=False, indent=1))
