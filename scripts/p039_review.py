#!/usr/bin/env python3
"""PROP-039 考察レビュー (C-B2・C-B4・C-R1・C-R5) の追加の数字。判定 (submission-p039-c1d-lb = tie) は変えない。

1. X 系の J (事後・記録のみ、chain_score.sh の出力): 各 arm − B の panel 別の差と paired bootstrap CI (strata json の mol.d)、J-e180 の mrr_given_c
2. C1 の J の分子ごとの差 (p039-j-c1): 動いた分子・上下、正解の出どころが PubChem の分子の数 (p025-g0 の truth_source)
3. 可視 test の C1 vs C1+D の list 比較 (配線の確認のみ、点は読まない): list が違う分子・1 位が違う分子・PubChem 枠の顔ぶれの差し替えの有無
4. C-R1: B の fp_ll 4 列の gain の割合 (A' の決定的 5 本) と、fold 4 で B の rr < 1 の分子に絞った X − B・X − X_perm
出力: experiments/evidence/p039-j/review.json
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p039_review.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "experiments/evidence/p039-j"
RNG = np.random.default_rng(0)


def ci(d):
    d = np.asarray(d, float)
    bs = [d[RNG.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return [round(float(d.mean()), 5), round(float(np.quantile(bs, .025)), 5), round(float(np.quantile(bs, .975)), 5)]


def strata_diffs(path):
    j = json.load(open(path))
    out = {}
    for p, v in j["panels"].items():
        m = v.get("mol")
        if m and "d" in m:
            d = np.asarray(m["d"], float)
            out[p] = {"n": int(len(d)), "d_ci": ci(d), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
    return out


def main():
    res = {}
    # 1
    res["x_arms_posthoc"] = {"X": strata_diffs(ROOT / "experiments/strata/p039-j.json")}
    for a in ("Xperm", "Xh", "Z25", "Z50"):
        res["x_arms_posthoc"][a] = strata_diffs(ROOT / f"data/processed/p039/strata_side/p039-j-{a}.json")
    e180 = {}
    for a in ("X", "Xperm", "Xh", "Z25", "Z50"):
        ev = json.load(open(E / a / "eval_v2.json"))
        e180[a] = ev.get("paired", {}).get("J-e180", ev.get("panels", {}).get("J-e180", {}))
    res["je180_raw"] = {a: {k: v for k, v in (x.items() if isinstance(x, dict) else []) if not isinstance(v, (list, dict))} for a, x in e180.items()}
    # 2
    res["c1_j"] = strata_diffs(ROOT / "experiments/strata/p039-j-c1.json")
    g = json.load(open(ROOT / "experiments/evidence/p025-g0/g0.json"))
    res["f100r1_truth_source"] = {p: v.get("truth_source") for p, v in g.get("panels", {}).items() if isinstance(v, dict)}
    # 3
    a = pd.read_csv(ROOT / "experiments/evidence/p035-s1/kaggle_c1/submission.csv").set_index("molecule_id")["smiles"]
    b = pd.read_csv(ROOT / "experiments/evidence/p039-kaggle-c1d/submission.csv").set_index("molecule_id")["smiles"].reindex(a.index)
    la, lb = [x.split(";") for x in a], [x.split(";") for x in b]
    jac = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(la, lb)]
    res["visible_c1_vs_c1d"] = {"n_mol": int(len(a)), "list_differs": int(sum(x != y for x, y in zip(la, lb))),
                                "top1_differs": int(sum(x[0] != y[0] for x, y in zip(la, lb))),
                                "set_differs (枠の顔ぶれの差し替え)": int(sum(set(x) != set(y) for x, y in zip(la, lb))),
                                "jaccard_mean": round(float(np.mean(jac)), 4)}
    # 4
    import lightgbm as lgb
    sh = []
    for s in range(5):
        m = lgb.Booster(model_file=str(ROOT / f"data/processed/p039/rank/models/A_B_s{s}.txt"))
        gs = pd.Series(m.feature_importance("gain"), index=m.feature_name())
        sh.append(float(gs[[c for c in gs.index if c.startswith("fp_ll")]].sum() / gs.sum()))
    res["B_fp_gain_share"] = [round(x, 4) for x in sh]
    f4 = pd.read_parquet(ROOT / "experiments/evidence/p039-g1/per_molecule_fold4_g1b.parquet")
    hard = f4["B"] < 1
    res["fold4_hard"] = {"n": int(hard.sum()), "X-B": ci((f4["X"] - f4["B"])[hard]), "X-X_perm": ci((f4["X"] - f4["X_perm"])[hard]),
                         "X_conf-X_conf_perm": ci((f4["X_conf"] - f4["X_conf_perm"])[hard])}
    E.mkdir(parents=True, exist_ok=True)
    (E / "review.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
