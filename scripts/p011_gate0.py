#!/usr/bin/env python3
"""PROP-011 gate 0 (既存データのみ): G0-① 対象の実在 / G0-② A' の seed SD / G0-③ J-c1 の ranker − library 単独。

G0-① 主の対象 = A' の J-alt (自然被覆内) で「library 最良候補 (argmax lib_max、lvmax > 0) ≠ 正解 かつ FPNet が正解を
library 最良候補より上に置く (fp_ll_mean_rk が小さい)」分子。損失量 = Σ(1 − rr) / 1,500 (J-alt 全分子、rr は A' の
ranker seed 5 本平均、抽出 3 通りで平均)。併記: 旧定義 (A' の 1 位が誤答・参照あり (lib_nref > 0)・その FPNet 順位が正解より下)。
fold 4 (tuning、学習 set の c2 モード) でも同じ量を出す (被覆は構成上 1、分母 = fold 4 c2 の query 数)。
検査: A' の model_s{i} で採点し直した候補表が data/processed/p008/own_cands と一致すること (CandExporter の identity)。

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p011_gate0.py --out experiments/evidence/p011-g0/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import boot_ci, coverage_keys, natural_table, ranks_from_candidates, rr_from_rank  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import EXTR, CandExporter, P008  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
COLS = ["qid", "pidx", "is_truth", "lib_max", "lib_nref", "ana_p3_max", "fp_ll_mean_rk"]
RECOVERY = {0.2: 0.015, 0.35: 0.0086, 0.5: 0.006}


def mol_table(f: pd.DataFrame) -> pd.DataFrame:
    """分子ごとに: lvmax・library 最良候補の pidx/FPNet 順位/正解か・正解の FPNet 順位 (最小)。"""
    f = f.sort_values(["qid", "pidx"]).reset_index(drop=True)
    lb = f.loc[f.groupby("qid")["lib_max"].idxmax()].set_index("qid")
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    m = pd.DataFrame({"lvmax": lb["lib_max"], "lb_truth": lb["is_truth"], "lb_fprk": lb["fp_ll_mean_rk"]})
    m["truth_fprk"] = t.reindex(m.index)
    m["has_truth"] = m["truth_fprk"].notna()
    m["target"] = m["has_truth"] & (m["lvmax"] > 0) & ~m["lb_truth"] & (m["truth_fprk"] < m["lb_fprk"])
    return m


def old_target(f: pd.DataFrame, score: np.ndarray) -> pd.Series:
    """旧定義: score の 1 位が誤答・lib_nref > 0・その FPNet 順位が正解より下。"""
    d = f.assign(s=score).sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
    top = d.groupby("qid").head(1).set_index("qid")
    t = d[d["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    tr = t.reindex(top.index)
    return (~top["is_truth"]) & (top["lib_nref"] > 0) & tr.notna() & (top["fp_ll_mean_rk"] > tr)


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
    cover = {p: coverage_keys(srcs, j_keys, p)[0] for p in ["J-alt", "J-c1"]}
    boosters = {s: lgb.Booster(model_file=str(P008 / f"own/ranker/model_s{s}.txt")) for s in SEEDS}
    cols = boosters[0].feature_name()
    res = {"g01": {}, "identity": {}}
    n_jalt = int((q["set"] == "J-alt").sum())
    assert n_jalt == 1500
    per_ex = {}
    for e, d in EXTR.items():
        f = pd.read_parquet(d / "features_molecule.parquet")
        f = f[f["qid"].isin(q.index[q["set"] == "J-alt"])].sort_values(["qid", "pidx"]).reset_index(drop=True)
        m = mol_table(f)
        rr_s, old_s = [], []
        for s in SEEDS:
            sc = boosters[s].predict(f[cols], num_iteration=boosters[s].best_iteration)
            c = ex.export(f, sc, ["J-alt"])
            ref = pd.read_parquet(P008 / f"own_cands/{e}/cands_s{s}.parquet")
            ref = ref[ref["qid"].isin(q.index[q["set"] == "J-alt"])]
            mism = (c.sort_values(["qid", "pos"]).reset_index(drop=True)[["qid", "key", "pos", "source"]]
                    .fillna("NA").ne(ref.sort_values(["qid", "pos"]).reset_index(drop=True)[["qid", "key", "pos", "source"]]
                                     .fillna("NA")).any(axis=1).sum())
            res["identity"][f"{e}:{s}"] = int(mism)
            assert mism == 0, f"{e}:{s} 再採点した候補表が own_cands と {mism} 行不一致"
            r = ranks_from_candidates(c, q, "J-alt", cover["J-alt"], declared)
            t = natural_table(q, r, cover["J-alt"], "J-alt")
            rr_s.append(t["rr"])
            old_s.append(old_target(f, sc).reindex(t.index).fillna(False) & t["covered"])
        rr = pd.concat(rr_s, axis=1).mean(axis=1)
        cov = t["covered"]
        m = m.reindex(rr.index)
        tgt = m["target"].fillna(False).astype(bool) & cov
        old_loss = float(np.mean([((1 - rr_s[i])[old_s[i]]).sum() for i in range(len(SEEDS))]) / n_jalt)
        per_ex[e] = {"n_target": int(tgt.sum()), "loss_target": float((1 - rr[tgt]).sum() / n_jalt),
                     "mrr_target_mean": float(rr[tgt].mean()),
                     "n_lvmax0_covered": int(((m["lvmax"].fillna(0) <= 0) & cov).sum()),
                     "n_lvmax0_all": int((m["lvmax"].fillna(0) <= 0).sum()),
                     "n_no_cand": int(m["lvmax"].isna().sum()),
                     "n_covered": int(cov.sum()),
                     "n_lbest_is_truth_covered": int((m["lb_truth"].fillna(False).astype(bool) & cov).sum()),
                     "n_old_target_mean": float(np.mean([o.sum() for o in old_s])), "loss_old": old_loss,
                     "loss_total": float((1 - rr).sum() / n_jalt), "mrr": float(rr.mean())}
        print(e, json.dumps(per_ex[e], ensure_ascii=False), flush=True)
    res["g01"]["jalt_by_extraction"] = per_ex
    lt = float(np.mean([v["loss_target"] for v in per_ex.values()]))
    res["g01"]["jalt_loss_target_mean"] = lt
    res["g01"]["jalt_loss_old_mean"] = float(np.mean([v["loss_old"] for v in per_ex.values()]))
    res["g01"]["pass_by_recovery"] = {str(k): {"threshold": v, "pass": lt >= v} for k, v in RECOVERY.items()}

    # ---- fold 4 (tuning、学習 set の c2 モード)
    f = pd.read_parquet(EXTR["t0"] / "features_molecule.parquet")
    f4q = q.index[(q["set"] == "train") & (q["fold"] == "4") & (q["mode"] == "c2")]
    f = f[f["qid"].isin(f4q)].sort_values(["qid", "pidx"]).reset_index(drop=True)
    m4 = mol_table(f)
    rr4 = []
    for s in SEEDS:
        sc = boosters[s].predict(f[cols], num_iteration=boosters[s].best_iteration)
        d = f.assign(s=sc).sort_values(["qid", "s", "pidx"], ascending=[True, False, True])
        d["pos"] = d.groupby("qid").cumcount() + 1
        rk = d[d["is_truth"]].groupby("qid")["pos"].min().reindex(f4q).fillna(0)
        rr4.append(pd.Series(rr_from_rank(rk.to_numpy()), index=f4q))
    rr4 = pd.concat(rr4, axis=1).mean(axis=1)
    tg4 = m4["target"].reindex(f4q).fillna(False).astype(bool)
    res["g01"]["fold4_c2"] = {"n_mol": int(len(f4q)), "n_target": int(tg4.sum()), "frac_target": float(tg4.mean()),
                              "loss_target": float((1 - rr4[tg4]).sum() / len(f4q)), "mrr": float(rr4.mean()),
                              "frac_has_truth": float(m4["has_truth"].reindex(f4q).fillna(False).mean()),
                              "note": "被覆は構成上 1 (正解は学習 fold の構造)。分母 = fold 4 c2 の query 数"}
    print("fold4", json.dumps(res["g01"]["fold4_c2"], ensure_ascii=False), flush=True)

    # ---- G0-②: A' の J-alt seed SD (eval_v2 の seed 平均)
    ev = json.load(open(ROOT / "experiments/evidence/p008-own-judge/eval_v2.json"))
    sm = ev["arm"]["summary"]["J-alt"]["seed_extraction_mean"]
    res["g02"] = {"aprime_jalt_seed_means": sm, "aprime_jalt_seed_sd": float(np.std(list(sm.values()), ddof=1)),
                  "floor_paired_rms_known": 0.0015, "note": "B2 の 5 本の seed SD は p011_eval で出す"}

    # ---- G0-③: A' の J-c1 で ranker と library 単独 (lib_max 降順・同点 pidx 昇順) の MRR
    f = pd.read_parquet(EXTR["t0"] / "features_molecule.parquet")
    f = f[f["qid"].isin(q.index[q["set"] == "J-c1"])].sort_values(["qid", "pidx"]).reset_index(drop=True)
    c = ex.export(f, f["lib_max"].to_numpy(), ["J-c1"])
    t_lib = natural_table(q, ranks_from_candidates(c, q, "J-c1", cover["J-c1"], declared), cover["J-c1"], "J-c1")
    rr_r = []
    for s in SEEDS:
        cr = pd.read_parquet(P008 / f"own_cands/t0/cands_s{s}.parquet")
        rr_r.append(natural_table(q, ranks_from_candidates(cr, q, "J-c1", cover["J-c1"], declared),
                                  cover["J-c1"], "J-c1")["rr"])
    rr_r = pd.concat(rr_r, axis=1).mean(axis=1)
    dd = (rr_r - t_lib["rr"]).to_numpy()
    res["g03"] = {"n_mol": int(len(dd)), "aprime_ranker_mrr": float(rr_r.mean()), "library_alone_mrr": float(t_lib["rr"].mean()),
                  "diff": float(dd.mean()), "diff_ci": boot_ci(dd, rng), "coverage": float(t_lib["covered"].mean()),
                  "note": "library 単独 = lib_max 降順 (同点は pidx 昇順、同点 0 の候補が多い)。t0 抽出のみ (J-c1 は t0 だけ)"}
    print("g03", json.dumps(res["g03"], ensure_ascii=False))
    json.dump(res, open(out / "gate0.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
