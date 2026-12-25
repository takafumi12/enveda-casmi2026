#!/usr/bin/env python3
"""PROP-002 #5: 損失分解 (§3.1)・誤答 1 位の型 (2 軸表)・同式率 − 帰無 (§3.2)・class 3 見積 (§3.3)。

損失量 = 分子 u の 1 − 1/r_u (25 位圏外・候補なしは 1)。段 (排他、上から):
  L1 pool 外 / L1b cap・重複除去で落ちた (A は cap なし・pool の key は一意なので構造的に 0、件数で確認) /
  L2 窓外 / L3 圏外 (26 位以下) / L4 下位 (2-25 位)
  L5 集約 (L3/L4 の内訳): 同じ ranker で spectrum 単位に採点すると 1 位の spectrum があるのに分子単位で 1 位でない
恒等式 gate: panel ごとに Σ 損失量 / n = 1 − MRR を 1e-9 で一致。
段の比較: 分子単位 paired bootstrap (B = 2000) の差の 95% CI。

  .venv/bin/python scripts/p002_decompose.py --out experiments/evidence/p002-decomp/
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.fp import tanimoto  # noqa: E402

P002 = ROOT / "data" / "processed" / "p002"
POOL_DIR = ROOT / "data" / "processed" / "candidate_db" / "pool_v1"
CEIL = ROOT / "experiments" / "evidence" / "p002-ceiling" / "ceiling_molecules.parquet"
PANELS = ["J-np", "J-e180", "J-alt", "J-c1"]
STAGES = ["L1", "L1b", "L2", "L3", "L4"]
NB = 2000
RNG = np.random.default_rng(20261005)


def boot_ci(x: np.ndarray) -> list[float]:
    if len(x) == 0:
        return [float("nan")] * 2
    idx = RNG.integers(0, len(x), (NB, len(x)))
    m = x[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def decompose(pr: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """pr: 分子ごとに in_pool / in_window / rank_full。"""
    r = pr["rank_full"].to_numpy()
    loss = np.where((r >= 1) & (r <= 25), 1 - 1 / np.maximum(r, 1), 1.0)
    st = np.where(~pr["in_pool"], "L1", np.where(~pr["in_window"], "L2",
                  np.where((r == 0) | (r > 25), "L3", np.where(r >= 2, "L4", "hit1"))))
    # 窓内に正解があるのに候補に無い (= cap・重複除去で落ちた) — A では起きないはず
    l1b = pr["in_window"].to_numpy() & (r == 0)
    st = np.where(l1b, "L1b", st)
    lm = pd.DataFrame({k: np.where(st == k, loss, 0.0) for k in STAGES}, index=pr.index)
    n = len(pr)
    mrr = float(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0).mean())
    gap = abs(lm.to_numpy().sum() / n - (1 - mrr))
    assert gap < 1e-9, f"恒等式 gate 不通過: |Σ損失/n − (1 − MRR)| = {gap}"
    out = {"n_mol": n, "mrr25": mrr, "identity_gap": gap,
           "share": {k: float(lm[k].mean()) for k in STAGES},
           "share_ci": {k: boot_ci(lm[k].to_numpy()) for k in STAGES},
           "n_by_stage": {k: int((st == k).sum()) for k in STAGES + ["hit1"]}}
    # 上位 2 段の差 (paired bootstrap)
    top2 = sorted(STAGES, key=lambda k: -out["share"][k])[:2]
    d = (lm[top2[0]] - lm[top2[1]]).to_numpy()
    out["top2"] = top2
    out["top2_diff"] = float(d.mean())
    out["top2_diff_ci"] = boot_ci(d)
    out["l3_minus_l4_ci"] = boot_ci((lm["L3"] - lm["L4"]).to_numpy())
    return out, lm.assign(stage=st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    pool = pd.read_parquet(POOL_DIR / "pool.parquet", columns=["pidx", "key", "formula"])
    fp = np.load(POOL_DIR / "fp.npy")
    ceil = pd.read_parquet(CEIL)
    ceil["qid"] = ceil["panel"] + ":" + ceil["molecule_id"]
    ceil = ceil.set_index("qid")
    cand = pd.read_parquet(P002 / "cand.parquet")
    truth_pidx = cand[cand["is_truth"]].groupby("qid")["pidx"].first()
    # library 単独の順位 (J-c1 で ranker が library 単独を下回らないかの検査 — §3.2 追加規則)
    fm = pd.read_parquet(P002 / "features_molecule.parquet", columns=["qid", "pidx", "is_truth", "lib_max"])
    fm = fm.sort_values(["qid", "lib_max", "pidx"], ascending=[True, False, True])
    fm["pos"] = fm.groupby("qid").cumcount() + 1
    lib_rank = fm[fm["is_truth"]].groupby("qid")["pos"].min()
    feat_s = pd.read_parquet(P002 / "features_spectrum.parquet") if (P002 / "features_spectrum.parquet").exists() else None
    res = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        ranks = pd.read_parquet(P002 / "ranker" / f"ranks_s{seed}.parquet")
        sc = pd.read_parquet(P002 / "ranker" / f"scores_s{seed}.parquet")
        top1 = sc[sc["pos"] == 1].set_index("unit")["pidx"]
        sc26 = {u: g for u, g in sc[sc["pos"] <= 26].groupby("unit")}
        # spectrum 単位 (L5)
        spec_hit1 = pd.Series(dtype=bool)
        if feat_s is not None:
            m = lgb.Booster(model_file=str(P002 / "ranker" / f"model_s{seed}.txt"))
            cols = m.feature_name()
            fs = feat_s.assign(s=m.predict(feat_s[cols], num_iteration=m.best_iteration))
            fs = fs.sort_values(["unit", "s", "pidx"], ascending=[True, False, True])
            first = fs.groupby("unit").head(1)
            spec_hit1 = first.groupby("qid")["is_truth"].any()
        res[seed] = {}
        for panel in PANELS:
            all_q = q.index[q["set"] == panel]
            pr = pd.DataFrame(index=all_q)
            pr["rank_full"] = ranks["rank_full"].reindex(all_q).fillna(0).astype(int)
            pr["in_pool"] = ceil["in_pool"].reindex(all_q).astype(bool)
            pr["in_window"] = ceil["in_window"].reindex(all_q).astype(bool)
            d, lm = decompose(pr)
            # L5: L3/L4 のうち spectrum 単位では 1 位の spectrum がある分子 (n_spectra ≥ 2 で意味を持つ)
            miss = lm.index[lm["stage"].isin(["L3", "L4"])]
            if len(spec_hit1):
                l5 = spec_hit1.reindex(miss).fillna(False).to_numpy(bool)
                d["L5_share"] = float(lm.loc[miss, ["L3", "L4"]].sum(axis=1)[l5].sum() / len(pr))
                d["L5_n"] = int(l5.sum())
                ns = q.loc[miss, "n_spectra"].to_numpy()
                d["L5_n_given_nspec_ge2"] = [int(l5[ns >= 2].sum()), int((ns >= 2).sum())]
            # 誤答 1 位の型: (同式 / 別式) × Tanimoto 帯 (<0.4 / 0.4-0.7 / ≥0.7)
            wrong = [u for u in miss if u in top1.index and u in truth_pidx.index]
            tp, wp = truth_pidx.reindex(wrong).to_numpy(np.int64), top1.reindex(wrong).to_numpy(np.int64)
            form = pool["formula"].to_numpy()
            same = form[tp] == form[wp]
            tan = np.array([tanimoto(fp[t], fp[w:w + 1])[0] for t, w in zip(tp, wp)])
            band = np.select([tan >= 0.7, tan >= 0.4], ["≥0.7", "0.4-0.7"], "<0.4")
            tab = pd.crosstab(np.where(same, "同式", "別式"), band)
            d["wrong_top1_table"] = {f"{i}|{c}": int(tab.loc[i, c]) for i in tab.index for c in tab.columns}
            # 同式率 − 帰無 (分子単位の paired 差: 観測 0/1 − その分子の窓の帰無割合)
            nul = ceil["null_same_formula"].reindex(wrong).to_numpy(float)
            ok = np.isfinite(nul)
            diff = same[ok].astype(float) - nul[ok]
            d["same_formula_obs"] = float(same[ok].mean()) if ok.any() else float("nan")
            d["same_formula_null"] = float(nul[ok].mean()) if ok.any() else float("nan")
            d["same_formula_minus_null"] = float(diff.mean()) if ok.any() else float("nan")
            d["same_formula_minus_null_ci"] = boot_ci(diff)
            d["n_wrong_top1"] = int(ok.sum())
            # class 3 見積 (§3.3、司令決定 10-02): 主 = 自然被覆外かつ PubChem 不在、副 = 自然被覆外
            nat_out = ~ceil["in_natural"].reindex(all_q).astype(bool)
            pc = ceil["in_pubchem"].reindex(all_q).astype(bool)
            c3 = {}
            for name, tgt in [("main_natout_not_pubchem", nat_out & ~pc), ("sub_natout", nat_out)]:
                us = tgt.index[tgt.to_numpy()]
                near = {"≥0.7": 0, "0.4-0.7": 0}
                for u in us:
                    if u not in truth_pidx.index:
                        continue
                    t = truth_pidx[u]
                    g = sc26.get(u)
                    if g is None:
                        continue
                    top = g[g["pidx"] != t].nsmallest(25, "pos")["pidx"].to_numpy(np.int64)
                    if len(top) == 0:
                        continue
                    mx = tanimoto(fp[t], fp[top]).max()
                    near["≥0.7"] += mx >= 0.7
                    near["0.4-0.7"] += 0.4 <= mx < 0.7
                nq = len(us)
                qv = near["≥0.7"] / nq if nq else float("nan")
                c3[name] = {"n": nq, "frac_of_panel": nq / len(all_q), "q_tan07": qv,
                            "q_tan04_07": near["0.4-0.7"] / nq if nq else float("nan"),
                            "upper_bound_mrr": qv * nq / len(all_q) if nq else 0.0}
            d["class3"] = c3
            # ranker − library 単独 (paired、分子単位)
            lr_ = lib_rank.reindex(all_q).fillna(0).to_numpy()
            rr_lib = np.where((lr_ >= 1) & (lr_ <= 25), 1 / np.maximum(lr_, 1), 0)
            rk = pr["rank_full"].to_numpy()
            rr_rk = np.where((rk >= 1) & (rk <= 25), 1 / np.maximum(rk, 1), 0)
            d["lib_only_mrr"] = float(rr_lib.mean())
            d["ranker_minus_lib"] = float((rr_rk - rr_lib).mean())
            d["ranker_minus_lib_ci"] = boot_ci(rr_rk - rr_lib)
            res[seed][panel] = d
            lm.to_parquet(out / f"loss_{panel}_s{seed}.parquet")
    # ranker のみのノイズ床 (seed 3 本の MRR の幅)
    floor = {p: {"mrr_by_seed": [res[s][p]["mrr25"] for s in res],
                 "range": float(np.ptp([res[s][p]["mrr25"] for s in res]))} for p in PANELS}
    json.dump({"by_seed": res, "noise_floor_ranker_only": floor}, open(out / "decomposition.json", "w"),
              ensure_ascii=False, indent=1, default=float)
    for p in PANELS:
        d = res[min(res)][p]
        print(p, f"MRR {d['mrr25']:.4f}", {k: round(v, 4) for k, v in d["share"].items()}, "top2", d["top2"],
              [round(x, 4) for x in d["top2_diff_ci"]], "sf−null", round(d["same_formula_minus_null"], 3),
              [round(x, 3) for x in d["same_formula_minus_null_ci"]])


if __name__ == "__main__":
    main()
