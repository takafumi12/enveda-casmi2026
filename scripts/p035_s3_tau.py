#!/usr/bin/env python3
"""PROP-035 段 3: PubChem の昇格規則の閾値を T-alt (学習 fold 4 の J-alt 型、tuning panel) で事前に固定する。J は見ない。

規則 (攻めの v180 p4 = 「pop 条件 or 構造証拠の差」を自前の量で書き直したもの):
  lib_max < 0.9 の分子で、R1 の 1 位 (固定枠に入る PubChem の先頭) を最終 list の 1 位に上げる。条件は
  (a) S > τ_S かつ pop_top ≥ 5   (S = R1 の点の分子内 z + 0.25·pop、pop は NCBI から作り直した log1p(#SID)+log1p(#PMID))
  (b) rel > τ_rel               (rel = R1 の 1 位の s2 − 自前 list の候補の FPNet 対数尤度の最大、どちらも A' の FPNet)
自前の list は A' (OOF、ranker_det_v1 の 5 本平均 = p017 talt_a)。F100 は fold 4 も学習している (T-alt を見ている) ので使わない。
閾値の決め方 (PROP-035 §2.2 段 3 の事前登録): 昇格した分子の MRR − 昇格しないときの MRR (他の候補が 1 つ下がる損を含む) の和が正になる
最小の τ、昇格分子 ≥ 20。(a)・(b) は片方を止めて別々に決め、最後に OR の T-alt の値を記録する。
偏りの向き: 本番の list (E2) は A' より強いので、この τ は低すぎる側 (昇格が多すぎる) に偏る。
出力: experiments/evidence/p035-s3/tau.json・per_molecule.parquet
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p035_s3_tau.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.pubchem import PubChemIndex  # noqa: E402
from casmi.pubchem_cands import capped_merge  # noqa: E402
from casmi.popularity import PopLookup  # noqa: E402
from casmi.pubchem_rank import rank_pubchem  # noqa: E402

D = ROOT / "data/processed/p017/data"
OUT = ROOT / "experiments/evidence/p035-s3"
LIB_TAU, POP_MIN, LAM = 0.9, 5.0, 0.25


def molecule_table(tag: str = "talt", feat_path: Path = ROOT / "data/processed/p010/talt/features_molecule.parquet") -> pd.DataFrame:
    """分子ごとの lib_max・S・pop_top・rel・昇格なし/ありの rr (tag = talt / jt0、p017 の表)。scripts/p035_s3_jcheck.py も使う。"""
    a = pd.read_parquet(D / f"{tag}_a.parquet").sort_values(["qid", "pos"])
    pc = pd.read_parquet(D / f"{tag}_pc.parquet")
    feats = json.load(open(ROOT / "experiments/evidence/p017-g0/features.json"))["frozen"]["pc"]
    boosters = [lgb.Booster(model_file=str(ROOT / f"data/processed/p017/ranker/r1_m50_s{s}.txt")) for s in range(5)]
    f = pd.read_parquet(feat_path, columns=["qid", "pidx", "lib_max", "fp_ll_mean"])
    f = f[f["qid"].isin(set(pc["qid"]))]
    key_of = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
    f["key"] = key_of.reindex(f["pidx"]).to_numpy()
    pl = PopLookup(PubChemIndex(ROOT / "data/processed/pubchem_idx"), np.load(ROOT / "data/processed/pubchem_pop/pop.npy", mmap_mode="r"))
    a_g = {k: v for k, v in a.groupby("qid")}
    f_g = {k: v for k, v in f.groupby("qid")}
    rows = []
    for qid, g in pc.groupby("qid", sort=False):
        al = a_g.get(qid)
        if al is None or g.empty:
            continue
        own = al["key"].tolist()
        truth = set(al.loc[al["is_truth"], "key"]) | set(g.loc[g["is_truth"], "key"])
        fq = f_g.get(qid)
        nat = fq[fq["key"].isin(set(own))] if fq is not None else None
        lib_max = float(nat["lib_max"].max()) if nat is not None and len(nat) else 0.0
        fp_best = float(nat["fp_ll_mean"].max()) if nat is not None and len(nat) else np.nan
        cd = rank_pubchem(g.drop(columns=["is_truth"]).reset_index(drop=True), boosters, feats, m=50)
        if cd.empty:
            continue
        top = cd.iloc[0]
        pop_top = pl.get(top["smiles"])
        pop_top = 0.0 if not np.isfinite(pop_top) else pop_top
        z = (cd["sc"] - cd["sc"].mean()) / (cd["sc"].std(ddof=0) + 1e-9)
        S = float(z.iloc[0]) + LAM * pop_top
        rel = float(top["s2"]) - fp_best
        pcl = cd["key"].tolist()[:5]
        merged = capped_merge(own, pcl, K=3, s=2, n=5)[:25]
        promoted = ([pcl[0]] + [x for x in merged if x != pcl[0]])[:25]

        def rr(lst):
            for i, k in enumerate(lst, 1):
                if k in truth:
                    return 1.0 / i
            return 0.0

        rows.append(dict(qid=qid, lib_max=lib_max, S=S, pop_top=pop_top, rel=rel, rr_base=rr(merged), rr_prom=rr(promoted),
                         top_is_truth=bool(pcl[0] in truth)))
    m = pd.DataFrame(rows)
    m["gain"] = m["rr_prom"] - m["rr_base"]
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = molecule_table()
    m.to_parquet(OUT / "per_molecule.parquet", index=False)
    el = m[m["lib_max"] < LIB_TAU]

    def pick(cond_vals, mask_extra):
        """値の降順に τ を下げていき、(値 > τ) の分子の gain の和が正で n ≥ 20 の最小の τ。曲線も返す。"""
        sub = el[mask_extra(el)].sort_values(cond_vals, ascending=False)
        v, gsum = sub[cond_vals].to_numpy(), np.cumsum(sub["gain"].to_numpy())
        curve, best = [], None
        for i in range(len(v)):
            n = i + 1
            tau = float(v[i + 1]) if i + 1 < len(v) else float(v[i]) - 1e-6   # (値 > τ) が上位 n 件になる τ
            curve.append((round(tau, 4), n, round(float(gsum[i]), 4)))
            if n >= 20 and gsum[i] > 0:
                best = (tau, n, float(gsum[i]))
        return best, curve

    best_s, curve_s = pick("S", lambda d: d["pop_top"] >= POP_MIN)
    best_r, curve_r = pick("rel", lambda d: np.isfinite(d["rel"]))
    out = {"n_mol": int(len(m)), "n_eligible_lib_lt_0.9": int(len(el)), "top_is_truth_rate_eligible": float(el["top_is_truth"].mean()),
           "tau_S": None if best_s is None else best_s[0], "tau_S_n": None if best_s is None else best_s[1],
           "tau_S_gain_sum": None if best_s is None else best_s[2],
           "tau_rel": None if best_r is None else best_r[0], "tau_rel_n": None if best_r is None else best_r[1],
           "tau_rel_gain_sum": None if best_r is None else best_r[2],
           "argmax_S": max(curve_s, key=lambda x: x[2]) if curve_s else None, "argmax_rel": max(curve_r, key=lambda x: x[2]) if curve_r else None,
           "pop_found_rate": pl.n_hit / max(pl.n_query, 1), "pop_min": POP_MIN, "lam": LAM, "lib_tau": LIB_TAU,
           "list": "A' OOF (p017 talt_a)、F100 は fold 4 を学習しているので不可"}
    if best_s is not None or best_r is not None:
        ts = best_s[0] if best_s is not None else np.inf
        tr = best_r[0] if best_r is not None else np.inf
        pr = (el["S"] > ts) & (el["pop_top"] >= POP_MIN) | (el["rel"] > tr)
        out.update(or_promoted=int(pr.sum()), or_gain_sum=float(el.loc[pr, "gain"].sum()),
                   or_delta_mrr_talt=float(el.loc[pr, "gain"].sum() / len(m)))
    json.dump({"summary": out, "curve_S": curve_s[:400], "curve_rel": curve_r[:400]}, open(OUT / "tau.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
