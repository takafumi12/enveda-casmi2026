#!/usr/bin/env python3
"""PROP-006 §2.5 / §3: M2 (PubChem 別リスト差し込み) vs M0 (A v2 自然被覆) の判定用の量。

採点は共通採点 (`casmi.evalv2` + `scripts/eval_panels.py` の候補源) だけを使う。本スクリプトが足すのは:
  - 分子ごとの paired 差 (ranker seed 5 × 抽出 3 の平均) から、δ = 既存被覆分子あたりの差、g = 新規被覆分子あたりの差、
    損益分岐比 r* = −δ / g とその分子 bootstrap CI (B2)
  - 悲観側の g: 新規被覆分子のうち、正解と query の analog 構造の最大 Tanimoto (ana_tmax、A と同じ定義) が下半分の層
  - R3: 新規被覆分子を人気度 (log1p SID 数) の中央で 2 層に分けた g (特徴には使わない)
  - J-np・J-c1 の paired 差 (抽出 t0、seed 平均) の CI
出力: --out/judge.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.evalv2 import Source, boot_ci, coverage_keys, paired, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402

WORK = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006"))
SEEDS = (0, 1, 2, 3, 4)
EXS = {"J-alt": ("t0", "t101", "t102"), "J-np": ("t0",), "J-c1": ("t0",)}
NB = 2000


def ana_tmax_truth(qids, truth_smiles):
    """正解構造と、query の各 spectrum の analog 上位 10 構造との Tanimoto の最大 (features.unit_features の ana_tmax と同じ定義)。"""
    from casmi.fp import ecfp4_bits, pack, tanimoto
    P002 = ROOT / "data/processed/p002"
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"])
    fp = np.load(ROOT / "data/processed/candidate_db/pool_v1/fp.npy", mmap_mode="r")
    pidx_of_key = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["normalized_smiles"])
    gk = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                         columns=["normalized_smiles", "metric_key"]).set_index("normalized_smiles")["metric_key"]
    row_key = gk.reindex(meta["normalized_smiles"]).to_numpy()
    ana = pd.read_parquet(P002 / "analog.parquet")
    ana = ana[ana["qid"].isin(qids)]
    ana["a_pidx"] = pidx_of_key.reindex(row_key[ana["ref_row"].to_numpy()]).to_numpy()
    assert ana["a_pidx"].notna().all()
    ana["sim"] = np.maximum(ana["cos"], ana["cos_nl"])
    out = {}
    for q, t in zip(qids, truth_smiles):
        b = ecfp4_bits(t.split(",")[0])
        a = ana[ana["qid"] == q]
        if b is None or len(a) == 0:
            out[q] = np.nan
            continue
        tf = pack(b)
        best = 0.0
        for _, g in a.groupby("row"):
            top = g.sort_values("sim", ascending=False).head(10)
            best = max(best, float(tanimoto(tf, np.asarray(fp[top["a_pidx"].to_numpy(np.int64)])).max()))
        out[q] = best
    return pd.Series(out)


def ratio_ci(d, base, new, rng):
    """r* = −δ / g (δ = base 分子の平均差、g = new 分子の平均差) の分子 bootstrap CI。"""
    n = len(d)
    idx = rng.integers(0, n, (NB, n))
    db, dn = np.where(base, d, np.nan), np.where(new, d, np.nan)
    dl = np.nanmean(db[idx], 1)
    gn = np.nanmean(dn[idx], 1)
    r = -dl / gn
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    srcs, j_keys = baseline_sources()
    pk = frozenset(pd.read_parquet(WORK / "pubchem_keys.parquet")["key"])
    extra = [Source("pubchem", "structure_db", pk)]
    decl_b, decl_a = {s.name for s in srcs}, {s.name for s in srcs} | {"pubchem"}
    res = {}
    per_mol = {}
    for panel, exs in EXS.items():
        cov_b = coverage_keys(srcs, j_keys, panel)[0]
        cov_a = coverage_keys(srcs + extra, j_keys, panel)[0]
        D, by_ex = [], {}
        for ex in exs:
            de = []
            for sd in SEEDS:
                cb = pd.read_parquet(WORK / "a_lists" / ex / f"s{sd}.parquet")
                ca = pd.read_parquet(WORK / "m2_cands" / ex / f"s{sd}.parquet")
                rb = ranks_from_candidates(cb, q, panel, cov_b, decl_b)
                ra = ranks_from_candidates(ca, q, panel, cov_a, decl_a)
                pr = paired(q, rb, ra, cov_b, cov_a, panel, seed=sd)
                de.append(pr["d"])
                if sd == 0 and ex == exs[0]:
                    qq = q[q["set"] == panel]
                    from casmi.evalv2 import covered_flags
                    base = covered_flags(q, panel, cov_b).to_numpy()
                    new = covered_flags(q, panel, cov_a).to_numpy() & ~base
                    index = qq.index
            by_ex[ex] = float(np.mean(de))
            D.append(np.mean(de, 0))
        d = np.mean(D, 0)
        per_mol[panel] = pd.DataFrame({"d": d, "base": base, "new": new}, index=index)
        r = {"n_mol": len(d), "diff": float(d.mean()), "diff_ci": boot_ci(d, rng), "diff_by_extraction": by_ex,
             "n_base": int(base.sum()), "n_new": int(new.sum()),
             "delta_per_base": float(d[base].mean()), "delta_per_base_ci": boot_ci(d[base], rng),
             "g_per_new": float(d[new].mean()) if new.any() else None,
             "g_per_new_ci": boot_ci(d[new], rng) if new.any() else None}
        if new.sum() > 10:
            r["r_star"] = float(-d[base].mean() / d[new].mean())
            r["r_star_ci"] = ratio_ci(d, base, new, rng)
        res[panel] = r
    # 悲観側の g と人気度の層 (J-alt の新規被覆分子)
    pm = per_mol["J-alt"]
    nq = pm.index[pm["new"]]
    tmax = ana_tmax_truth(list(nq), q.loc[nq, "truth_smiles"].tolist())
    tp = pd.read_parquet(WORK / "truth_pc.parquet").set_index("qid")
    pop = pd.read_parquet(WORK / "popularity" / "popularity.parquet").set_index("cid")
    sid = pop["n_sid"].reindex(tp.loc[nq, "pc_cid"]).to_numpy()
    med_t, med_s = float(np.nanmedian(tmax)), float(np.nanmedian(np.log1p(sid)))
    d, base = pm["d"].to_numpy(), pm["base"].to_numpy()
    strata = {}
    for name, sel in {"ana_tmax_low": tmax.to_numpy() < med_t, "ana_tmax_high": tmax.to_numpy() >= med_t,
                      "pop_low": np.log1p(sid) < med_s, "pop_high": np.log1p(sid) >= med_s}.items():
        new_s = pm["new"].to_numpy().copy()
        new_s[pm["new"].to_numpy()] = sel
        g = d[new_s]
        s = {"n": int(new_s.sum()), "g": float(g.mean()), "g_ci": boot_ci(g, rng)}
        if g.mean() != 0:
            s["r_star"] = float(-d[base].mean() / g.mean())
            s["r_star_ci"] = ratio_ci(d, base, new_s, rng)
        strata[name] = s
    res["J-alt_strata"] = {"ana_tmax_median": med_t, "log1p_sid_median": med_s, **strata}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "judge.json", "w"), ensure_ascii=False, indent=1, default=float)
    pd.concat(per_mol, names=["panel"]).to_parquet(out / "judge_per_molecule.parquet")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
