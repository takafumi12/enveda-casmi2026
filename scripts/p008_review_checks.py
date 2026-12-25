#!/usr/bin/env python3
"""PROP-008 R-2 レビュー対応の確認 (R1 isolation / R2 分子平均の paired CI / R3 J-c1 の入れ替わり / R5 bit 語彙の重なり)。

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p008_review_checks.py
出力: experiments/evidence/p008-own/review_checks.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
P = ROOT / "data/processed"
out = {}

# R1: FPNet 以外の列が A と全候補で一致するか (3 抽出)
fp_cols = {"fp_ll_mean", "fp_ll_max", "fp_ll_mean_rk", "fp_ll_mean_gap"}
r1 = {}
for a_dir, b_dir in [("p002", "p008/own"), ("p005_rs101", "p008/own_rs101"), ("p005_rs102", "p008/own_rs102")]:
    a = pd.read_parquet(P / a_dir / "features_molecule.parquet")
    b = pd.read_parquet(P / b_dir / "features_molecule.parquet")
    assert len(a) == len(b) and (a[["qid", "pidx"]].to_numpy() == b[["qid", "pidx"]].to_numpy()).all()
    cols = [c for c in a.columns if c not in fp_cols | {"qid", "unit", "pidx", "is_truth"}]
    nd = {c: int((~np.isclose(a[c].fillna(-9e9), b[c].fillna(-9e9), rtol=0, atol=0)).sum()) for c in cols}
    r1[b_dir] = {"n_rows": int(len(a)), "n_cols_checked": len(cols), "rows_differing_total": int(sum(nd.values())),
                 "fp_cols_differing_rows": int((~np.isclose(a["fp_ll_mean"], b["fp_ll_mean"])).sum())}
out["R1_isolation"] = r1

# R2: seed 5 本の rr を分子ごとに平均した 1 本の paired 差 (自然被覆、抽出 t0)。採点は共通採点 (casmi.evalv2 + eval_panels の候補源)
sys.path.insert(0, str(ROOT / "scripts"))
from eval_panels import baseline_sources  # noqa: E402

from casmi.evalv2 import boot_ci, coverage_keys, natural_table, ranks_from_candidates  # noqa: E402

q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
srcs, j_keys = baseline_sources()
declared = {x.name for x in srcs}
r2 = {}
rng = np.random.default_rng(0)
for panel in ["J-alt", "J-np", "J-c1"]:
    cover = coverage_keys(srcs, j_keys, panel)[0]
    rra, rrb = [], []
    for s in range(5):
        for root, acc in ((P / "p005_cands/t0", rra), (P / "p008/own_cands/t0", rrb)):
            c = pd.read_parquet(root / f"cands_s{s}.parquet")
            acc.append(natural_table(q, ranks_from_candidates(c, q, panel, cover, declared), cover, panel)["rr"])
    ra, rb = pd.concat(rra, axis=1).mean(1), pd.concat(rrb, axis=1).mean(1)
    d = (rb - ra).to_numpy()
    r2[panel] = {"n_mol": int(len(d)), "a": round(float(ra.mean()), 4), "a_prime": round(float(rb.mean()), 4),
                 "diff": round(float(d.mean()), 4), "ci95": [round(x, 4) for x in boot_ci(d, rng)],
                 "note": "抽出 t0 のみ、ranker seed 0-4 の rr を分子ごとに平均"}
out["R2_seed_averaged_paired"] = r2

from casmi.metric import metric_key  # noqa: E402

truth = pd.DataFrame({"qid": q.index, "tkey": [metric_key(x) for x in q["truth_smiles"]]})
g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "fold"])

# R3: J-c1 で A と A' の hit1 の入れ替わり (seed 0) と lib_max
fa = pd.read_parquet(P / "p002/features_molecule.parquet", columns=["qid", "pidx", "is_truth", "lib_max", "fp_ll_mean_rk"])
fa = fa[fa["qid"].str.startswith("J-c1:")]
tl = fa[fa["is_truth"]].groupby("qid").agg(lib_max=("lib_max", "max"), fp_rk_a=("fp_ll_mean_rk", "min"))
fb = pd.read_parquet(P / "p008/own/features_molecule.parquet", columns=["qid", "is_truth", "fp_ll_mean_rk"])
tl["fp_rk_own"] = fb[fb["qid"].str.startswith("J-c1:") & fb["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()


def hit1(root, s):
    c = pd.read_parquet(root / f"cands_s{s}.parquet")
    c = c[c["qid"].str.startswith("J-c1:") & (c["pos"] == 1)].merge(truth, on="qid")
    return c.set_index("qid")["key"].eq(c.set_index("qid")["tkey"])


r3 = {}
for s in range(5):
    ha, hb = hit1(P / "p005_cands/t0", s), hit1(P / "p008/own_cands/t0", s)
    idx = ha.index.union(hb.index)
    ha, hb = ha.reindex(idx, fill_value=False), hb.reindex(idx, fill_value=False)
    lost, won = idx[ha & ~hb], idx[~ha & hb]
    r3[f"s{s}"] = {"lost_hit1": int(len(lost)), "won_hit1": int(len(won)),
                   "lost_lib_max_median": round(float(tl["lib_max"].reindex(lost).median()), 3) if len(lost) else None,
                   "won_lib_max_median": round(float(tl["lib_max"].reindex(won).median()), 3) if len(won) else None,
                   "lost_truth_fp_rank_own_median": float(tl["fp_rk_own"].reindex(lost).median()) if len(lost) else None}
r3["all_jc1_truth_lib_max_median"] = round(float(tl["lib_max"].median()), 3)
out["R3_jc1_hit1_swaps"] = r3

# R5: bit 語彙を J と評価 fold を除いた頻度で選び直したときの重なり
from casmi.channels.pubfp import _fp_one  # noqa: E402

bits_pub = np.load(P / "p008/public/coco/fp_bits.npy")
gg = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["normalized_smiles", "fold"])
tr = gg.loc[gg["fold"].isin(list("01234")), "normalized_smiles"].drop_duplicates()
allg = gg["normalized_smiles"].drop_duplicates()


def freq(smis, n=20000):
    smis = smis.sample(min(n, len(smis)), random_state=0)
    F = np.stack([f for f in (_fp_one(s) for s in smis) if f is not None]).astype(np.float32)
    return F.mean(0)


f_tr, f_all = freq(tr), freq(allg)
sel_tr = set(np.nonzero((f_tr >= 0.005) & (f_tr <= 0.995))[0])
sel_all = set(np.nonzero((f_all >= 0.005) & (f_all <= 0.995))[0])
pub = set(bits_pub.tolist())
out["R5_vocab"] = {"n_pub": len(pub), "n_sel_trainfolds_20k": len(sel_tr), "n_sel_alltrain_20k": len(sel_all),
                   "jaccard_pub_vs_trainfolds": round(len(pub & sel_tr) / len(pub | sel_tr), 4),
                   "jaccard_pub_vs_alltrain_same_sampling": round(len(pub & sel_all) / len(pub | sel_all), 4),
                   "jaccard_trainfolds_vs_alltrain": round(len(sel_tr & sel_all) / len(sel_tr | sel_all), 4),
                   "note": "各 20,000 構造の抽出で頻度を推定。pub vs alltrain の Jaccard が抽出誤差の目安"}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(ROOT / "experiments/evidence/p008-own/review_checks.json", "w"), ensure_ascii=False, indent=1)
