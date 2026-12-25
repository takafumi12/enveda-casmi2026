"""PROP-066: 公開 Dataset casmi26-natural-product-panel-benchmark が攻めを測れる天然物 panel になるかの下調べ (info)。

読むだけ + 小さい集計。出力は experiments/evidence/p066/ (panel_check.json・per_molecule.parquet)。
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p066_panel.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

P = ROOT / "data/processed"
B = ROOT / "data/external/np-panel-bench"
OUT = ROOT / "experiments/evidence/p066"
OUT.mkdir(parents=True, exist_ok=True)
NP_LIB = "enveda-np-examples"
E180_POP_T3 = 1.61  # E180-MH の正解 log pop の三分位の上の境 (PROP-054 §6、p054-g0)


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {k: round(float(v), 3) for k, v in zip(["p10", "p25", "p50", "p75", "p90"], np.percentile(x, [10, 25, 50, 75, 90]))} | {"n": int(len(x))}


res = {}

# ---- 1. 分子の同一性: bench の 250 vs 手元 J-np (metric key) ----
panel = pd.read_parquet(B / "panel.parquet")
assert len(panel) == 250 and panel.molecule.is_unique
g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "group_id", "fold", "main_lib", "np_score"])
pan = pd.read_parquet(P / "splits/split_v2/panels.parquet")
jnp = pan[pan.panel == "J-np"].copy()
assert len(jnp) == 250
jnp["key"] = [metric_key(s) for s in jnp.truth_smiles]
assert jnp.key.notna().all()
gk = g.dropna(subset=["metric_key"]).groupby("group_id").metric_key.apply(set)
jnp_keys_all = set().union(*[gk[x] for x in jnp.group_id])  # group の別名 key も含める
bench = set(panel.molecule)
res["identity"] = {
    "bench_n": len(bench), "jnp_n": int(jnp.key.nunique()),
    "bench_in_jnp_truth_key": len(bench & set(jnp.key)),
    "bench_in_jnp_group_keys": len(bench & jnp_keys_all),
    "bench_not_in_jnp": sorted(bench - jnp_keys_all),
    "jnp_not_in_bench": sorted(set(jnp.key) - bench),
    "spectra_bench": int(panel.n_spectra.sum()), "spectra_jnp": int(jnp.n_spectra.sum()),
}

# ---- 2. spectrum の構成 (train の np-examples の行) ----
tm = pd.read_parquet(P / "train_meta.parquet", columns=["row", "ingest_lib", "normalized_smiles", "instrument_type", "adduct", "ionization_mode"])
lk = pd.read_parquet(P / "label_keys.parquet", columns=["normalized_smiles", "metric_key"])
tm = tm.merge(lk, on="normalized_smiles", how="left")
assert tm.metric_key.notna().mean() > 0.99
npr = tm[tm.ingest_lib == NP_LIB]
res["spectra"] = {
    "np_rows": int(len(npr)),
    "np_structures": int(npr.metric_key.nunique()),
    "instrument": npr.instrument_type.value_counts(dropna=False).to_dict(),
    "adduct_top": npr.adduct.value_counts().head(10).to_dict(),
    "mode": npr.ionization_mode.value_counts().to_dict(),
    "mol_has_MH": float(npr.groupby("metric_key").adduct.apply(lambda a: (a == "[M+H]+").any()).mean()),
}

# ---- 3. 正解の構造が train の他ライブラリ・MSG にあるか (学習への露出) ----
oth = tm[(tm.ingest_lib != NP_LIB) & tm.metric_key.isin(bench)]
per = pd.DataFrame({"molecule": sorted(bench)})
per["n_other_lib_rows"] = per.molecule.map(oth.groupby("metric_key").size()).fillna(0).astype(int)
per["other_libs"] = per.molecule.map(oth.groupby("metric_key").ingest_lib.apply(lambda s: ",".join(sorted(set(s))))).fillna("")
msg = set(pd.read_parquet(P / "p003/msg_keys.parquet").key.dropna())
assert len(msg) > 25_000
per["in_msg"] = per.molecule.isin(msg)
res["exposure"] = {
    "mol_with_other_lib_spectra": int((per.n_other_lib_rows > 0).sum()),
    "other_lib_count": oth.groupby("ingest_lib").metric_key.nunique().sort_values(ascending=False).to_dict(),
    "mol_in_msg (GLACIER/ICEBERG の学習構造)": int(per.in_msg.sum()),
    "jnp_fold_in_split_v2": g[g.metric_key.isin(bench)].fold.value_counts().to_dict(),
}

# ---- 4. 正解の知名度・PubChem 窓の被覆 (bench の PubChem 表) ----
cand = pd.read_parquet(B / "pubchem_candidates.parquet")
cand["molecule"] = cand.molecule.astype(str)
cand["pop"] = cand.log_substances + cand.log_pubmed
tr = cand[cand.is_truth]
tpop = tr.groupby("molecule")["pop"].max()
win_n = cand.groupby("molecule").size()
# 窓の中で正解より pop が高い行の割合 (connectivity 単位で 1 行に寄せる)
cc = cand.groupby(["molecule", "connectivity"], observed=True)["pop"].max().reset_index()
pct = {}
for m, sub in cc.groupby("molecule"):
    if m in tpop.index:
        pct[m] = float((sub["pop"] < tpop[m]).mean())
per["truth_in_pubchem_window"] = per.molecule.isin(tpop.index)
per["truth_pop"] = per.molecule.map(tpop)
per["truth_pop_pct_in_window"] = per.molecule.map(pct)
per["truth_in_ahmed_pool"] = per.molecule.map(tr.groupby("molecule").in_pool.any())
per["np_flag_truth"] = per.molecule.map(tr.groupby("molecule").np_flags.max())
res["popularity"] = {
    "truth_pop (log_substances+log_pubmed)": q(per.truth_pop),
    "frac_truth_pop_gt_E180_T3": float((per.truth_pop.dropna() > E180_POP_T3).mean()),
    "truth_pop_percentile_in_window": q(per.truth_pop_pct_in_window),
    "ref_E180_MH_truth_pop_p50 (p054-g0)": 1.39,
}
res["coverage"] = {
    "truth_in_pubchem_window": int(per.truth_in_pubchem_window.sum()),
    "truth_in_ahmed_pool (bench in_pool)": int(per.truth_in_ahmed_pool.fillna(False).sum()),
    "pubchem_window_rows": q(win_n.reindex(sorted(bench)).fillna(0)),
}

# ---- 5. identity control: README の PubChem 経路の再生 (0.51 / 0.97) と pop の効き ----
c2 = cand[np.isfinite(cand.fpnet_score)].copy()
c2["z"] = c2.groupby("molecule").fpnet_score.transform(lambda x: (x - x.mean()) / x.std())


def mrr25(score, frame=c2):
    rr = {}
    for mol, gg in frame.assign(s=score).groupby("molecule"):
        gg = gg[~gg.in_pool | gg.is_truth].sort_values("s", ascending=False)
        ident = np.where(gg.scorer_key != "", gg.scorer_key, gg.connectivity)
        first = ~pd.Series(ident).duplicated().values
        r = np.flatnonzero(gg.is_truth.values[first])
        rr[mol] = 1 / (r[0] + 1) if len(r) and r[0] < 25 else 0.0
    return pd.Series(rr).reindex(sorted(bench)).fillna(0.0)


rr_fz = mrr25(c2.z)
rr_pop = {w: mrr25(c2.z + w * c2["pop"]) for w in (0.05, 0.1, 0.25)}
per = per.set_index("molecule")
per["rr_pc_fz"] = rr_fz
for w, r in rr_pop.items():
    per[f"rr_pc_fz_pop{w}"] = r
d = rr_pop[0.25] - rr_fz
res["pubchem_replay"] = {
    "mrr_fz_only": round(float(rr_fz.mean()), 4),
    **{f"mrr_fz+{w}pop": round(float(r.mean()), 4) for w, r in rr_pop.items()},
    "readme_claim": "0.51 / 0.97 (簡略版のプロトコル)",
    "sd_rr_pop0.25": round(float(rr_pop[0.25].std()), 4),
    "sd_paired_diff_pop0.25_vs_fz": round(float(d.std()), 4),
    # paired の MDE (両側 5%・検出力 80%): 2.8 × SD(差) / √n を、差の SD が 0.05-0.20 の範囲で
    "mde_paired_by_sd_diff": {str(s): round(2.8 * s / np.sqrt(250), 4) for s in (0.05, 0.1, 0.2)},
}

# ---- 6. main の 3 シナリオ: 正解の順位 (公開 v4 main engine、fpnet_0 = A) ----
mc = pd.read_parquet(B / "main_candidates.parquet")
mc["molecule"] = mc.molecule.astype(str)
mc["scenario"] = mc.scenario.astype(str)
sc = {}
for s, gg in mc.groupby("scenario"):
    tr_rank = gg[gg.is_truth].groupby("molecule")["rank"].min().reindex(sorted(bench))
    rr = np.where(tr_rank.notna() & (tr_rank <= 25), 1 / tr_rank, 0.0)
    sc[s] = {"n_mol_with_list": int(gg.molecule.nunique()), "truth_in_list": int(tr_rank.notna().sum()),
             "ranker_only_mrr25 (pop 並べ替え前)": round(float(np.nanmean(rr)), 4), "top1": int((tr_rank == 1).sum())}
    per[f"main_rank_{s}"] = tr_rank
res["main_scenarios"] = sc

per.reset_index().to_parquet(OUT / "per_molecule.parquet", index=False)
json.dump(res, open(OUT / "panel_check.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
