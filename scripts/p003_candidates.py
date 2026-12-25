"""PROP-003 §2 #3: 模擬組み込みの候補表と予測条件の表 (外部コードは使わない)。

入力 (読み取り専用): PROP-002 A v2 seed 0 の出力 (ranker/scores_s0・ranks_s0)、cand / features_molecule、pool_v1、train_meta。
出力:
  data/processed/p003/cand_table.parquet  — 分子 × 候補 (A の top-K=25 + 正解 + 故障注入用の同式 decoy)
  data/processed/p003/spectra_table.parquet — 分子 × query spectrum (adduct / CE / 予測対象か)
  experiments/evidence/p003-gate0/cand_summary.json — 層別 n・予測件数の見積 (R7)

規則:
  - 並べ替え集合 (in_rerank) は A の上位 K=25 のみ。正解が 26 位以下なら並べ替え集合に入れない (選択的に足すと答えになる)。
    正解は診断 (予測失敗率・対の勝率) 用に予測対象へ含める
  - decoy = 各 rerank 候補と同式で、窓内の rerank 外の別構造を 1 つ (seed 0)。無ければ rerank 内の別の同式候補、それも無ければ欠測
  - 予測対象 spectrum: positive かつ adduct ∈ {[M+H]+, [M+Na]+} (§2 #4)。CE は collision_energy_ev の各成分 (eV)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P002 = ROOT / "data/processed/p002"
POOL = ROOT / "data/processed/candidate_db/pool_v1"
OUT = ROOT / "data/processed/p003"
EV = ROOT / "experiments/evidence/p003-gate0"
PANELS = ["J-np", "J-alt"]
K = 25
COV = ("[M+H]+", "[M+Na]+")


def main(panels=PANELS, tag=""):
    """tag 付きは事後・探索的な追加測定 (例: _jc1 = J-c1、PROP-003 R-2 C3)。既定は事前登録どおり J-np / J-alt。"""
    OUT.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    q = pd.read_parquet(P002 / "queries.parquet")
    q = q[q["set"].isin(panels)].set_index("qid")
    sc = pd.read_parquet(P002 / "ranker" / "scores_s0.parquet")
    sc = sc[sc["unit"].isin(q.index)].rename(columns={"unit": "qid"})
    ranks = pd.read_parquet(P002 / "ranker" / "ranks_s0.parquet").set_index("qid")
    cand = pd.read_parquet(P002 / "cand.parquet")
    cand = cand[cand["qid"].isin(q.index)]
    feat = pd.read_parquet(P002 / "features_molecule.parquet", columns=["qid", "pidx", "lib_nref", "lib_max"])
    feat = feat[feat["qid"].isin(q.index)]
    pool = pd.read_parquet(POOL / "pool.parquet", columns=["pidx", "key", "smiles", "formula"]).set_index("pidx")

    # scores は窓内の全候補を持つはず: cand と件数・truth を突合
    n_sc = sc.groupby("qid").size()
    n_cd = cand.groupby("qid").size()
    assert (n_sc.reindex(n_cd.index).fillna(0) == n_cd).all(), "scores_s0 と cand の窓内件数が不一致"
    sc = sc.merge(cand[["qid", "pidx", "is_truth"]], on=["qid", "pidx"], how="left", validate="one_to_one")
    sc = sc.merge(feat, on=["qid", "pidx"], how="left", validate="one_to_one")
    assert sc["is_truth"].notna().all() and sc["lib_nref"].notna().all()
    sc["formula"] = pool["formula"].reindex(sc["pidx"]).to_numpy()
    assert sc["formula"].notna().all()

    # 正解の順位は ranks_s0 と一致すること (pos は 1 始まり、正解の最良 pos)
    tpos = sc[sc["is_truth"]].groupby("qid")["pos"].min()
    rk = ranks["rank_full"].reindex(q.index).fillna(0).astype(int)
    chk = tpos.reindex(q.index).fillna(0).astype(int)
    assert (chk == rk).all(), f"正解順位の不一致 {(chk != rk).sum()} 件"

    rows = []
    for qid, g in sc.groupby("qid", sort=True):
        g = g.sort_values("pos")
        top = g[g["pos"] <= K].copy()
        top["in_rerank"] = True
        tru = g[g["is_truth"] & (g["pos"] > K)].copy()
        tru["in_rerank"] = False
        part = pd.concat([top, tru])
        part["role"] = np.where(part["is_truth"], "truth", "cand")
        top1_formula = top["formula"].iloc[0]
        t_form = set(g.loc[g["is_truth"], "formula"])
        part["same_formula_truth"] = part["formula"].isin(t_form)
        part["same_formula_top1"] = part["formula"] == top1_formula
        # 故障注入 (ii-a) 用 decoy: 同式の別構造
        outside = g[g["pos"] > K]
        dec = []
        for _, r in top.iterrows():
            pool_out = outside.loc[outside["formula"] == r["formula"], "pidx"].to_numpy()
            pool_in = top.loc[(top["formula"] == r["formula"]) & (top["pidx"] != r["pidx"]), "pidx"].to_numpy()
            if len(pool_out):
                dec.append((int(rng.choice(pool_out)), "outside"))
            elif len(pool_in):
                dec.append((int(rng.choice(pool_in)), "inside"))
            else:
                dec.append((-1, "none"))
        dmap = dict(zip(top["pidx"], dec))
        part["decoy_pidx"] = [dmap.get(p, (-1, "na"))[0] for p in part["pidx"]]
        part["decoy_src"] = [dmap.get(p, (-1, "na"))[1] for p in part["pidx"]]
        rows.append(part)
    ct = pd.concat(rows, ignore_index=True)
    ct["panel"] = ct["qid"].str.split(":").str[0]
    ct["key"] = pool["key"].reindex(ct["pidx"]).to_numpy()
    ct["smiles"] = pool["smiles"].reindex(ct["pidx"]).to_numpy()
    assert ct["smiles"].notna().all()
    ct = ct.rename(columns={"s": "a_score", "pos": "a_pos"})
    ct = ct[["qid", "panel", "pidx", "key", "smiles", "formula", "a_pos", "a_score", "is_truth", "in_rerank", "role",
             "lib_nref", "lib_max", "same_formula_truth", "same_formula_top1", "decoy_pidx", "decoy_src"]]
    ct.to_parquet(OUT / f"cand_table{tag}.parquet", index=False)

    # 分子の属性: 段 (hit1 / L4 / L3 / 窓外) と L4-noref
    mol = pd.DataFrame({"qid": q.index, "panel": q["set"].to_numpy(), "rank": rk.to_numpy()})
    mol["stage"] = np.select([mol["rank"] == 1, mol["rank"].between(2, K), mol["rank"] > K], ["hit1", "L4", "L3"], "out")
    top1 = ct[ct["a_pos"] == 1].set_index("qid")
    mol["top1_has_ref"] = (top1["lib_nref"].reindex(mol["qid"]) > 0).to_numpy()
    mol["L4_noref"] = (mol["stage"] == "L4") & ~mol["top1_has_ref"]

    # spectrum 条件
    qs = pd.read_parquet(P002 / "query_spectra.parquet")
    qs = qs[qs["qid"].isin(q.index)]
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
                                    "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"])
    sp = qs.merge(meta, on="row", how="left", validate="many_to_one")
    assert sp["adduct"].notna().all()
    sp["covered"] = sp["adduct"].isin(COV) & (sp["ionization_mode"].astype(str).str.lower().str.startswith("pos"))
    sp["n_ce"] = [0 if v is None else len(v) for v in sp["collision_energy_ev"]]
    sp["ce_ev"] = [[] if v is None else [float(x) for x in v] for v in sp["collision_energy_ev"]]
    sp = sp.drop(columns=["collision_energy_ev"])
    sp.to_parquet(OUT / f"spectra_table{tag}.parquet", index=False)
    cov_mol = sp.groupby("qid")["covered"].any()
    mol["has_covered"] = cov_mol.reindex(mol["qid"]).fillna(False).to_numpy()
    mol.to_parquet(OUT / f"mol_table{tag}.parquet", index=False)

    # 予測件数の見積: (構造, adduct, CE 成分) の一意数。CE 欠測は 1 件 (runner 既定の扱いは ③ で決める) と数える
    cov = sp[sp["covered"]]
    cond = []
    for _, r in cov.iterrows():
        ces = r["ce_ev"] if len(r["ce_ev"]) else [np.nan]
        for c in ces:
            cond.append((r["qid"], r["adduct"], r["ionization_mode"], c))
    cond = pd.DataFrame(cond, columns=["qid", "adduct", "mode", "ce"]).drop_duplicates()
    need = pd.concat([ct[["qid", "pidx"]],
                      ct.loc[ct["decoy_pidx"] >= 0, ["qid", "decoy_pidx"]].rename(columns={"decoy_pidx": "pidx"})])
    need = need.drop_duplicates()
    jobs = need.merge(cond, on="qid")
    jobs["key"] = pool["key"].reindex(jobs["pidx"]).to_numpy()
    n_jobs = int(jobs[["key", "adduct", "ce"]].astype(str).drop_duplicates().shape[0])

    summ = {"K": K, "seed": 0, "source": "PROP-002 A v2 seed 0 (ranker/scores_s0)", "panels": {}}
    for p in panels:
        m = mol[mol["panel"] == p]
        c = ct[ct["panel"] == p]
        s = sp[sp["qid"].isin(m["qid"])]
        summ["panels"][p] = {
            "n_mol": int(len(m)),
            "stage_counts": m["stage"].value_counts().to_dict(),
            "n_L4_noref": int(m["L4_noref"].sum()),
            "n_mol_has_covered": int(m["has_covered"].sum()),
            "n_L4_noref_has_covered": int((m["L4_noref"] & m["has_covered"]).sum()),
            "n_hit1_has_covered": int(((m["stage"] == "hit1") & m["has_covered"]).sum()),
            "n_spectra": int(len(s)), "n_spectra_covered": int(s["covered"].sum()),
            "covered_adduct": s.loc[s["covered"], "adduct"].value_counts().to_dict(),
            "covered_ce_missing": int((s["covered"] & (s["n_ce"] == 0)).sum()),
            "covered_ce_multi": int((s["covered"] & (s["n_ce"] > 1)).sum()),
            "covered_ce_units": s.loc[s["covered"], "collision_energy_orig_units"].astype(str).value_counts().to_dict(),
            "n_cand_rows": int(len(c)), "n_rerank_rows": int(c["in_rerank"].sum()),
            "truth_in_rerank": int((c["is_truth"] & c["in_rerank"]).sum()),
            "rerank_same_formula_truth_frac": float(c.loc[c["in_rerank"] & ~c["is_truth"], "same_formula_truth"].mean()),
            "decoy_src": c.loc[c["in_rerank"], "decoy_src"].value_counts().to_dict(),
        }
    summ["n_unique_structures"] = int(pool["key"].reindex(need["pidx"].unique()).nunique())
    summ["n_prediction_jobs_struct_adduct_ce"] = n_jobs
    json.dump(summ, open(EV / f"cand_summary{tag}.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default=",".join(PANELS))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.panels.split(","), a.tag)
