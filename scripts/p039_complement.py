#!/usr/bin/env python3
"""PROP-039 段 2: F (F100×2) が外した分子のうち D (DreaMS fine-tune、p038 の d1s0_e2) が救える割合を層別する (手元の結果だけ)。

入力 = experiments/evidence/p038-g0/per_molecule.parquet (FP 単独の rr、強制挿入の候補表) と sibling_tc (学習の兄弟の最大 Tc)。
D の有無 = query spectrum のどれかが正イオン・precursor ≤ 1000 (data/processed/p038/row2idx.npy ≥ 0)。
層: np_score (strata_v1 t0) / 分子量 (ExactMolWt) / 極性 (Crippen logP の三分位、境は J-alt) / 学習の兄弟 (nn_tc) / timsTOF 参照の有無。
指標 (層ごと):
  n・n_fail (F の rr < 1)・rescue_D = F が外した分子のうち D 単独の rr > F の rr の割合 (D のある分子だけ)
  fus_gain / fus_loss = 融合 (F_s7 ⊕ D) が F より上 / 下の分子の割合、d_fus = 融合 − F の平均 [95% CI]
  d_D = D 単独 − F_s7 の平均 (D のある分子だけ)
出力: experiments/evidence/p039-comp/complement.json・per_molecule.parquet
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p039_complement.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.evalv2 import boot_ci  # noqa: E402

E38 = ROOT / "experiments/evidence/p038-g0"
OUT = ROOT / "experiments/evidence/p039-comp"
FUS, DAL = "Fs7D_d1s0_e2", "Dalone_d1s0_e2"


def mol_props(smiles: pd.Series) -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors
    RDLogger.DisableLog("rdApp.*")
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s.split(",")[0])  # 正解が複数 (tautomer 等) のときは先頭
        assert m is not None, f"SMILES を読めない: {s}"
        rows.append((Descriptors.ExactMolWt(m), Crippen.MolLogP(m)))
    return pd.DataFrame(rows, columns=["mw", "logp"], index=smiles.index)


def summarize(d: pd.DataFrame) -> dict:
    fail = d["F"] < 1
    dd = d[d["hasd"]]
    fd = dd[dd["F"] < 1]
    ci = boot_ci((d[FUS] - d["F"]).to_numpy(), np.random.default_rng(0)) if len(d) >= 10 else [None, None]
    return {
        "n": int(len(d)), "n_hasd": int(d["hasd"].sum()), "n_fail": int(fail.sum()),
        "rescue_D": round(float((fd[DAL] > fd["F"]).mean()), 4) if len(fd) else None,
        "fus_gain": round(float((d[FUS] > d["F"]).mean()), 4),
        "fus_loss": round(float((d[FUS] < d["F"]).mean()), 4),
        "d_fus": round(float((d[FUS] - d["F"]).mean()), 4),
        "d_fus_ci": [None if c is None else round(float(c), 4) for c in ci],
        "d_D_hasd": round(float((dd[DAL] - dd["Fs7"]).mean()), 4) if len(dd) else None,
        "F": round(float(d["F"].mean()), 4),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(E38 / "per_molecule.parquet").set_index("qid")
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    row2idx = np.load(ROOT / "data/processed/p038/row2idx.npy")
    has_d = qs.assign(h=row2idx[qs["row"].to_numpy()] >= 0).groupby("qid")["h"].any()
    st = pd.read_parquet(ROOT / "data/processed/strata/strata_v1_t0.parquet")
    sets = ["J-alt", "J-np", "J-e180"]
    d = pm[pm["set"].isin(sets)].copy()
    assert len(d) > 0 and d[FUS].notna().all(), "per_molecule が空か融合の列が欠けている"
    d["hasd"] = has_d.reindex(d.index).fillna(False).astype(bool)
    d = d.join(mol_props(q.loc[d.index, "truth_smiles"]))
    d["np_score"] = st["np_score"].reindex(d.index)
    d["tims_ref"] = st["tims_ref"].reindex(d.index)
    miss = d[["np_score", "tims_ref"]].isna().sum()
    print("strata の欠け:", miss.to_dict())
    # 境は J-alt で決めて他の panel に流用 (strata_v1 と同じ作法)
    ja = d[d["set"] == "J-alt"]
    lp_edges = list(np.quantile(ja["logp"], [1 / 3, 2 / 3]))
    d["mw_bin"] = pd.cut(d["mw"], [0, 300, 500, 2000], labels=["<300", "300-500", "≥500"]).astype(str)
    d["logp_bin"] = pd.cut(d["logp"], [-np.inf, *lp_edges, np.inf], labels=["低 (極性高)", "中", "高 (極性低)"]).astype(str)
    d["sib_bin"] = pd.cut(d["nn_tc"], [-1, 0.5, 0.7, 1.01], labels=["<0.5", "0.5-0.7", "≥0.7"], right=False).astype(str)
    axes = {"np_score": "np_score", "mw": "mw_bin", "logp": "logp_bin", "sibling": "sib_bin", "tims_ref": "tims_ref"}
    res = {"logp_edges_jalt": [round(x, 3) for x in lp_edges], "panels": {}}
    for s in sets:
        ds = d[d["set"] == s]
        r = {"all": summarize(ds)}
        for name, col in axes.items():
            r[name] = {str(k): summarize(g) for k, g in ds.groupby(col, observed=True) if len(g) >= 5}
        res["panels"][s] = r
    (OUT / "complement.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    d.reset_index().to_parquet(OUT / "per_molecule.parquet")
    for s in sets:
        a = res["panels"][s]["all"]
        print(f"{s}: n {a['n']} 失敗 {a['n_fail']} rescue_D {a['rescue_D']} 融合 +{a['fus_gain']}/−{a['fus_loss']} d_fus {a['d_fus']} {a['d_fus_ci']}")
        for name in axes:
            for k, v in res["panels"][s][name].items():
                print(f"   {name:9s} {k:12s} n {v['n']:4d} fail {v['n_fail']:4d} rescue {v['rescue_D']} d_fus {v['d_fus']:+.4f} {v['d_fus_ci']} d_D {v['d_D_hasd']}")


if __name__ == "__main__":
    main()
