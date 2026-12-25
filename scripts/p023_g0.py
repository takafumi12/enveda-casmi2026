#!/usr/bin/env python3
"""PROP-023 gate 0 (情報収集): ChEBI/LIPID MAPS 候補 (prvsiyan/chebi-lipidmaps-casmi26) で救える正解の上限。

1. Dataset の SMILES を `casmi.pubchem.process_smiles` (最大 fragment・中和・stereo 除去・元素/質量の規則、PubChem 索引と同じ)
   → `casmi.metric.metric_key` で key 化。壊れた SMILES・規則落ち・Dataset 同梱 key との不一致を数える
   → data/processed/candidate_db/chebi_lm_v1.parquet (key 一意、電荷 0 優先)
2. J-alt (t0/t101/t102) / J-np / J-c1 の分子ごとに、truth_pc_v2 の分類 (base / pubchem_only / nowhere) と
   F100+R1 の判定 arm の被覆 (eval の L1 = 被覆外) に対して:
   a. 正解 key が ChEBI/LM にあるか・query 窓 (±10 ppm、分子内 spectrum の和集合) 内にあるか
   b. PubChem 索引との重なり (pc_in_window / pc_in_truth_mass)
   c. 窓内の ChEBI/LM 候補数 (全体・pool_v1 に無い新規 key)
3. 期待 Δ の上限 = 救える分子 × 被覆後 MRR ÷ n_mol (MRR は F100+R1 の mrr_given_c と PubChem 層の被覆後 MRR の 2 通り)
出力: experiments/evidence/p023-g0/{g0.json, per_molecule.parquet}
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p023_g0.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402
from casmi.pool import MassIndex, dedupe_prefer_neutral, neutral_mass  # noqa: E402
from casmi.pubchem import OK, process_smiles  # noqa: E402

P = ROOT / "data/processed"
SRC = ROOT / "data/external/chebi_lipidmaps"
DB_OUT = P / "candidate_db/chebi_lm_v1.parquet"
EV = ROOT / "experiments/evidence/p023-g0"
QDIRS = {"t0": P / "p002", "t101": P / "p005_rs101", "t102": P / "p005_rs102"}
STRATA = ROOT / "experiments/strata/p020-r1-vs-f100.json"   # F100+R1 (現行の基準線) の分子ごとの rr
TIE = 0.0036   # J-alt の床の tie 幅 (ledger p012-floor-remeasure)


def norm(smi: str):
    r, ss, m, q, _ = process_smiles(smi)
    raw = metric_key(smi) if isinstance(smi, str) else None
    key = metric_key(ss) if r == OK else None
    return r, ss, m, q, key, raw


def build_db() -> pd.DataFrame:
    meta = pickle.load(open(SRC / "bio_meta.pkl", "rb"))
    smi, dkey = list(meta["smiles"]), np.asarray(meta["keys"]).astype(str)
    assert len(smi) == len(dkey) > 0
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 16))) as p:
        res = p.map(norm, smi, chunksize=256)
    df = pd.DataFrame(res, columns=["reason", "smiles", "mass", "charge", "key", "key_raw"])
    df["src_key"], df["src_row"] = dkey, np.arange(len(df))
    df["src_mass"] = np.load(SRC / "bio_mass.npy")
    st = {"n_rows": len(df), "reason": df["reason"].value_counts().to_dict(),
          "raw_parse_fail": int(df["key_raw"].isna().sum()),
          "n_unique_src_key": int(pd.Series(dkey).nunique()),
          "key_ne_src_key": int((df["key"].notna() & (df["key"] != df["src_key"])).sum()),
          "key_ne_key_raw": int((df["key"].notna() & (df["key"] != df["key_raw"])).sum()),
          "mass_absdiff_gt_1mDa": int((df["mass"].notna() & ((df["mass"] - df["src_mass"]).abs() > 1e-3)).sum())}
    ok = df[df["reason"] == OK].copy()
    ok = dedupe_prefer_neutral(ok).sort_values("mass", kind="stable").reset_index(drop=True)
    st["n_unique_key_ok"] = len(ok)
    st["n_unique_key_raw_all"] = int(df["key_raw"].dropna().nunique())
    assert len(ok) > 0
    DB_OUT.parent.mkdir(parents=True, exist_ok=True)
    ok[["key", "smiles", "mass", "charge", "src_key", "src_row"]].to_parquet(DB_OUT, index=False)
    return ok, df, st


def query_masses(qdir: Path, qids: set) -> dict:
    qs = pd.read_parquet(qdir / "query_spectra.parquet")
    qs = qs[qs["qid"].isin(qids)]
    meta = pd.read_parquet(P / "train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    qs = qs.merge(meta, on="row", how="left", validate="many_to_one")
    qs["m"] = neutral_mass(qs["precursor_mz"].to_numpy(), qs["adduct"])
    assert qs["m"].notna().all()
    out = qs.groupby("qid")["m"].apply(np.asarray).to_dict()
    assert set(out) == qids, f"spectrum の無い分子 {len(qids - set(out))}"
    return out


def dist(x) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "p90": float(np.quantile(x, .9)), "max": float(x.max()),
            "mean": float(x.mean()), "top1_share": float(x.max() / x.sum()) if x.sum() > 0 else 0.0}


def main():
    assert rdkit_version_ok()
    EV.mkdir(parents=True, exist_ok=True)
    db, raw, st = build_db()
    print("DB:", json.dumps(st, ensure_ascii=False), flush=True)
    ix = MassIndex(db)
    db_keys = set(db["key"])
    raw_keys = set(raw["key_raw"].dropna())
    pool_keys = set(pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key"])["key"])
    st["n_new_vs_pool_v1"] = len(db_keys - pool_keys)

    tp = pd.read_parquet(P / "p010/truth_pc_v2/truth_pc.parquet")
    tp = tp[tp["set"].isin(["J-alt", "J-np", "J-c1"])].reset_index(drop=True)
    strata = json.load(open(STRATA))
    rr = {}
    for pnl, d in strata["panels"].items():
        rr.update(dict(zip(d["mol"]["qid"], d["mol"]["rr"])))
    tp["rr_f100r1"] = tp["qid"].map(rr)
    assert tp["rr_f100r1"].notna().all(), "F100+R1 の rr が欠落"
    # 現行 arm の被覆 = eval の L1 の反対: base ∪ PubChem 差し込み key の和集合 (eval と同じ key 集合)
    pk = set(pd.read_parquet(P / "p020/judge_f100r1/pubchem_keys_union.parquet")["key"])
    tp["cov_f100r1"] = [bool(set(k) & pk) or b for k, b in zip(tp["truth_keys"], tp["base_cov"])]

    rows = []
    for ex, qdir in QDIRS.items():
        sub = tp if ex == "t0" else tp[tp["set"] == "J-alt"]
        ms = query_masses(qdir, set(sub["qid"]))
        for r in sub.itertuples():
            w = ix.window(ms[r.qid])
            wk = db["key"].to_numpy()[w]
            tk = set(r.truth_keys)
            rows.append({"qid": r.qid, "set": r.set, "ex": ex, "cls": r.cls, "cov_f100r1": r.cov_f100r1,
                         "pc_in_window": r.pc_in_window, "pc_in_truth_mass": r.pc_in_truth_mass,
                         "pc_window_n": r.pc_window_n, "rr_f100r1": r.rr_f100r1,
                         "chebi_key": bool(tk & db_keys), "chebi_key_raw": bool(tk & raw_keys),
                         "chebi_in_window": bool(tk & set(wk)),
                         "win_n": int(len(w)), "win_new_n": int(sum(k not in pool_keys for k in wk))})
    pm = pd.DataFrame(rows)
    pm.to_parquet(EV / "per_molecule.parquet", index=False)

    # PubChem 層の被覆後 MRR: pubchem_only (base 外で PubChem 窓に正解) の F100+R1 での rr 平均 (J-alt)
    t0 = pm[pm["ex"] == "t0"]
    ja = t0[t0["set"] == "J-alt"]
    mrr_pc_layer = float(ja.loc[ja["cls"] == "pubchem_only", "rr_f100r1"].mean())
    ev = json.load(open(ROOT / "experiments/evidence/p020-r1/vs_f100/eval_v2.json"))
    mrr_gc = {p: ev["arm"]["summary"][p]["mrr_given_c_fixed_mean"] for p in ["J-alt", "J-np", "J-c1"]}

    res = {"db": st, "mrr_pc_layer_jalt": mrr_pc_layer, "mrr_given_c_f100r1": mrr_gc, "tie": TIE, "panels": {}}
    for pnl in ["J-alt", "J-np", "J-c1"]:
        d = pm[pm["set"] == pnl]
        n_mol = d["qid"].nunique()
        by_ex = {}
        for ex, e in d.groupby("ex"):
            unc = e[~e["cov_f100r1"]]                 # 現行 arm で被覆外 (L1)
            nb = e[e["cls"] != "base"]                # COCONUT ∪ train の外
            resc = unc[unc["chebi_in_window"]]
            by_ex[ex] = {
                "n_mol": int(len(e)), "n_uncovered_f100r1": int(len(unc)), "n_nonbase": int(len(nb)),
                "a_chebi_key_uncovered": int(unc["chebi_key"].sum()),
                "a_chebi_key_raw_uncovered": int(unc["chebi_key_raw"].sum()),
                "a_chebi_in_window_uncovered": int(len(resc)),
                "b_rescue_pc_in_truth_mass": int(resc["pc_in_truth_mass"].sum()),
                "b_rescue_not_in_pubchem": int((~resc["pc_in_truth_mass"]).sum()),
                "nonbase_pubchem_only_chebi_in_window": int(nb.loc[nb["cls"] == "pubchem_only", "chebi_in_window"].sum()),
                "nonbase_pubchem_only_chebi_in_window_rr0": int(
                    (nb.loc[nb["cls"] == "pubchem_only", "chebi_in_window"] & (nb.loc[nb["cls"] == "pubchem_only", "rr_f100r1"] == 0)).sum()),
                "nonbase_nowhere_chebi_in_window": int(nb.loc[nb["cls"] == "nowhere", "chebi_in_window"].sum()),
                "base_chebi_in_window": int(e.loc[e["cls"] == "base", "chebi_in_window"].sum()),
                "c_win_n_all": dist(e["win_n"]), "c_win_new_n_all": dist(e["win_new_n"]),
                "c_win_n_rescued": dist(resc["win_n"]), "c_win_new_n_rescued": dist(resc["win_new_n"]),
                "c_frac_mol_win_new_gt0": float((e["win_new_n"] > 0).mean()),
            }
        n_res = np.mean([v["b_rescue_not_in_pubchem"] for v in by_ex.values()])
        n_res_all = np.mean([v["a_chebi_in_window_uncovered"] for v in by_ex.values()])
        mrrs = {"mrr_given_c_f100r1": mrr_gc[pnl], "mrr_pc_layer_jalt": mrr_pc_layer}
        res["panels"][pnl] = {
            "n_mol": int(n_mol), "by_extraction": by_ex,
            "n_rescue_not_in_pubchem_mean_ex": float(n_res), "n_rescue_all_mean_ex": float(n_res_all),
            "delta_upper": {k: float(n_res * v / n_mol) for k, v in mrrs.items()},
            "delta_upper_incl_pubchem_overlap": {k: float(n_res_all * v / n_mol) for k, v in mrrs.items()},
        }
    ja_d = res["panels"]["J-alt"]["delta_upper"]
    res["reading"] = {"rule": f"救える分子 (PubChem に入らない) の期待 ΔJ-alt > {TIE} なら起案に値する、以下なら閉じる",
                      "max_delta_upper": max(ja_d.values()),
                      "verdict": "起案に値する" if max(ja_d.values()) > TIE else "閉じる"}
    json.dump(res, open(EV / "g0.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ["mrr_pc_layer_jalt", "mrr_given_c_f100r1", "reading"]}, ensure_ascii=False, indent=1))
    for pnl, v in res["panels"].items():
        print(pnl, "n_mol", v["n_mol"], "rescue(not PC)", v["n_rescue_not_in_pubchem_mean_ex"], "Δ", v["delta_upper"])
        for ex, b in v["by_extraction"].items():
            print("  ", ex, {k: b[k] for k in b if not k.startswith("c_")})
            print("     win all", b["c_win_n_all"], "\n     win new", b["c_win_new_n_all"], "\n     win new rescued", b["c_win_new_n_rescued"])


if __name__ == "__main__":
    main()
