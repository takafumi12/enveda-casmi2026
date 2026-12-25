"""PROP-003 §2 #4: forward 予測のジョブ表 (構造 × adduct × CE 成分 × instrument token) を作る (.venv、外部コードなし)。

規則 (事前登録 §2 #4・追記 4a/4b):
  - 予測対象 spectrum = positive かつ [M+H]+ / [M+Na]+
  - CE = collision_energy_ev の各成分 (eV、NCE 由来も変換済み値をそのまま)。欠測は 20 / 40 / 60 eV (ce_missing)
  - instrument token = Orbitrap 系 → "Orbitrap"、それ以外 → "QTOF" (公開 runner の instr_family と同じ判定)
  - variant: main (並べ替え候補 + 正解) / decoy (故障注入 ii-a の同式別構造) / adduct_swap (ii-b、[M+H]+ ↔ [M+Na]+、並べ替え候補のみ)
出力: data/processed/p003/fwd_jobs.parquet (一意ジョブ) / fwd_req.parquet (qid・row・pidx・variant → ジョブ id の対応)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P003 = ROOT / "data/processed/p003"
POOL = ROOT / "data/processed/candidate_db/pool_v1"
MISSING_CE = (20.0, 40.0, 60.0)
SWAP = {"[M+H]+": "[M+Na]+", "[M+Na]+": "[M+H]+"}


def instr_token(s) -> str:
    t = str(s).lower() if s is not None else ""
    orbi = any(x in t for x in ["orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr"])
    return "Orbitrap" if orbi else "QTOF"


def main(tag="", variants=("main", "decoy", "adduct_swap")):
    """tag 付き (事後の追加測定) は既存 fwd_jobs.parquet のジョブを再利用し、足りない分だけ fwd_jobs{tag}_new.parquet に出す。"""
    ct = pd.read_parquet(P003 / f"cand_table{tag}.parquet")
    sp = pd.read_parquet(P003 / f"spectra_table{tag}.parquet")
    sp = sp[sp["covered"]].copy()
    sp["ce_missing"] = sp["n_ce"] == 0
    sp["ces"] = [tuple(round(float(c), 1) for c in v) if len(v) else MISSING_CE for v in sp["ce_ev"]]
    sp["instr"] = [instr_token(x) for x in sp["instrument_type"]]
    pool = pd.read_parquet(POOL / "pool.parquet", columns=["pidx", "smiles"]).set_index("pidx")["smiles"]

    main_c = ct[["qid", "pidx"]].assign(variant="main", src_pidx=ct["pidx"])
    dec = ct[ct["in_rerank"] & (ct["decoy_pidx"] >= 0)]
    dec_c = pd.DataFrame({"qid": dec["qid"], "pidx": dec["pidx"], "variant": "decoy", "src_pidx": dec["decoy_pidx"]})
    swp = ct[ct["in_rerank"]]
    swp_c = pd.DataFrame({"qid": swp["qid"], "pidx": swp["pidx"], "variant": "adduct_swap", "src_pidx": swp["pidx"]})
    req = pd.concat([main_c, dec_c, swp_c], ignore_index=True)
    req = req[req["variant"].isin(variants)]
    req = req.merge(sp[["qid", "row", "adduct", "ces", "instr", "ce_missing"]], on="qid", how="inner")
    req["pred_adduct"] = np.where(req["variant"] == "adduct_swap", req["adduct"].map(SWAP), req["adduct"])
    assert req["pred_adduct"].notna().all()
    req["smiles"] = pool.reindex(req["src_pidx"]).to_numpy()
    assert req["smiles"].notna().all()
    req = req.explode("ces").rename(columns={"ces": "ce"})
    req["ce"] = req["ce"].astype(float)

    jobs = req[["smiles", "pred_adduct", "ce", "instr"]].drop_duplicates().reset_index(drop=True)
    if tag:
        old = pd.read_parquet(P003 / "fwd_jobs.parquet").rename(columns={"adduct": "pred_adduct"})
        jobs = jobs.merge(old, on=["smiles", "pred_adduct", "ce", "instr"], how="left")
        new = jobs["job"].isna()
        jobs.loc[new, "job"] = old["job"].max() + 1 + np.arange(new.sum())
        jobs["job"] = jobs["job"].astype(np.int64)
        jobs[new].rename(columns={"pred_adduct": "adduct"}).to_parquet(P003 / f"fwd_jobs{tag}_new.parquet", index=False)
        print("reuse", int((~new).sum()), "new", int(new.sum()))
    else:
        jobs["job"] = np.arange(len(jobs), dtype=np.int64)
    req = req.merge(jobs, on=["smiles", "pred_adduct", "ce", "instr"], how="left", validate="many_to_one")
    if not tag:
        jobs.rename(columns={"pred_adduct": "adduct"}).to_parquet(P003 / "fwd_jobs.parquet", index=False)
    req[["qid", "row", "pidx", "variant", "src_pidx", "adduct", "pred_adduct", "ce", "instr", "ce_missing", "job"]].to_parquet(
        P003 / f"fwd_req{tag}.parquet", index=False)
    print("jobs", len(jobs), "by adduct", jobs["pred_adduct"].value_counts().to_dict(),
          "by instr", jobs["instr"].value_counts().to_dict(), "structures", jobs["smiles"].nunique())
    print("req rows", len(req), req.groupby("variant")["job"].nunique().to_dict())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--variants", default="main,decoy,adduct_swap")
    a = ap.parse_args()
    main(a.tag, tuple(a.variants.split(",")))
