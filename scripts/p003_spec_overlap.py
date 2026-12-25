"""PROP-003 追記 2a: spectrum 単位の MSG 重なり (構造 key を問わない) と、in_msg の最終定義 (構造 OR spectrum)。

J-np / J-alt の予測対象 spectrum それぞれについて、MSG の同 adduct・|Δprecursor| ≤ 0.01 の spectrum との
0.01 Da 丸め・√強度 cosine の最大を取り、≥ 0.99 なら「query spectrum 自体が MSG に含まれる」とする。MSG 1.0 / 1.5 で別々に。
入力: p003_msg_overlap.py の mol_msg.parquet (構造単位の in_msg を in_msg_struct に改名して保持)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MSG = ROOT / "data/external/massspecgym"
P003 = ROOT / "data/processed/p003"
EV = ROOT / "experiments/evidence/p003-gate0"
COS_MIN, PREC_TOL = 0.99, 0.01


def vec(mz, it):
    d = {}
    for m, v in zip(np.round(np.asarray(mz, float), 2), np.sqrt(np.clip(np.asarray(it, float), 0, None))):
        d[m] = d.get(m, 0.0) + v
    return d


def cos(a, b):
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = np.sqrt(sum(v * v for v in a.values())); nb = np.sqrt(sum(v * v for v in b.values()))
    return float(num / (na * nb)) if na > 0 and nb > 0 else 0.0


def main():
    sp = pd.read_parquet(P003 / "spectra_table.parquet")
    sp = sp[sp["covered"]].reset_index(drop=True)
    tr = pd.read_parquet(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities"])
    out = sp[["qid", "row", "adduct", "precursor_mz"]].copy()
    for ver, f in [("1.0", "MassSpecGym.tsv"), ("1.5", "MassSpecGym1.5.tsv")]:
        m = pd.read_csv(MSG / f, sep="\t", usecols=["identifier", "adduct", "precursor_mz", "mzs", "intensities"])
        best, best_id = [], []
        by = {a: g.sort_values("precursor_mz").reset_index(drop=True) for a, g in m.groupby("adduct")}
        for _, r in sp.iterrows():
            g = by.get(r["adduct"])
            b, bid = 0.0, ""
            if g is not None:
                pm = g["precursor_mz"].to_numpy()
                lo, hi = np.searchsorted(pm, r["precursor_mz"] - PREC_TOL), np.searchsorted(pm, r["precursor_mz"] + PREC_TOL, "right")
                if hi > lo:
                    a = vec(tr.at[r["row"], "ms2_mzs"], tr.at[r["row"], "ms2_normalized_intensities"])
                    for j in range(lo, hi):
                        c = cos(a, vec([float(x) for x in g.at[j, "mzs"].split(",")],
                                       [float(x) for x in g.at[j, "intensities"].split(",")]))
                        if c > b:
                            b, bid = c, g.at[j, "identifier"]
            best.append(b); best_id.append(bid)
        out[f"max_cos_{ver}"] = best
        out[f"best_id_{ver}"] = best_id
    out.to_parquet(P003 / "spec_msg_any.parquet", index=False)

    mol = pd.read_parquet(P003 / "mol_msg.parquet")
    if "in_msg_struct" not in mol.columns:
        mol = mol.rename(columns={"in_msg": "in_msg_struct"})
    for ver in ["1.0", "1.5"]:
        hit = out.loc[out[f"max_cos_{ver}"] >= COS_MIN, "qid"].unique()
        mol[f"in_msg_spec_{ver}"] = mol["qid"].isin(hit)
    mol["in_msg"] = mol["in_msg_struct"] | mol["in_msg_spec_1.5"]
    mol.to_parquet(P003 / "mol_msg.parquet", index=False)

    summ = {}
    for p in ["J-np", "J-alt"]:
        m = mol[mol["panel"] == p]
        e = m["has_covered"]
        summ[p] = {"n_mol": int(len(m)), "in_msg_struct": int(m["in_msg_struct"].sum()),
                   "in_msg_spec_1.5": int(m["in_msg_spec_1.5"].sum()), "in_msg_spec_1.0": int(m["in_msg_spec_1.0"].sum()),
                   "spec_only_not_struct": int((m["in_msg_spec_1.5"] & ~m["in_msg_struct"]).sum()),
                   "in_msg_final": int(m["in_msg"].sum()),
                   "eligible_msg_out": int((e & ~m["in_msg"]).sum()), "eligible_msg_in": int((e & m["in_msg"]).sum()),
                   "eligible_msg_out_by_stage": m[e & ~m["in_msg"]]["stage"].value_counts().to_dict(),
                   "eligible_msg_out_L4_noref": int((e & ~m["in_msg"] & m["L4_noref"]).sum()),
                   "eligible_msg_out_nn_band": m[e & ~m["in_msg"]]["nn_band"].value_counts().to_dict()}
    s = json.load(open(EV / "msg_overlap.json"))
    s["final_in_msg (struct OR spectrum, 1.5)"] = summ
    s["spectrum_rule"] = {"cos_min": COS_MIN, "prec_tol": PREC_TOL, "binning": "0.01 Da round, sqrt intensity"}
    json.dump(s, open(EV / "msg_overlap.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
