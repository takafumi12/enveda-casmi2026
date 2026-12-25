#!/usr/bin/env python3
"""PROP-049: 分子ごとに FPNet に入れる spectrum の選択 (base / apos / amh) を J の query 表に付ける。

規則 (PROP-049 §2.1、adduct の文字列で分ける):
  MH = '[M+H]+'、neg = 末尾 '-'、posnon = それ以外の末尾 '+' (J では [M+Na]+・[M+NH4]+・[M-H2O+H]+・[M+K]+・[M-2H2O+H]+)
  apos: MH が 1 本以上ある分子では posnon を外す (MH と neg を残す)
  amh : MH が 1 本以上ある分子では MH だけを残す
  MH が無い分子はどちらも全行のまま。露出 = 規則で 1 行以上外れる分子。
抽出 (tag): t0 = data/processed/p002 (J の 4 panel) / t101・t102 = p005_rs101・rs102 (J-alt)。
出力: data/processed/p049/sel_<tag>.parquet (qs_pos = query_spectra の行位置、qid、set、row、adduct、cls、keep_apos、keep_amh)
      experiments/evidence/p049-g0/exposure.json
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p049_sel.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = {"t0": "data/processed/p002", "t101": "data/processed/p005_rs101", "t102": "data/processed/p005_rs102"}
OUT = os.path.join(ROOT, "data/processed/p049")
EV = os.path.join(ROOT, "experiments/evidence/p049-g0")
MH = "[M+H]+"
KNOWN = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+", "[M-2H2O+H]+",
         "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"}


def row_class(adduct):
    if adduct == MH:
        return "MH"
    if adduct.endswith("-"):
        return "neg"
    assert adduct.endswith("+"), adduct
    return "posnon"


def mol_layer(cls):
    """分子の層: MH なし / MH だけ / MH+neg だけ / MH+posnon (neg なし) / MH+posnon+neg。"""
    s = set(cls)
    if "MH" not in s:
        return "noMH"
    if "posnon" in s:
        return "posnon+neg" if "neg" in s else "posnon"
    return "neg_only" if "neg" in s else "MH_only"


def build(tag):
    d = os.path.join(ROOT, TAGS[tag])
    q = pd.read_parquet(os.path.join(d, "queries.parquet"))
    qs = pd.read_parquet(os.path.join(d, "query_spectra.parquet")).reset_index(drop=True)
    qs["qs_pos"] = np.arange(len(qs))
    meta = pd.read_parquet(os.path.join(ROOT, "data/processed/train_meta.parquet"), columns=["row", "adduct"])
    s = qs.merge(q[["qid", "set"]], on="qid", how="left").merge(meta, on="row", how="left")
    assert len(s) == len(qs) and s["adduct"].notna().all()
    s = s[s["set"].str.startswith("J-")].sort_values("qs_pos").reset_index(drop=True)
    unk = sorted(set(s["adduct"]) - KNOWN)
    assert not unk, f"未知の adduct: {unk}"
    s["cls"] = s["adduct"].map(row_class)
    has_mh = s.groupby("qid")["cls"].transform(lambda x: (x == "MH").any())
    s["keep_apos"] = ~has_mh | (s["cls"] != "posnon")
    s["keep_amh"] = ~has_mh | (s["cls"] == "MH")
    lay = s.groupby("qid")["cls"].agg(mol_layer)
    s["layer"] = s["qid"].map(lay)
    for arm in ("apos", "amh"):
        k = s.groupby("qid")[f"keep_{arm}"]
        assert (k.sum() > 0).all(), f"{tag} {arm}: 選択後に 0 行の分子がある"
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(EV, exist_ok=True)
    rep = {}
    for tag in TAGS:
        s = build(tag)
        s[["qs_pos", "qid", "set", "row", "adduct", "cls", "layer", "keep_apos", "keep_amh"]].to_parquet(
            os.path.join(OUT, f"sel_{tag}.parquet"), index=False)
        m = s.groupby("qid").agg(set=("set", "first"), layer=("layer", "first"),
                                 exp_apos=("keep_apos", lambda x: (~x).any()), exp_amh=("keep_amh", lambda x: (~x).any()))
        rep[tag] = {p: {"n": int(len(g)), "layers": g["layer"].value_counts().to_dict(),
                        "exposed_apos": int(g["exp_apos"].sum()), "exposed_amh": int(g["exp_amh"].sum())}
                    for p, g in m.groupby("set")}
        print(tag, json.dumps(rep[tag], ensure_ascii=False), flush=True)
    json.dump(rep, open(os.path.join(EV, "exposure.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
