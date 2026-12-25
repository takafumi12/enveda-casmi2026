"""PROP-065 (info): GLACIER を train で fine-tune する場合に使える spectrum の数を数える (学習はしない)。

数えるもの:
  1. 学習に使える行 = split_v2 の J 以外・label_conflict でない・CE が既知、を ライブラリ × 装置 × adduct × CE の本数で
  2. enveda-180 (timsTOF) の構造の NP らしさ (np_score)・MassSpecGym との重なり (p003 の msg_keys = metric key)
  3. 評価に使う層 (J-np・J-e180・J-alt・E180 外部 panel) の MSG との重なり・[M+H]+ を持つ割合
  4. 系列の兄弟: 評価分子の正解と、学習に入る構造 (J 以外の全 train / enveda-180 だけ) の ECFP4 最大 Tanimoto

出力: experiments/evidence/p065-s1/data_counts.json・sib_maxsim.parquet
実行: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p065_data.py
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "experiments/evidence/p065-s1"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
TOP_ADDUCTS = ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H]-", "[M+K]+", "[M]+"]
# GLACIER の adduct 語彙 (ms_pred.common.ion2onehot_pos) にある型。公式 ckpt は [M+H]+ だけで学習 (MSG simulation challenge)
GL_VOCAB = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M+NH4]+", "[M]+", "[M-2H2O+H]+", "[M+H-CH2O2]+", "[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M-H-CO2]-", "[M+CH2O2-H]-"}
_GEN = None


def _fp(smi):
    global _GEN
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return None if m is None else DataStructs.BitVectToText(_GEN.GetFingerprint(m))


_LIB = {}


def _init(lib_bits):
    _LIB["lib"] = [DataStructs.CreateFromBitString(b) for b in lib_bits]


def _maxsim_w(q):
    qv = DataStructs.CreateFromBitString(q)
    return float(max(DataStructs.BulkTanimotoSimilarity(qv, _LIB["lib"])))


def fps(smis):
    with Pool(WORKERS) as p:
        return p.map(_fp, smis, chunksize=500)


def maxsim(queries, lib_bits):
    with Pool(WORKERS, initializer=_init, initargs=(lib_bits,)) as p:
        return p.map(_maxsim_w, queries, chunksize=4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "ingest_lib", "instrument_type", "adduct", "ionization_mode", "collision_energy_ev"])
    rows = pd.read_parquet(SPLIT / "rows.parquet")
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "metric_key", "normalized_smiles", "np_score", "fold"])
    assert len(meta) == len(rows) and (meta.row.values == rows.row.values).all(), "train_meta と rows の行がずれている"
    d = meta.merge(rows[["row", "group_id", "fold", "label_conflict"]], on="row")
    d["ce_n"] = d.collision_energy_ev.map(lambda x: 0 if x is None else len(x))
    d["tims"] = d.instrument_type.eq("timsTOF")
    d["usable"] = d.fold.ne("J") & ~d.label_conflict & d.ce_n.gt(0)
    d["lib2"] = np.where(d.ingest_lib.eq("enveda-180"), "enveda-180", np.where(d.ingest_lib.eq("enveda-np-examples"), "np-examples", "other"))
    msg = set(pd.read_parquet(ROOT / "data/processed/p003/msg_keys.parquet")["key"].dropna())
    groups["in_msg"] = groups.metric_key.isin(msg)
    assert groups.in_msg.sum() > 1000, "MSG の key が train と重ならない (配線を疑う)"
    # groups は SMILES 単位 (1 group に複数行) → group 単位に畳む (in_msg は any、他は先頭行)
    groups = groups.groupby("group_id", as_index=False).agg(
        metric_key=("metric_key", "first"), normalized_smiles=("normalized_smiles", "first"), np_score=("np_score", "first"),
        fold=("fold", "first"), in_msg=("in_msg", "any"))
    res = {}

    # 1. 学習に使える本数
    u = d[d.usable]
    tab = []
    for (lib, ad), g in u.groupby(["lib2", "adduct"]):
        if ad not in TOP_ADDUCTS:
            continue
        tab.append({"lib": lib, "adduct": ad, "n_spec": int(len(g)), "n_spec_single_ce": int(g.ce_n.eq(1).sum()),
                    "n_struct": int(g.group_id.nunique()), "timsTOF_frac": round(float(g.tims.mean()), 3)})
    res["usable_by_lib_adduct"] = tab
    res["usable_totals"] = {
        "all_rows": int(len(d)), "J_rows": int(d.fold.eq("J").sum()), "ce_unknown_rows_nonJ": int((d.fold.ne("J") & d.ce_n.eq(0)).sum()),
        "usable_rows": int(len(u)), "usable_in_gl_vocab": int(u.adduct.isin(GL_VOCAB).sum()),
        "usable_MH": int(u.adduct.eq("[M+H]+").sum()), "usable_MH_struct": int(u[u.adduct.eq("[M+H]+")].group_id.nunique()),
        "e180_MH_single_ce": int(u[(u.lib2 == "enveda-180") & u.adduct.eq("[M+H]+") & u.ce_n.eq(1)].shape[0]),
        "e180_MH_ce_values": {str(k): int(v) for k, v in u[(u.lib2 == "enveda-180") & u.adduct.eq("[M+H]+")].collision_energy_ev.map(lambda x: "/".join(f"{c:g}" for c in x)).value_counts().head(6).items()},
    }

    # 2. 構造の性質
    g_e = groups[groups.group_id.isin(u[u.lib2 == "enveda-180"].group_id)]
    g_o = groups[groups.group_id.isin(u[u.lib2 == "other"].group_id)]
    def desc(g):
        return {"n_struct": int(len(g)), "np_score_median": round(float(g.np_score.median()), 3),
                "np_score_ge0": round(float((g.np_score >= 0).mean()), 3), "np_score_ge048": round(float((g.np_score >= 0.48).mean()), 3),
                "in_msg": round(float(g.in_msg.mean()), 4)}
    res["struct_enveda180_usable"] = desc(g_e)
    res["struct_other_usable"] = desc(g_o)
    res["struct_msg_total"] = {"msg_keys": len(msg), "train_groups_nonJ_in_msg": int(groups[groups.fold.ne("J")].in_msg.sum())}

    # 3. 評価の層
    panels = pd.read_parquet(SPLIT / "panels.parquet")
    ps = pd.read_parquet(SPLIT / "panel_spectra.parquet").merge(meta[["row", "adduct"]], on="row")
    has_mh = ps.groupby("molecule_id").adduct.apply(lambda s: bool((s == "[M+H]+").any()))
    pk = panels.merge(groups[["group_id", "metric_key", "normalized_smiles", "in_msg"]], on="group_id", how="left")
    pk["has_mh"] = pk.molecule_id.map(has_mh).fillna(False)
    res["panels"] = {p: {"n_mol": int(len(g)), "in_msg_struct": round(float(g.in_msg.mean()), 3), "has_MH": round(float(g.has_mh.mean()), 3)}
                     for p, g in pk.groupby("panel") if p in ("J-np", "J-e180", "J-alt", "J-c1")}
    e180 = pd.read_parquet(ROOT / "data/processed/p033/panels/e180_all1572/truth.parquet")
    res["panels"]["E180-ext"] = {"n_mol": int(len(e180)), "in_msg_struct": round(float(e180.key.isin(msg).mean()), 4),
                                 "in_train": round(float(e180.key.isin(set(groups.metric_key)).mean()), 4), "has_MH": "408/1572 (codebase-map PROP-044)"}

    # 4. 系列の兄弟 (ECFP4 2048 の最大 Tanimoto)
    tr_all = groups[groups.fold.ne("J") & groups.group_id.isin(u.group_id)]
    tr_e = tr_all[tr_all.group_id.isin(g_e.group_id)]
    print(f"学習構造 {len(tr_all)} (enveda-180 {len(tr_e)}) の FP を作る", flush=True)
    fb = fps(tr_all.normalized_smiles.tolist())
    tr_all = tr_all.assign(fp=fb).dropna(subset=["fp"])
    assert len(tr_all) > 100000, f"学習構造の FP が少なすぎる: {len(tr_all)}"
    lib_all = tr_all.fp.tolist()
    lib_e = tr_all[tr_all.group_id.isin(tr_e.group_id)].fp.tolist()
    q = pk[pk.panel.isin(["J-np", "J-e180"])][["molecule_id", "panel", "normalized_smiles"]].rename(columns={"normalized_smiles": "smiles"})
    q = pd.concat([q, e180.assign(panel="E180-ext")[["molecule_id", "panel", "smiles"]]], ignore_index=True)
    q["fp"] = fps(q.smiles.tolist())
    q = q.dropna(subset=["fp"])
    q["maxsim_all"] = maxsim(q.fp.tolist(), lib_all)
    q["maxsim_e180"] = maxsim(q.fp.tolist(), lib_e)
    q.drop(columns=["fp"]).to_parquet(OUT / "sib_maxsim.parquet", index=False)
    sib = {}
    for p, g in q.groupby("panel"):
        sib[p] = {"n": int(len(g))}
        for col in ["maxsim_all", "maxsim_e180"]:
            sib[p][col] = {"median": round(float(g[col].median()), 3), "ge07": round(float((g[col] >= 0.7).mean()), 3),
                           "ge085": round(float((g[col] >= 0.85).mean()), 3)}
    res["siblings"] = sib
    # 5. 部品の物差し (同式の対の正答率) の n: [M+H]+ を持つ J 分子のうち、pool_v1 に J 以外の同式構造 (decoy) がある数
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["formula", "j_group"])
    nonj = pool[pool.j_group.eq(-1)].formula.value_counts()
    gf = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "formula_rdkit"]).drop_duplicates("group_id")
    pf = pk.merge(gf, on="group_id", how="left")
    pf["n_dec"] = pf.formula_rdkit.map(nonj).fillna(0)
    res["decoy_n"] = {p: {"n_MH": int(g.has_mh.sum()), "MH_dec_ge1": int((g.has_mh & (g.n_dec >= 1)).sum()),
                          "MH_dec_ge4": int((g.has_mh & (g.n_dec >= 4)).sum()), "dec_median": float(g[g.has_mh].n_dec.median())}
                      for p, g in pf.groupby("panel") if p in ("J-np", "J-e180", "J-alt")}
    (OUT / "data_counts.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
