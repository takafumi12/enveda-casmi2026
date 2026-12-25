"""PROP-072 案 1: test 型の近似 panel「timsTOF × 天然物らしい × 公式 GL の学習 (MSG) に無い × FT の学習 (E・O) に無い」を数える。
.venv (rdkit 2026.3.3) で動かす。正解の点は見ない (数えるだけ、判定は p072_judge.py)。

層の定義 (PROP-072 §2.1、数える前に固定):
  timsTOF = train の enveda-180 / enveda-np-examples に spectrum を持つ group (split_v2 の rows)、外部は E180 Zenodo (train 外、1,572)
  天然物らしい = group の np_score (RDKit Contrib NP_Score の max) ≥ 0.48 (J-alt の NP 定義 = np-examples の第 25 百分位)
  MSG に無い = metric key が p067/msg.parquet の train ∪ val の key に無い (公式 GL の学習と検証)。感度: msg.parquet 全 fold・
               PROP-003 の in_msg_struct (MassSpecGym 全体、J の分子だけ)
  FT に無い = metric key が p067/sel.parquet の E ∪ O (val 行も含む) に無い。MSG replay は「MSG に無い」で済む
  評価できる = p067 の J の点 (tag O・set J) で pair_b1 が付く分子 (正解 + train に無い decoy ≥ 1 本、[M+H]+)
記述用: MSG の兄弟 = MSG train ∪ val の構造との ECFP4 2048 の最大 Tanimoto ≥ 0.7

出力: experiments/evidence/p072-panel/{counts.json,panel.parquet}
実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p072_panel.py
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
P67 = ROOT / "data/processed/p067"
EV = ROOT / "experiments/evidence/p072-panel"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
NP_TAU = 0.48
SIB_TAU = 0.7
TIMS = ("enveda-180", "enveda-np-examples")


def _fp(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)


def _np_and_key(smi):
    import npscorer
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return np.nan, None
    return float(npscorer.scoreMol(m, _NPM)), metric_key(smi)


_NPM = None


def _init_np():
    global _NPM
    import rdkit
    p = Path(rdkit.__file__).parent / "Contrib" / "NP_Score"
    sys.path.insert(0, str(p))
    import npscorer
    _NPM = npscorer.readNPModel(str(p / "publicnp.model.gz"))


def max_tc(query_smiles, ref_smiles):
    with Pool(WORKERS) as pool:
        ref = [f for f in pool.map(_fp, ref_smiles, chunksize=500) if f is not None]
        qf = pool.map(_fp, query_smiles, chunksize=50)
    out = []
    for f in qf:
        out.append(float(max(DataStructs.BulkTanimotoSimilarity(f, ref))) if f is not None else np.nan)
    return np.array(out)


def main():
    EV.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(SPLIT / "rows.parquet", columns=["group_id", "ingest_lib"])
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "metric_key", "normalized_smiles", "np_score", "j_layer"])
    panels = pd.read_parquet(SPLIT / "panels.parquet", columns=["molecule_id", "panel", "group_id", "query_lib", "np_score"])
    msg = pd.read_parquet(P67 / "msg.parquet", columns=["fold", "key", "smiles"])
    sel = pd.read_parquet(P67 / "sel.parquet", columns=["layer", "metric_key"])
    assert len(msg) and len(sel) and len(groups), "入力の読み込みに失敗"
    msg_tv = set(msg[msg.fold.isin(["train", "val"])].key)
    msg_all = set(msg.key)
    ft = set(sel[sel.layer.isin(["E", "O"])].metric_key)
    assert len(msg_tv) > 10000 and len(ft) > 150000, (len(msg_tv), len(ft))

    gk = groups.groupby("group_id").agg(keys=("metric_key", lambda s: set(s.dropna())), np=("np_score", "max"),
                                        smi=("normalized_smiles", "first"), j_layer=("j_layer", "first"))
    gk["in_msg_tv"] = gk["keys"].map(lambda ks: bool(ks & msg_tv))
    gk["in_msg_all"] = gk["keys"].map(lambda ks: bool(ks & msg_all))
    gk["in_ft"] = gk["keys"].map(lambda ks: bool(ks & ft))
    libs = rows.groupby("group_id").ingest_lib.agg(lambda s: set(s))
    gk["libs"] = libs.reindex(gk.index)
    gk["tims"] = gk["libs"].map(lambda s: bool(isinstance(s, set) and (s & set(TIMS))))
    gk["only_tims"] = gk["libs"].map(lambda s: bool(isinstance(s, set) and s <= set(TIMS)))
    gk["npx"] = gk["libs"].map(lambda s: bool(isinstance(s, set) and "enveda-np-examples" in s))
    gk["e180"] = gk["libs"].map(lambda s: bool(isinstance(s, set) and "enveda-180" in s))

    # 評価できる分子 (p067 の J の点、tag O)。値は読まず、付いているかだけ
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule.parquet", columns=["tag", "set", "mid", "pair_b1", "rr"])
    pm = pm[(pm.tag == "O") & (pm.set == "J")].set_index("mid")
    mm = pd.read_parquet(ROOT / "data/processed/p003/mol_msg.parquet", columns=["qid", "in_msg_struct"]).set_index("qid")

    # train の timsTOF × NP の構造の表
    c = {}
    T = gk[gk.tims & (gk.np >= NP_TAU)]
    for name, sub in (("enveda-180", T[T.e180]), ("enveda-np-examples", T[T.npx])):
        c[f"train:{name}:np"] = {
            "n_struct": int(len(sub)), "msg_tv_unseen": int((~sub.in_msg_tv).sum()), "msg_all_unseen": int((~sub.in_msg_all).sum()),
            "only_tims_libs": int(sub.only_tims.sum()),
            "by_jlayer": {str(k): int(v) for k, v in sub.j_layer.fillna("train").value_counts().items()},
            "ft_unseen": int((~sub.in_ft).sum()),
            "msg_tv_unseen_and_ft_unseen": int(((~sub.in_msg_tv) & (~sub.in_ft)).sum()),
            "msg_tv_unseen_ft_unseen_by_jlayer": {str(k): int(v) for k, v in
                                                  sub[(~sub.in_msg_tv) & (~sub.in_ft)].j_layer.fillna("train").value_counts().items()},
        }

    # J の分子 (molecule 単位) で panel の候補
    P = panels[panels.panel.isin(["J-np", "J-e180"])].copy()
    P = P.join(gk[["in_msg_tv", "in_msg_all", "in_ft", "np", "smi", "tims"]], on="group_id")
    P["np_ok"] = P.np >= NP_TAU
    P["has_pair"] = P.molecule_id.map(pm.pair_b1.notna()).fillna(False).astype(bool)
    P["has_rr"] = P.molecule_id.map(pm.rr.notna()).fillna(False).astype(bool)
    P["in_msg_struct_p003"] = (P.panel + ":" + P.molecule_id).map(mm.in_msg_struct)
    assert not P.in_ft.any(), "J の構造が FT の学習に入っている (p067 の規則違反)"
    cand = P[P.np_ok & ~P.in_msg_tv].copy()
    cand["msg_sib_tc"] = max_tc(cand.smi.tolist(), msg[msg.fold.isin(["train", "val"])].drop_duplicates("key").smiles.tolist())
    for pn, g in P.groupby("panel"):
        x = g[g.np_ok]
        y = x[~x.in_msg_tv]
        cc = cand[cand.panel == pn]
        c[f"J:{pn}"] = {"n_mol": int(len(g)), "np_ge_0.48": int(len(x)), "np_msg_tv_unseen": int(len(y)),
                        "np_msg_all_unseen": int((~x.in_msg_all).sum()),
                        "np_msg_unseen_p003_struct": int((x.in_msg_struct_p003 == False).sum()),  # noqa: E712
                        "panel_with_pair": int(y.has_pair.sum()), "panel_with_rr": int(y.has_rr.sum()),
                        "panel_with_pair_msg_sib_lt07": int((cc.has_pair & (cc.msg_sib_tc < SIB_TAU)).sum())}

    # 外部 E180 (Zenodo、train 外) の NP らしい構造
    e = pd.read_parquet(ROOT / "data/processed/p033/panels/e180_all1572/truth.parquet")
    with Pool(WORKERS, initializer=_init_np) as pool:
        r = pool.map(_np_and_key, e.smiles.tolist(), chunksize=20)
    e["np"] = [a for a, _ in r]
    e["key2"] = [b for _, b in r]
    e["in_msg_tv"] = e.key2.isin(msg_tv)
    sib = pd.read_parquet(ROOT / "experiments/evidence/p067-data/e180_sib.parquet")
    e = e.merge(sib[["molecule_id", "maxsim_train", "in_train_struct"]].drop_duplicates("molecule_id"), on="molecule_id", how="left")
    en = e[e.np >= NP_TAU]
    c["ext:E180"] = {"n_struct": int(len(e)), "np_ge_0.48": int(len(en)), "np_msg_tv_unseen": int((~en.in_msg_tv).sum()),
                     "np_msg_unseen_no_ft_sib": int(((~en.in_msg_tv) & (en.maxsim_train < SIB_TAU)).sum()),
                     "np_ge_0": int((e.np >= 0).sum()), "key_mismatch": int((e.key2 != e.key).sum())}

    cand.drop(columns=["smi"]).to_parquet(EV / "panel.parquet", index=False)
    en.to_parquet(EV / "e180_np.parquet", index=False)
    (EV / "counts.json").write_text(json.dumps(c, ensure_ascii=False, indent=1))
    print(json.dumps(c, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
