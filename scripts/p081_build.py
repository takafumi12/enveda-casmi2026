"""PROP-081 学習データの入力 (GLACIER の items) を作る。**.venv_fwd** (ICE の fuse.build_ice_input と rdkit を使う)。CPU のみ。

学習の分子 = J に入らない train の構造 (split_v2 の fold 0-4) のうち、J-alt と同じ作りの層:
  np_score ≥ 0.48・mono_mass 157-1159・enveda 以外のライブラリの [M+H]+ (positive、label 衝突なし) の spectrum がある
  - J とその兄弟を除く: J の全 3,250 構造のどれかと Morgan (r 2, 2048) の Tanimoto ≥ 0.7 の group は使わない
  - 層: main = MSG 外 (正解の group の metric key がどれも p067/msg.parquet の train ∪ val に無い)、sens = MSG 内 (感度)
  - spectrum: group ごとにライブラリを 1 つ (md5) 選び、その [M+H]+ を k 本 (md5 の順)。k は J-alt の items_J の
    分子あたりの [M+H]+ 本数の分布から md5 で引く (J-alt と同じ本数の分布)
  - decoy: pool_v1 の J 以外・key の md5 末尾 bit **0** (評価の b1 は bit 1 なので重ならない)・train に無い・同じ式、≤ 30 本 (md5 の順)
  - decoy が 0 本の分子は使わない
  - 内部の検証: md5('p081v:'+group_id) < 0.2 の分子 (構造単位。兄弟は学習側に残りうる → 内部の検証は楽観側)
出力: data/processed/p081/items/{main,sens}_<shard>.json (GL の入力、shard = 0..N-1)・mols.parquet (分子の表)、
      experiments/evidence/p081-prereg/build_info.json
実行: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p081_build.py [--shards 3] [--max-mol N (smoke)]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-iceberg"))
SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "data/processed/p081/items"
EV = ROOT / "experiments/evidence/p081-prereg"
H = "[M+H]+"
NP_MIN, MASS = 0.48, (157.0, 1159.0)
SIB, N_DEC, VAL_FRAC = 0.7, 30, 0.2
TE_COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "instrument_type",
           "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]


def md5f(x) -> float:
    return int(hashlib.md5(str(x).encode()).hexdigest()[:12], 16) / 16 ** 12


def fps(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(None if m is None else gen.GetFingerprint(m))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--max-mol", type=int, default=0, help="smoke: 層ごとに先頭 N 分子だけ")
    a = ap.parse_args()
    from rdkit import DataStructs
    import fuse as ice_fuse

    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "fold", "np_score", "mono_mass", "metric_key",
                                                                "normalized_smiles", "formula_rdkit"])
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["fold", "key"])
    msg_tv = set(msg[msg.fold.isin(["train", "val"])].key.dropna())
    groups["in_msg"] = groups.metric_key.isin(msg_tv)
    g1 = groups.groupby("group_id").agg(fold=("fold", "first"), np_score=("np_score", "max"), mass=("mono_mass", "first"),
                                        in_msg=("in_msg", "any"), smiles=("normalized_smiles", "first"),
                                        formula=("formula_rdkit", "first"), key=("metric_key", "first"))
    info = {"n_groups_nonJ": int((g1.fold != "J").sum())}
    el = g1[(g1.fold != "J") & (g1.np_score >= NP_MIN) & g1.mass.between(*MASS)].copy()
    info["np_mass"] = len(el)

    rows = pd.read_parquet(SPLIT / "rows.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["adduct", "ionization_mode", "instrument_type"])
    r = pd.concat([rows, meta], axis=1)
    r = r[(r.adduct == H) & (r.ionization_mode == "positive") & ~r.label_conflict & r.fold.ne("J")
          & ~r.ingest_lib.isin(["enveda-180", "enveda-np-examples"]) & r.group_id.isin(set(el.index))]
    el = el[el.index.isin(set(r.group_id))]
    info["with_MH_nonenveda"] = len(el)

    # J の兄弟を除く
    jg = g1[g1.fold == "J"]
    jf = [f for f in fps(jg.smiles.tolist()) if f is not None]
    assert len(jf) > 3000, f"J の FP が少ない {len(jf)}"
    ef = fps(el.smiles.tolist())
    mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, jf)) if f is not None else np.nan for f in ef])
    el["max_tani_J"] = mx
    info["fp_fail"] = int(np.isnan(mx).sum())
    el = el[np.isfinite(mx) & (mx < SIB)]
    info["after_sibling_excl"] = len(el)

    # decoy
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles", "formula", "j_group"])
    pool = pool[pool.j_group.eq(-1)]
    pool = pool[pool.key.map(lambda k: int(hashlib.md5(str(k).encode()).hexdigest(), 16) & 1).eq(0)]
    train_keys = set(groups[groups.fold.ne("J")].metric_key.dropna())
    pool = pool[~pool.key.isin(train_keys)]
    by_f = {f: g for f, g in pool.groupby("formula")}
    el = el[el.formula.isin(set(by_f))]
    info["with_decoys"] = len(el)

    # k の分布 (J-alt の items_J の [M+H]+ 本数)
    itJ = json.load(open(ROOT / "data/processed/p067/eval/items_J.json"))
    cm = pd.read_parquet(ROOT / "data/processed/p067/eval/cand_meta.parquet")
    alt = set(cm[cm.panel == "J-alt"].mid)
    ks = np.array([len(it["spectra"]) for it in itJ if it["mid"] in alt])
    kv, kc = np.unique(ks, return_counts=True)
    kcdf = np.cumsum(kc) / kc.sum()
    info["k_dist_J-alt"] = {int(k): int(c) for k, c in zip(kv, kc)}

    r = r[r.group_id.isin(set(el.index))]
    mol_rows, cands = [], {}
    pick_rows, pick_mid = [], []
    for gid, gr in r.groupby("group_id"):
        libs = sorted(gr.ingest_lib.unique(), key=lambda L: md5f(f"p081lib:{gid}:{L}"))
        gl = gr[gr.ingest_lib == libs[0]]
        k = int(kv[np.searchsorted(kcdf, md5f(f"p081k:{gid}"), side="right").clip(0, len(kv) - 1)])
        sel = sorted(gl.row.tolist(), key=lambda x: md5f(f"p081row:{x}"))[:k]
        e = el.loc[gid]
        d = by_f[e.formula]
        d = d.assign(_o=[md5f(f"p081d:{gid}:{kk}") for kk in d.key]).sort_values("_o").head(N_DEC)
        d = d[d.key != e.key]
        if not len(d):
            continue
        mid = f"g{gid}"
        layer = "sens" if e.in_msg else "main"
        mol_rows.append({"mid": mid, "group_id": gid, "layer": layer, "val": md5f(f"p081v:{gid}") < VAL_FRAC,
                         "lib": libs[0], "k": len(sel), "n_dec": len(d), "smiles": e.smiles, "key": e.key,
                         "formula": e.formula, "mass": e.mass, "np_score": e.np_score, "max_tani_J": e.max_tani_J})
        cands[mid] = [e.smiles] + d.smiles.tolist()
        pick_rows += sel; pick_mid += [mid] * len(sel)
    mols = pd.DataFrame(mol_rows)
    mols = mols.assign(_o=[md5f(f"p081ord:{m}") for m in mols.mid]).sort_values(["layer", "_o"]).drop(columns="_o")
    if a.max_mol:
        mols = mols.groupby("layer").head(a.max_mol)
    keep = set(mols.mid)
    pr = [(x, m) for x, m in zip(pick_rows, pick_mid) if m in keep]
    rows_np = np.array([x for x, _ in pr], np.int64)
    order = np.argsort(rows_np)
    t = pq.read_table(ROOT / "data/raw/train.parquet", columns=TE_COLS).take(rows_np[order]).to_pandas()
    t = t.iloc[np.argsort(order)].reset_index(drop=True)
    t["molecule_id"] = [m for _, m in pr]
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.json"):
        f.unlink()
    info["shards"] = {}
    for layer, gm in mols.groupby("layer"):
        mids = gm.mid.tolist()
        items = ice_fuse.build_ice_input(t, {m: cands[m] for m in mids})
        items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == H]) for it in items]
        items = [it for it in items if it["spectra"]]
        assert len(items) == len(mids), f"{layer}: spectrum の無い分子 {len(mids) - len(items)}"
        for s in range(a.shards):
            part = items[s::a.shards]
            json.dump(part, open(OUT / f"{layer}_{s}.json", "w"))
            info["shards"][f"{layer}_{s}"] = {"mol": len(part), "cands": sum(len(i["cands"]) for i in part),
                                              "spectra": sum(len(i["spectra"]) for i in part)}
    mols.to_parquet(OUT.parent / "mols.parquet", index=False)
    info["mols"] = mols.groupby("layer").agg(n=("mid", "size"), val=("val", "sum"), dec=("n_dec", "sum"),
                                             spec=("k", "sum")).to_dict(orient="index")
    info["libs"] = mols.lib.value_counts().to_dict()
    EV.mkdir(parents=True, exist_ok=True)
    (EV / ("build_info_smoke.json" if a.max_mol else "build_info.json")).write_text(
        json.dumps(info, ensure_ascii=False, indent=1, default=int))
    print(json.dumps(info, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
