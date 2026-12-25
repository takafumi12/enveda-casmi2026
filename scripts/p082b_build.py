"""PROP-082 作り直し b: 判別器の学習に足す timsTOF (train の enveda-180) の GLACIER の items を作る。**.venv_fwd**。CPU のみ。
規則 experiments/evidence/p082-prereg-b/rules.json。

足す分子 = train (split_v2 fold 0-4) の enveda-180 の [M+H]+ (positive・label 衝突なし) がある group のうち
  質量 157-1159・MSG 外 (group の metric key が p067/msg.parquet の train ∪ val に無い)・J の全構造とも E180 (Zenodo 1,572 の正解) とも
  Morgan (r2, 2048) Tanimoto < 0.7・同じ式の decoy がある。**np の条件は掛けない** (enveda-180 は合成で np ≥ 0.48 が 30 group だけ)。
  md5('p082b:'+group_id) の順に 7,560 group。spectrum = その group の enveda-180 の [M+H]+ を k 本 (k は J-alt の本数分布、PROP-081 と同じ)
  decoy = PROP-081 と同じ (pool_v1 の J 以外・key の md5 bit 0・train に無い・同式・≤ 30)
もとの main (PROP-081) の分子にも E180 との最大 Tanimoto を付け、≥ 0.7 を学習から外す印 (e180_sib) を出す。
出力: data/processed/p082b/items/tims_<shard>.json・mols.parquet (足す分子)・main_e180sib.parquet (もとの main の印)、
      experiments/evidence/p082-prereg-b/build_info.json
実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082b_build.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-iceberg"))
from p081_build import H, MASS, N_DEC, SIB, TE_COLS, VAL_FRAC, fps, md5f  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "data/processed/p082b/items"
EV = ROOT / "experiments/evidence/p082-prereg-b"
N_ADD = 7560
_REF = {}


def _init(ref_smiles):
    from rdkit import DataStructs  # noqa: F401
    _REF["J"] = [f for f in fps(ref_smiles["J"]) if f is not None]
    _REF["E"] = [f for f in fps(ref_smiles["E"]) if f is not None]


def _maxtani(smis):
    from rdkit import DataStructs
    out = []
    for f in fps(smis):
        if f is None:
            out.append((np.nan, np.nan))
        else:
            out.append((max(DataStructs.BulkTanimotoSimilarity(f, _REF["J"])), max(DataStructs.BulkTanimotoSimilarity(f, _REF["E"]))))
    return out


def main():
    import fuse as ice_fuse
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "fold", "mono_mass", "metric_key", "normalized_smiles", "formula_rdkit"])
    msg = pd.read_parquet(ROOT / "data/processed/p067/msg.parquet", columns=["fold", "key"])
    msg_tv = set(msg[msg.fold.isin(["train", "val"])].key.dropna())
    groups["in_msg"] = groups.metric_key.isin(msg_tv)
    g1 = groups.groupby("group_id").agg(fold=("fold", "first"), mass=("mono_mass", "first"), in_msg=("in_msg", "any"),
                                        smiles=("normalized_smiles", "first"), formula=("formula_rdkit", "first"), key=("metric_key", "first"))
    E = pd.read_parquet(ROOT / "data/processed/p033/panels/e180_all1572/truth.parquet")
    ref = {"J": g1[g1.fold == "J"].smiles.tolist(), "E": E.smiles.tolist()}
    info = {"n_E180": len(E)}

    rows = pd.read_parquet(SPLIT / "rows.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["adduct", "ionization_mode", "instrument_type"])
    r = pd.concat([rows, meta], axis=1)
    r = r[(r.adduct == H) & (r.ionization_mode == "positive") & ~r.label_conflict & r.fold.ne("J") & r.ingest_lib.eq("enveda-180")]
    info["instrument_enveda180_MH_rows"] = r.instrument_type.value_counts().to_dict()
    el = g1[g1.index.isin(set(r.group_id)) & (g1.fold != "J") & g1.mass.between(*MASS) & ~g1.in_msg].copy()
    info["enveda180_groups_mass_msgout"] = len(el)

    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles", "formula", "j_group"])
    pool = pool[pool.j_group.eq(-1)]
    pool = pool[pool.key.map(lambda k: int(hashlib.md5(str(k).encode()).hexdigest(), 16) & 1).eq(0)]
    train_keys = set(groups[groups.fold.ne("J")].metric_key.dropna())
    pool = pool[~pool.key.isin(train_keys)]
    by_f = {f: g for f, g in pool.groupby("formula")}
    el = el[el.formula.isin(set(by_f))]
    info["with_decoys"] = len(el)
    el = el.assign(_o=[md5f(f"p082b:{g}") for g in el.index]).sort_values("_o")

    # 兄弟の除外 (J・E180)。md5 の順に塊で調べ、7,560 に達したら止める
    acc, seen = [], 0
    with ProcessPoolExecutor(nw, initializer=_init, initargs=(ref,)) as ex:
        for st in range(0, len(el), 4000):
            blk = el.iloc[st:st + 4000]
            ch = [blk.smiles.tolist()[i::nw] for i in range(nw)]
            res = list(ex.map(_maxtani, ch))
            mt = [None] * len(blk)
            for i in range(nw):
                for j, v in enumerate(res[i]):
                    mt[i + j * nw] = v
            blk = blk.assign(max_tani_J=[v[0] for v in mt], max_tani_E180=[v[1] for v in mt])
            seen += len(blk)
            ok = blk[np.isfinite(blk.max_tani_J) & (blk.max_tani_J < SIB) & (blk.max_tani_E180 < SIB)]
            acc.append(ok)
            if sum(len(a) for a in acc) >= N_ADD:
                break
    sel = pd.concat(acc).head(N_ADD)
    info["checked_for_siblings"] = seen
    info["sibling_pass_rate"] = round(sum(len(a) for a in acc) / seen, 4)
    assert len(sel) == N_ADD, f"足す分子が足りない {len(sel)}"

    itJ = json.load(open(ROOT / "data/processed/p067/eval/items_J.json"))
    cm = pd.read_parquet(ROOT / "data/processed/p067/eval/cand_meta.parquet")
    alt = set(cm[cm.panel == "J-alt"].mid)
    ks = np.array([len(it["spectra"]) for it in itJ if it["mid"] in alt])
    kv, kc = np.unique(ks, return_counts=True)
    kcdf = np.cumsum(kc) / kc.sum()
    r = r[r.group_id.isin(set(sel.index))]
    mol_rows, cands, pick_rows, pick_mid = [], {}, [], []
    for gid, gr in r.groupby("group_id"):
        k = int(kv[np.searchsorted(kcdf, md5f(f"p081k:{gid}"), side="right").clip(0, len(kv) - 1)])
        rr = sorted(gr.row.tolist(), key=lambda x: md5f(f"p081row:{x}"))[:k]
        e = sel.loc[gid]
        d = by_f[e.formula]
        d = d.assign(_o=[md5f(f"p081d:{gid}:{kk}") for kk in d.key]).sort_values("_o").head(N_DEC)
        d = d[d.key != e.key]
        if not len(d):
            continue
        mid = f"e{gid}"
        mol_rows.append({"mid": mid, "group_id": gid, "layer": "tims", "val": md5f(f"p081v:{gid}") < VAL_FRAC, "lib": "enveda-180",
                         "k": len(rr), "n_dec": len(d), "smiles": e.smiles, "key": e.key, "formula": e.formula, "mass": e.mass,
                         "max_tani_J": e.max_tani_J, "max_tani_E180": e.max_tani_E180})
        cands[mid] = [e.smiles] + d.smiles.tolist()
        pick_rows += rr; pick_mid += [mid] * len(rr)
    mols = pd.DataFrame(mol_rows)
    rows_np = np.array(pick_rows, np.int64)
    order = np.argsort(rows_np)
    t = pq.read_table(ROOT / "data/raw/train.parquet", columns=TE_COLS).take(rows_np[order]).to_pandas()
    t = t.iloc[np.argsort(order)].reset_index(drop=True)
    t["molecule_id"] = pick_mid
    info["instrument_picked"] = t.instrument_type.value_counts().to_dict()
    OUT.mkdir(parents=True, exist_ok=True)
    items = ice_fuse.build_ice_input(t, cands)
    items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == H]) for it in items]
    items = [it for it in items if it["spectra"]]
    assert len(items) == len(mols), f"spectrum の無い分子 {len(mols) - len(items)}"
    order_m = sorted(items, key=lambda it: md5f(f"p082bord:{it['mid']}"))
    info["shards"] = {}
    for s in range(3):
        part = order_m[s::3]
        json.dump(part, open(OUT / f"tims_{s}.json", "w"))
        info["shards"][f"tims_{s}"] = {"mol": len(part), "cands": sum(len(i["cands"]) for i in part), "spectra": sum(len(i["spectra"]) for i in part)}
    mols.to_parquet(OUT.parent / "mols.parquet", index=False)
    info["tims"] = {"n": len(mols), "val": int(mols.val.sum()), "dec": int(mols.n_dec.sum()), "spec": int(mols.k.sum())}

    # もとの main の E180 の兄弟の印
    m81 = pd.read_parquet(ROOT / "data/processed/p081/mols.parquet")
    m81 = m81[m81.layer == "main"]
    _init(ref)
    mt = _maxtani(m81.smiles.tolist())
    m81 = m81.assign(max_tani_E180=[v[1] for v in mt])
    m81["e180_sib"] = m81.max_tani_E180 >= SIB
    m81[["mid", "group_id", "val", "max_tani_E180", "e180_sib"]].to_parquet(OUT.parent / "main_e180sib.parquet", index=False)
    info["main_e180_sib"] = {"n_main": len(m81), "e180_sib": int(m81.e180_sib.sum()), "e180_sib_val": int((m81.e180_sib & m81.val).sum())}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=int))
    print(json.dumps(info, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
