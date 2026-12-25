"""PROP-071 gate 0 (DB の段、CPU): BIO の Dataset 2 つ (旧 prvsiyan / 新 sergiomalv) を engine 2 の pool の作り方で比べる。

engine 2 の build_pool (b421 cell 6 の casmi_engine.py) と同じ規則で pool の構造集合を作る:
  COCONUT (coco_meta の keys) ∪ BIO (Dataset 同梱の keys が COCONUT の keys に無い行) ∪ train 構造 (inchikey14 が
  COCONUT ∪ BIO の keys に無いもの、normalized_smiles)
一致は casmi.metric の metric_key (stereo 除去 → tautomer canonical → IK14) で数える。
出力: data/processed/p071/db/keys_{coco,old,new}.parquet (SMILES → metric_key のキャッシュ)・
      experiments/evidence/p071-gate0/db_overlap.json (pool の増減・train / panel の正解との重なり)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_db.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402

P = ROOT / "data/processed"
A = P / "kaggle_assets/casmi26-p026-b420-assets"
SRC = {"coco": A / "coconut-casmi26-candidates/coco_meta.pkl",
       "old": A / "chebi-lipidmaps-casmi26/bio_meta.pkl",
       "new": ROOT / "data/external/sergiomalv_chebi_lmsd/bio_meta.pkl"}
OUT = P / "p071/db"
EV = ROOT / "experiments/evidence/p071-gate0"
PANELS = {"MB116": P / "p033/panels/mb116/truth.parquet",
          "E180_1572": P / "p033/panels/e180_all1572/truth.parquet"}


def _mk(s):
    return metric_key(s) if isinstance(s, str) else None


def keys_of(name: str) -> pd.DataFrame:
    out = OUT / f"keys_{name}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    m = pickle.load(open(SRC[name], "rb"))
    smi, k = list(m["smiles"]), [str(x) for x in m["keys"]]
    assert len(smi) == len(k) > 0
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        mk = p.map(_mk, smi, chunksize=512)
    df = pd.DataFrame({"src_key": k, "smiles": smi, "mk": mk})
    if name != "coco":
        df["mass"] = np.load(Path(SRC[name]).parent / "bio_mass.npy")
    if "source" in m:
        df["source"] = list(m["source"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main():
    assert rdkit_version_ok()
    K = {n: keys_of(n) for n in ("coco", "old", "new")}
    for n, d in K.items():
        print(n, len(d), "key None", int(d.mk.isna().sum()), flush=True)
    tm = pd.read_parquet(P / "train_meta.parquet", columns=["inchikey14", "normalized_smiles"])
    lk = pd.read_parquet(P / "label_keys.parquet", columns=["normalized_smiles", "metric_key"]).drop_duplicates("normalized_smiles")
    tr = tm.dropna().drop_duplicates("inchikey14")
    tr = tr.merge(lk, on="normalized_smiles", how="left")
    assert tr.metric_key.notna().mean() > 0.99, tr.metric_key.notna().mean()
    train_mk = set(tr.metric_key.dropna())
    co_src = set(K["coco"].src_key)
    co_mk = set(K["coco"].mk.dropna())

    def pool(name):
        b = K[name]
        add = b[~b.src_key.isin(co_src)]
        src_all = co_src | set(add.src_key)
        trn = tr[~tr.inchikey14.isin(src_all)]
        mk = co_mk | set(add.mk.dropna()) | set(trn.metric_key.dropna())
        return dict(bio_rows=len(b), bio_added_rows=len(add), bio_added_mk=set(add.mk.dropna()),
                    train_rows=len(trn), n_struct=len(co_src) + len(add) + len(trn), mk=mk)

    po, pn = pool("old"), pool("new")
    bo, bn = po["bio_added_mk"], pn["bio_added_mk"]
    added, removed = pn["mk"] - po["mk"], po["mk"] - pn["mk"]
    res = {"engine_pool": {a: {k: (len(v) if isinstance(v, set) else v) for k, v in p.items()} for a, p in (("old", po), ("new", pn))},
           "bio_mk": {"old": len(bo), "new": len(bn), "both": len(bo & bn), "old_only": len(bo - bn), "new_only": len(bn - bo)},
           "bio_vs_train_mk": {"old": len(bo & train_mk), "new": len(bn & train_mk)},
           "bio_vs_coco_mk": {"old": len(bo & co_mk), "new": len(bn & co_mk)},
           "pool_mk_added": len(added), "pool_mk_removed": len(removed),
           "pool_mk_added_not_train": len(added - train_mk), "pool_mk_removed_not_train": len(removed - train_mk)}
    if "source" in K["new"]:
        nb = K["new"][~K["new"].src_key.isin(co_src)]
        res["new_added_by_source"] = nb.source.value_counts().to_dict()
        res["new_added_mk_new_only_by_source"] = nb[nb.mk.isin(added)].drop_duplicates("mk").source.value_counts().to_dict()
    # 正解との重なり (panel ごと): 正解の key が pool に入る / 出る
    pn_split = pd.read_parquet(P / "splits/split_v2/panels.parquet", columns=["molecule_id", "panel", "truth_smiles"])
    with get_context("spawn").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        pn_split["key"] = p.map(_mk, list(pn_split.truth_smiles), chunksize=64)
    truths = {k: pd.read_parquet(v)[["molecule_id", "key"]] for k, v in PANELS.items()}
    for pan, d in pn_split.groupby("panel"):
        truths[pan] = d[["molecule_id", "key"]]
    rows = []
    tab = {}
    for pan, d in truths.items():
        ks = d.key.astype(object)
        r = dict(n_mol=len(d), key_none=int(ks.isna().sum()),
                 in_train=int(ks.isin(train_mk).sum()),
                 in_old_bio=int(ks.isin(bo).sum()), in_new_bio=int(ks.isin(bn).sum()),
                 in_pool_old=int(ks.isin(po["mk"]).sum()), in_pool_new=int(ks.isin(pn["mk"]).sum()),
                 enters_pool=int(ks.isin(added).sum()), leaves_pool=int(ks.isin(removed).sum()))
        tab[pan] = r
        for mid, k in zip(d.molecule_id, ks):
            rows.append(dict(panel=pan, molecule_id=mid, key=k, in_train=k in train_mk, in_old_bio=k in bo, in_new_bio=k in bn,
                             in_pool_old=k in po["mk"], in_pool_new=k in pn["mk"]))
    res["truth"] = tab
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / "db_overlap.json", "w"), indent=1, ensure_ascii=False)
    pd.DataFrame(rows).to_parquet(EV / "db_truth_per_molecule.parquet", index=False)
    # 増える key のうち test 寄りの事前確率を見る材料: new だけの key の質量分布 (pool の窓に入る範囲か)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
