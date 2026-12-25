"""PROP-084 gate 0 (前提の算術、CPU、提出なし): PubChemLite (franciscoangulo) を本線 p071 の engine 2 の pool に足したとき
何が増えるか・手元の panel で得が測れるかを数える。

engine 2 の build_pool (p071-src の casmi_engine.py、ahmed v14 の 17 行を足した形) と同じ規則:
  co_keys = COCONUT (coco_meta の keys) ∪ BIO (sergiomalv、COCONUT の keys に無い行)
  PCL を足す = pubchemlite_meta の keys が co_keys に無い行 (IK14 の比較、v14 の `pcnew`)
  train 構造 = inchikey14 が (co_keys ∪ PCL の足した keys) に無いもの → PCL にある train 構造は PCL の SMILES・FP・mass に置き換わる
一致は casmi.metric の metric_key で数える (stereo 除去 → tautomer canonical → IK14)。
p071 gate 0 の key キャッシュ (data/processed/p071/db/keys_{coco,new}.parquet) を使う。

出力: data/processed/p084/keys_pcl.parquet (キャッシュ)・experiments/evidence/p084-g0/g0.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p084_g0.py
"""
from __future__ import annotations

import hashlib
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
PCL = ROOT / "data/external/pubchemlite_fa/files"
CSV = ROOT / "data/external/pubchemlite_cosmicbe/files/pubchemlite_filtered.csv"
COCO = P / "kaggle_assets/casmi26-p026-b420-assets/coconut-casmi26-candidates"
OUT = P / "p084"
EV = ROOT / "experiments/evidence/p084-g0"
NW = int(os.environ.get("CASMI_MAX_WORKERS", 8))
PPM = 10.0
EXPECT_SHA = {"pubchemlite_fp.npy": "724926ecb4bfb2efc7e63014e7f6b8bed8aec34882a435f039c0ddab139e569c",
              "pubchemlite_mass.npy": "f107bdf361b75fb2f6115abb2a28eda053b476b6c3694f4b0a2bfdadb248730f",
              "pubchemlite_meta.pkl": "3c9a18c7662022bce51759b1660292b712fe7544459020e38299d2f0747517ce"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _mk(s):
    return metric_key(s) if isinstance(s, str) else None


def _mass(s):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return ExactMolWt(m) if m is not None else np.nan


def pmap(f, xs, cs=512):
    with get_context("spawn").Pool(NW) as p:
        return p.map(f, xs, chunksize=cs)


def keys_pcl():
    out = OUT / "keys_pcl.parquet"
    if out.exists():
        return pd.read_parquet(out)
    m = pickle.load(open(PCL / "pubchemlite_meta.pkl", "rb"))
    smi, k = list(m["smiles"]), [str(x) for x in m["keys"]]
    assert len(smi) == len(k) > 0 and m["nbits"] == 6930
    df = pd.DataFrame({"src_key": k, "smiles": smi, "mk": pmap(_mk, smi),
                       "mass": np.load(PCL / "pubchemlite_mass.npy")})
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def win_count(sorted_mass, q):
    lo = np.searchsorted(sorted_mass, q * (1 - PPM * 1e-6), "left")
    hi = np.searchsorted(sorted_mass, q * (1 + PPM * 1e-6), "right")
    return hi - lo


def main():
    assert rdkit_version_ok()
    res = {"sha256": {}}
    for f, e in EXPECT_SHA.items():
        s = sha(PCL / f)
        assert s == e, (f, s)
        res["sha256"][f] = s
    man = json.load(open(PCL / "MANIFEST.json"))
    res["manifest_checks"] = {"source_csv_sha_match": sha(CSV) == man["source_csv_sha256"],
                              "fp_bits_sha_match_prvsiyan": sha(COCO / "fp_bits.npy") == man["fp_bits_sha256"],
                              "coconut_meta_sha_match": sha(COCO / "coco_meta.pkl") == man["coconut_meta_sha256"],
                              "rdkit": man["rdkit"]}
    K = {"coco": pd.read_parquet(P / "p071/db/keys_coco.parquet"), "bio": pd.read_parquet(P / "p071/db/keys_new.parquet"),
         "pcl": keys_pcl()}
    for n, d in K.items():
        assert len(d) > 0, n
        print(n, len(d), "key None", int(d.mk.isna().sum()), flush=True)
    pcl = K["pcl"]
    # cosmicbe CSV → FA の作り方 (COCONUT の IK14 を除いた残り) の検算
    csv = pd.read_csv(CSV)
    co_src = set(K["coco"].src_key)
    res["csv"] = {"rows": len(csv), "ik14_unique": int(csv.inchikey14.nunique()),
                  "not_in_coconut_ik14": int((~csv.inchikey14.isin(co_src)).sum()), "fa_rows": len(pcl),
                  "fa_keys_subset_of_csv": bool(pcl.src_key.isin(set(csv.inchikey14)).all()),
                  "mass_min_max": [float(csv.mass.min()), float(csv.mass.max())]}
    # FP の bit 空間: engine 2 と同じ 6,930 bit か (自前の fingerprints_pub で 2,000 行を作り直して照合、COCONUT を対照に)
    from casmi.channels.pubfp import fingerprints_pub
    bits = np.load(COCO / "fp_bits.npy")
    rng = np.random.default_rng(0)
    fp_chk = {}
    for name, fpf, smi in (("pcl", PCL / "pubchemlite_fp.npy", pcl.smiles.to_numpy()),
                           ("coco_control", COCO / "coco_fp.npy", K["coco"].smiles.to_numpy())):
        arr = np.load(fpf, mmap_mode="r")
        idx = np.sort(rng.choice(len(smi), 2000, replace=False))
        mine = fingerprints_pub(list(smi[idx]), bits)
        theirs = np.asarray(arr[idx])
        fp_chk[name] = {"n": 2000, "row_identical": float((mine == theirs).all(1).mean()),
                        "zero_rows_theirs": int((theirs.sum(1) == 0).sum())}
    res["fp_check"] = fp_chk
    # mass の検算 (PCL の同梱 mass vs SMILES から計算、2,000 行)
    idx = np.sort(rng.choice(len(pcl), 2000, replace=False))
    mm = np.array(pmap(_mass, list(pcl.smiles.to_numpy()[idx]), 64))
    res["mass_check"] = {"n": 2000, "max_abs_ppm": float(np.nanmax(np.abs(mm - pcl.mass.to_numpy()[idx]) / mm * 1e6)),
                         "nan": int(np.isnan(mm).sum())}
    # ---- engine 2 の pool (本線 p071 = COCONUT ∪ 新 BIO ∪ train) と PCL 追加後
    tm = pd.read_parquet(P / "train_meta.parquet", columns=["inchikey14", "normalized_smiles"])
    lk = pd.read_parquet(P / "label_keys.parquet", columns=["normalized_smiles", "metric_key"]).drop_duplicates("normalized_smiles")
    tr = tm.dropna().drop_duplicates("inchikey14").merge(lk, on="normalized_smiles", how="left")
    assert tr.metric_key.notna().mean() > 0.99
    train_mk = set(tr.metric_key.dropna())
    bio = K["bio"]
    bio_add = bio[~bio.src_key.isin(co_src)]
    co_keys = co_src | set(bio_add.src_key)
    pcl_add = pcl[~pcl.src_key.isin(co_keys)]
    tr_old = tr[~tr.inchikey14.isin(co_keys)]
    tr_new = tr[~tr.inchikey14.isin(co_keys | set(pcl_add.src_key))]
    replaced = tr_old[tr_old.inchikey14.isin(set(pcl_add.src_key))]
    mk_old = set(K["coco"].mk.dropna()) | set(bio_add.mk.dropna()) | set(tr_old.metric_key.dropna())
    mk_new = set(K["coco"].mk.dropna()) | set(bio_add.mk.dropna()) | set(pcl_add.mk.dropna()) | set(tr_new.metric_key.dropna())
    added, removed = mk_new - mk_old, mk_old - mk_new
    res["engine_pool"] = {"old_struct_rows": len(co_src) + len(bio_add) + len(tr_old), "old_mk": len(mk_old),
                          "new_struct_rows": len(co_src) + len(bio_add) + len(pcl_add) + len(tr_new), "new_mk": len(mk_new),
                          "pcl_rows_added": len(pcl_add), "pcl_rows_dropped_in_bio": len(pcl) - len(pcl_add),
                          "train_rows_replaced_by_pcl": len(replaced),
                          "mk_added": len(added), "mk_added_not_train": len(added - train_mk), "mk_removed": len(removed),
                          "pcl_mk_already_in_old_pool": int(pcl_add.mk.isin(mk_old).sum()),
                          "pool_growth_rows": round((len(pcl_add) - len(replaced)) / (len(co_src) + len(bio_add) + len(tr_old)), 4)}
    # 置き換わる train 構造の mass のずれ (p071 U5 の型)
    rep = replaced.merge(pcl_add[["src_key", "mass", "mk"]], left_on="inchikey14", right_on="src_key")
    rep_m = np.array(pmap(_mass, list(rep.normalized_smiles), 64))
    ppm = np.abs(rep.mass.to_numpy() - rep_m) / rep_m * 1e6
    res["replaced_train"] = {"n": len(rep), "mass_shift_gt_10ppm": int((ppm > PPM).sum()),
                             "mk_changes": int((rep.mk != rep.metric_key).sum()),
                             "mass_nan": int(np.isnan(rep_m).sum())}
    # 窓の希釈: 正解の mass の ±10 ppm に入る pool の候補数 (old → new)
    keep_tr = ~tr_old.inchikey14.isin(set(pcl_add.src_key)).to_numpy()
    tr_old_m = np.array(pmap(_mass, list(tr_old.normalized_smiles), 256))
    old_mass = np.sort(np.concatenate([np.load(COCO / "coco_mass.npy"), bio_add.mass.to_numpy(), tr_old_m]))
    new_mass = np.sort(np.concatenate([np.load(COCO / "coco_mass.npy"), bio_add.mass.to_numpy(), tr_old_m[keep_tr],
                                       pcl_add.mass.to_numpy()]))
    old_mass, new_mass = old_mass[~np.isnan(old_mass)], new_mass[~np.isnan(new_mass)]
    # ---- 正解との重なり
    panels = {}
    for nm, f in (("MB116", P / "p033/panels/mb116/truth.parquet"), ("E180_1572", P / "p033/panels/e180_all1572/truth.parquet")):
        d = pd.read_parquet(f)
        panels[nm] = pd.DataFrame({"key": d.key, "smiles": d.smiles})
    mb = pd.read_parquet(ROOT / "experiments/evidence/p028-g0/massbank_records.parquet")
    mb = mb[(~mb.in_train) & (~mb.in_msg) & mb.std_adduct & mb.lic_ok].drop_duplicates("key")
    pool_v1 = set(pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key"]).key)
    mb36 = mb[~mb.key.isin(pool_v1)]
    panels["MB_outpool"] = pd.DataFrame({"key": mb36.key, "smiles": mb36.smiles})
    sp = pd.read_parquet(P / "splits/split_v2/panels.parquet", columns=["panel", "truth_smiles"])
    sp = sp[sp.panel != "T-iso"]
    sp["key"] = pmap(_mk, list(sp.truth_smiles), 64)
    for pan, d in sp.groupby("panel"):
        panels[pan] = pd.DataFrame({"key": d.key, "smiles": d.truth_smiles})
    coco_mk, bio_mk, pcl_mk = set(K["coco"].mk.dropna()), set(bio_add.mk.dropna()), set(pcl_add.mk.dropna())
    pcl_all_mk = set(pcl.mk.dropna())
    tab = {}
    for pan, d in panels.items():
        ks = d.key.astype(object)
        qm = np.array(pmap(_mass, list(d.smiles), 64))
        ok = ~np.isnan(qm)
        wo, wn = win_count(old_mass, qm[ok]), win_count(new_mass, qm[ok])
        tab[pan] = dict(
            n_mol=len(d), key_none=int(ks.isna().sum()),
            in_train=int(ks.isin(train_mk).sum()), in_coco_or_bio=int(ks.isin(coco_mk | bio_mk).sum()),
            in_pcl_any=int(ks.isin(pcl_all_mk).sum()), in_pcl_added=int(ks.isin(pcl_mk).sum()),
            in_pool_old=int(ks.isin(mk_old).sum()), in_pool_new=int(ks.isin(mk_new).sum()),
            enters_pool=int(ks.isin(added).sum()), leaves_pool=int(ks.isin(removed).sum()),
            # class 2 の代理: train の構造を pool から抜いたとき (自前系統・test の class 2 の型) PCL でだけ候補に入る正解
            pcl_only_if_train_removed=int((ks.isin(pcl_mk) & ~ks.isin(coco_mk | bio_mk)).sum()),
            win_median_old=float(np.median(wo)), win_median_new=float(np.median(wn)),
            win_ratio_median=float(np.median(wn / np.maximum(wo, 1))), win_mean_ratio=float(wn.sum() / max(wo.sum(), 1)))
        print(pan, tab[pan], flush=True)
    res["truth"] = tab
    # PCL の追加分の質量分布 (test の質量の範囲に入るか)
    res["pcl_added_mass_q"] = {str(q): float(np.quantile(pcl_add.mass, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / "g0.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "truth"}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
