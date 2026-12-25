"""PROP-084 §1.2 の機序の安い検査 (CPU、提出なし)。

(1) PCL は知名度の事前分布として働くか: 正解の mass の ±10 ppm で、PubChem 索引 (自前 pubchem_idx、91.2M 行) の候補数と PCL (cosmicbe CSV 全 445,038 行) の候補数を数え、
    「窓の中のランダムな PubChem 候補が PCL に入る率」と「正解が PCL に入る率」を panel ごとに比べる (尤度比)。
(2) class 2 の代理の正解は、いまの攻めの PubChem 経路の 25 本で何位か: PROP-054 段 2 の J-np 模擬 (data/processed/p054/jsim/pc_lists.json、
    攻めの runner = b421 code 3、fold-safe の FPNet、正解の key を pool の除外から外した = PubChem だけの分子の模擬) で、
    PCL でだけ engine 2 に入る J-np の正解 (g0 の pcl_only_if_train_removed) の順位を、他の J-np と並べる。
出力: experiments/evidence/p084-g0/mech.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p084_mech.py
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

P = ROOT / "data/processed"
EV = ROOT / "experiments/evidence/p084-g0"
PPM = 10.0


def _mk(s):
    return metric_key(s) if isinstance(s, str) else None


def _mass(s):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return ExactMolWt(m) if m is not None else np.nan


def wc(sorted_m, q):
    return (np.searchsorted(sorted_m, q * (1 + PPM * 1e-6), "right") - np.searchsorted(sorted_m, q * (1 - PPM * 1e-6), "left"))


def main():
    nw = int(os.environ.get("CASMI_MAX_WORKERS", 8))
    pcm = np.load(P / "pubchem_idx/mass.npy", mmap_mode="r")
    pcm = np.sort(np.asarray(pcm, dtype=np.float64))
    assert len(pcm) > 9e7
    csv = pd.read_csv(ROOT / "data/external/pubchemlite_cosmicbe/files/pubchemlite_filtered.csv")
    plm = np.sort(csv.mass.to_numpy())
    pcl_keys = pd.read_parquet(P / "p084/keys_pcl.parquet")
    coco = pd.read_parquet(P / "p071/db/keys_coco.parquet")
    bio = pd.read_parquet(P / "p071/db/keys_new.parquet")
    cobio_src = set(coco.src_key) | set(bio.src_key)
    pcl_add = pcl_keys[~pcl_keys.src_key.isin(cobio_src)]
    pcl_add_mk = set(pcl_add.mk.dropna())
    cobio_mk = set(coco.mk.dropna()) | set(bio.mk.dropna())
    # CSV 全体の metric key (COCONUT にあるものは coco の key で代用せず、IK14 のまま比較 = 正解の IK14 と照合)
    # 設計レビュー §1.2 R3: 正解の key (metric_key) と照合するので CSV 側も metric_key にする (IK14 のままだと互変でずれる)
    csv_mk_path = P / "p084/keys_csv.parquet"
    if csv_mk_path.exists():
        csv_mk = pd.read_parquet(csv_mk_path)
    else:
        with get_context("spawn").Pool(nw) as p:
            csv_mk = pd.DataFrame({"ik14": csv.inchikey14, "mk": p.map(_mk, list(csv.smiles), chunksize=512)})
        csv_mk.to_parquet(csv_mk_path, index=False)
    csv_ik = set(csv_mk.mk.dropna())
    n_ik_ne_mk = int((csv_mk.mk != csv_mk.ik14).sum())
    cobio_m = np.sort(np.concatenate([np.load(P / "kaggle_assets/casmi26-p026-b420-assets/coconut-casmi26-candidates/coco_mass.npy"),
                                      bio[~bio.src_key.isin(set(coco.src_key))].mass.to_numpy()]))
    add_m = np.sort(pcl_add.mass.to_numpy())
    sp = pd.read_parquet(P / "splits/split_v2/panels.parquet", columns=["molecule_id", "panel", "truth_smiles"])
    sp = sp[sp.panel.isin(["J-alt", "J-np", "J-c1"])].reset_index(drop=True)
    e180 = pd.read_parquet(P / "p033/panels/e180_all1572/truth.parquet").rename(columns={"smiles": "truth_smiles"})
    e180["panel"] = "E180_1572"
    mb = pd.read_parquet(P / "p033/panels/mb116/truth.parquet").rename(columns={"smiles": "truth_smiles"})
    mb["panel"] = "MB116"
    allp = pd.concat([sp, e180[["molecule_id", "panel", "truth_smiles"]], mb[["molecule_id", "panel", "truth_smiles"]]], ignore_index=True)
    with get_context("spawn").Pool(nw) as p:
        allp["key"] = p.map(_mk, list(allp.truth_smiles), chunksize=64)
        allp["mass"] = p.map(_mass, list(allp.truth_smiles), chunksize=64)
    ok = allp.mass.notna() & (allp.mass >= 150) & (allp.mass <= 1250)   # pubchem_idx の質量の範囲
    a = allp[ok].copy()
    a["n_pubchem"] = wc(pcm, a.mass.to_numpy())
    a["n_pcl"] = wc(plm, a.mass.to_numpy())
    a["truth_in_pcl"] = a.key.isin(csv_ik)   # metric key と CSV の IK14 (stereo 除去前) の照合: 多くは一致
    a["pcl_only"] = a.key.isin(pcl_add_mk) & ~a.key.isin(cobio_mk)
    a["not_cobio"] = ~a.key.isin(cobio_mk)
    a["n_cobio"] = wc(cobio_m, a.mass.to_numpy())
    a["n_add"] = wc(add_m, a.mass.to_numpy())
    prior = {}
    for pan, d in a.groupby("panel"):
        r_rand = float((d.n_pcl / d.n_pubchem.clip(lower=1)).mean())
        r_truth = float(d.truth_in_pcl.mean())
        prior[pan] = dict(n=len(d), n_pubchem_median=float(d.n_pubchem.median()), n_pcl_median=float(d.n_pcl.median()),
                          rand_cand_in_pcl=round(r_rand, 5), truth_in_pcl=round(r_truth, 4),
                          likelihood_ratio=round(r_truth / max(r_rand, 1e-9), 1))
        # class 2 の代理 (正解が COCONUT ∪ BIO に無い) に条件づけた率と尤度比 (分母 = COCONUT ∪ BIO に無い PubChem 候補が PCL の追加分に入る率)
        c = d[d.not_cobio]
        if len(c):
            rr = float((c.n_add / (c.n_pubchem - c.n_cobio).clip(lower=1)).mean())
            rt = float(c.pcl_only.mean())
            prior[pan].update(n_class2_proxy=len(c), class2_truth_in_pcl_add=round(rt, 4), class2_rand_in_pcl_add=round(rr, 5),
                              class2_likelihood_ratio=round(rt / max(rr, 1e-9), 1))
        print(pan, prior[pan], flush=True)
    # (2) J-np の PubChem だけの模擬 (攻めの PubChem 25 本) での順位
    pcl = json.load(open(P / "p054/jsim/pc_lists.json"))
    jnp = a[a.panel == "J-np"].set_index("molecule_id")
    rows = []
    for mid, v in pcl.items():
        if mid not in jnp.index:
            continue
        keys = v["pc_keys"] if isinstance(v["pc_keys"], list) else json.loads(v["pc_keys"].replace("'", '"'))
        tk = v["truth_keys"] if isinstance(v["truth_keys"], list) else json.loads(v["truth_keys"].replace("'", '"'))
        rank = next((i + 1 for i, k in enumerate(keys) if k in set(tk)), None)
        S, tp = v.get("S"), v.get("top_pop")
        promo_sp = (S is not None and float(S) > 6.0 and float(tp or 0) >= 5.0)   # 本線 cell 22 の S_TAU 6.0・POP_TAU 5.0 (rel の分は best_pool_fz が無く数えない)
        rows.append(dict(molecule_id=mid, rank=rank, pcl_only=bool(jnp.loc[mid, "pcl_only"]), truth_in_pcl=bool(jnp.loc[mid, "truth_in_pcl"]),
                         promo_sp=bool(promo_sp)))
    r = pd.DataFrame(rows)
    assert len(r) > 0

    def summ(d):
        rk = d["rank"]
        return dict(n=len(d), in_25=int(rk.notna().sum()), rank1=int((rk == 1).sum()), median_rank=float(rk.median()) if rk.notna().any() else None,
                    mrr=round(float((1 / rk).fillna(0).mean()), 4), promoted_by_S_pop=int(d.promo_sp.sum()), ranks=sorted([int(x) for x in rk.dropna()]) if len(d) <= 12 else None)
    jsim = {"pcl_only": summ(r[r.pcl_only]), "others": summ(r[~r.pcl_only]),
            "truth_not_in_pcl": summ(r[~r.truth_in_pcl])}
    print(jsim, flush=True)
    out = dict(csv_rows_ik14_ne_metric_key=n_ik_ne_mk, prior=prior, jsim_jnp_pubchem_rank=jsim,
               note="(1) rand_cand_in_pcl = 正解の窓の PubChem 候補のうち PCL (CSV 全体) に入る割合の平均、truth_in_pcl = 正解が PCL に入る割合。"
                    "(2) PROP-054 段 2 の J-np 模擬 (攻めの PubChem runner、fold-safe FPNet、ICE/GL なし) の 25 本での正解の順位")
    json.dump(out, open(EV / "mech.json", "w"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
