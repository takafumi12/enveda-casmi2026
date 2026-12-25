#!/usr/bin/env python3
"""PROP-034 gate 0: 公開 MS/MS (sergiomalv/casmi-open-msms-spectra、CC-BY-SA-4.0) を train・J・MSG・候補 DB と照合する。

  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p034_g0.py

(a) train に無い構造 (b) J と重なる構造 (リーク除去の対象) (c) 装置・adduct・NP 寄りか
(d) library・FPNet・候補 pool に足したとき届く分子の見込み (test 寄りの代理 = Enveda-180 の train 外 1,572 構造、PROP-028)
同一性は casmi.metric.metric_key のみ。spectrum 単位の重複は「同 key・同 adduct・precursor ±0.01 の train spectrum との
最大 cosine (pp_v1 前処理、0.01 Da 貪欲照合)」で抽出検査する。
出力: data/processed/p034/open_keys.parquet (smiles → key)・open_struct.parquet (構造ごとの旗)、
      experiments/evidence/p034-g0/{g0.json,dup_sample.parquet,library_table.csv}
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

P = ROOT / "data/processed"
OPEN = ROOT / "data/external/open_msms/public_spectra.parquet"
WORK = P / "p034"
EV = ROOT / "experiments/evidence/p034-g0"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
N_DUP = 30_000
G = {}


def _keys(smiles):
    return [metric_key(s) if isinstance(s, str) and s else None for s in smiles]


def _np_init():
    import rdkit
    p = Path(rdkit.__file__).parent / "Contrib" / "NP_Score"
    sys.path.insert(0, str(p))
    import npscorer
    G["np"] = npscorer.readNPModel(str(p / "publicnp.model.gz"))


def _np(smiles):
    import npscorer
    from rdkit import Chem
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(float(npscorer.scoreMol(m, G["np"])) if m is not None else np.nan)
    return out


def _pc_init():
    from casmi.pubchem import IDX_DIR, PubChemIndex
    G["ix"] = PubChemIndex(IDX_DIR)


def _pc(t):
    """p023_g0_pubchem.py と同じ照合: ±1 ppm → hform → 骨格 → metric_key。"""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from casmi.pubchem import heavy_formula, hform_hash, skeleton
    key, smi = t
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return key, None
    ix = G["ix"]
    hf = hform_hash(heavy_formula(m))
    w = ix.window([Descriptors.ExactMolWt(m)], ppm=1.0)
    cand = w[np.asarray(ix.hform[w]) == hf] if len(w) else w
    sk = skeleton(smi)
    for s in ix.smiles(cand):
        if skeleton(s) == sk and metric_key(s) == key:
            return key, True
    return key, False


def pmap(fn, items, chunk, init=None):
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with get_context("spawn").Pool(WORKERS, initializer=init) as p:
        return [v for part in p.map(fn, parts) for v in part]


def cosine(m1, i1, m2, i2, tol=0.01):
    """貪欲 1 対 1 照合の cosine (強度は pp_v1 の √ 済み)。"""
    if len(m1) == 0 or len(m2) == 0:
        return 0.0
    pairs = []
    j0 = 0
    for a in range(len(m1)):
        while j0 < len(m2) and m2[j0] < m1[a] - tol:
            j0 += 1
        j = j0
        while j < len(m2) and m2[j] <= m1[a] + tol:
            pairs.append((i1[a] * i2[j], a, j))
            j += 1
    if not pairs:
        return 0.0
    pairs.sort(reverse=True)
    ua, ub, s = set(), set(), 0.0
    for v, a, b in pairs:
        if a in ua or b in ub:
            continue
        ua.add(a); ub.add(b); s += v
    return float(s / (np.sqrt((i1 ** 2).sum()) * np.sqrt((i2 ** 2).sum())))


def _dup_init():
    from casmi.spectra import Store
    G["st"] = Store()


def _dup(rows):
    from casmi.spectra import preprocess
    st = G["st"]
    out = []
    for mz, it, prec, trows in rows:
        qm, qi = preprocess(np.asarray(mz), np.asarray(it), prec)
        best = 0.0
        for r in trows:
            tm, ti = st.get(int(r))
            best = max(best, cosine(qm, qi, tm, ti))
        out.append(best)
    return out


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    meta_cols = ["source", "library", "accession", "licence", "smiles", "adduct", "ionization_mode",
                 "instrument_type", "precursor_mz", "collision_energy_ev", "canon_ik14", "exact_mass"]
    d = pd.read_parquet(OPEN, columns=meta_cols)
    assert len(d) == 421_671, len(d)
    d["ri"] = np.arange(len(d))  # accession は multims2 で 204 件重複 → 行位置で spectrum を引く

    # --- key ---
    kp = WORK / "open_keys.parquet"
    if kp.exists():
        km = pd.read_parquet(kp)
    else:
        us = d.smiles.dropna().unique().tolist()
        km = pd.DataFrame({"smiles": us, "key": pmap(_keys, us, 500)})
        km.to_parquet(kp, index=False)
    d = d.merge(km, on="smiles", how="left", validate="many_to_one")
    assert (d.ri.values == np.arange(len(d))).all()
    assert d.key.notna().mean() > 0.99, d.key.notna().mean()
    print(f"key: {d.key.nunique():,} 構造 (smiles {len(km):,})", flush=True)

    # --- 照合先 ---
    g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "fold", "group_id", "j_layer", "np_score"])
    train_keys = set(g.metric_key.dropna())
    j_keys = set(g.loc[g.fold == "J", "metric_key"].dropna())
    pan = pd.read_parquet(P / "splits/split_v2/panels.parquet", columns=["panel", "group_id"])
    gk = g.dropna(subset=["metric_key"]).groupby("group_id").metric_key.apply(set)
    panel_keys = {pn: set().union(*[gk.get(x, set()) for x in pan.loc[pan.panel == pn, "group_id"].unique()])
                  for pn in ["J-alt", "J-np", "J-e180", "J-c1"]}
    msg_keys = set(pd.read_parquet(P / "p003/msg_keys.parquet").key.dropna())
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key"])
    pool_keys = set(pool.key.dropna())
    coco_keys = set(pd.read_parquet(P / "candidate_db/coconut_2026-10.parquet", columns=["key"]).key.dropna())
    e180_rest = set(pd.read_parquet(ROOT / "experiments/evidence/p028-g0/enveda180_rest_nn.parquet").key.dropna())
    mb_rest = set(pd.read_parquet(ROOT / "experiments/evidence/p028-g0/massbank_rest_nn.parquet").key.dropna())
    assert len(train_keys) > 250_000 and len(j_keys) > 3_000 and len(msg_keys) > 25_000 and len(pool_keys) > 700_000
    assert len(e180_rest) > 1_500 and all(len(v) > 200 for v in panel_keys.values())

    # --- 構造ごとの旗 ---
    s = d.groupby("key").agg(smiles=("smiles", "first"), n_spec=("smiles", "size"),
                             n_tims=("instrument_type", lambda x: int(x.str.contains("tims", case=False).sum())),
                             sources=("source", lambda x: ",".join(sorted(set(x))))).reset_index()
    s["in_train"] = s.key.isin(train_keys)
    s["in_J"] = s.key.isin(j_keys)
    for pn, ks in panel_keys.items():
        s[f"in_{pn}"] = s.key.isin(ks)
    s["in_msg"] = s.key.isin(msg_keys)
    s["in_pool_v1"] = s.key.isin(pool_keys)
    s["in_coconut"] = s.key.isin(coco_keys)
    s["in_e180_rest"] = s.key.isin(e180_rest)
    s["in_mb_rest"] = s.key.isin(mb_rest)
    new = s[~s.in_train].copy()
    print(f"train 外: {len(new):,} 構造", flush=True)
    new["np_score"] = pmap(_np, new.smiles.tolist(), 200, _np_init)
    pc = dict(pmap(lambda_pc_chunk, list(zip(new.key, new.smiles)), 100, _pc_init))
    new["in_pubchem"] = new.key.map(pc)
    s = s.merge(new[["key", "np_score", "in_pubchem"]], on="key", how="left")
    s.to_parquet(WORK / "open_struct.parquet", index=False)

    d["in_train"] = d.key.isin(train_keys)
    d["in_J"] = d.key.isin(j_keys)
    d["tims"] = d.instrument_type.fillna("").str.contains("tims", case=False)
    lib = d.groupby("library").agg(n_spec=("key", "size"), n_struct=("key", "nunique"),
                                   spec_not_train=("in_train", lambda x: int((~x).sum())),
                                   spec_in_J=("in_J", "sum"), tims=("tims", "sum")).reset_index()
    lib["struct_not_train"] = lib.library.map(d[~d.in_train].groupby("library").key.nunique()).fillna(0).astype(int)
    lib.sort_values("n_spec", ascending=False).to_csv(EV / "library_table.csv", index=False)

    # --- spectrum 単位の重複 (train に構造がある spectrum から抽出) ---
    tm = pd.read_parquet(P / "train_meta.parquet", columns=["row", "normalized_smiles", "adduct", "precursor_mz"])
    lk = pd.read_parquet(P / "label_keys.parquet", columns=["normalized_smiles", "metric_key"])
    tm = tm.merge(lk, on="normalized_smiles", how="left")
    tm = tm.dropna(subset=["metric_key"])
    tm["pk"] = tm.metric_key + "|" + tm.adduct.astype(str)
    tidx = tm.groupby("pk").agg(rows=("row", list), precs=("precursor_mz", list))
    cand = d[d.in_train].copy()
    cand["pk"] = cand.key + "|" + cand.adduct.astype(str)
    samp = cand.sample(min(N_DUP, len(cand)), random_state=0)
    spec = pd.read_parquet(OPEN, columns=["ms2_mzs", "ms2_normalized_intensities"]).iloc[samp.ri.values]
    assert len(spec) == len(samp)
    jobs, has_ref = [], []
    for (pk, prec), mz, it in zip(samp[["pk", "precursor_mz"]].itertuples(index=False), spec.ms2_mzs, spec.ms2_normalized_intensities):
        if pk in tidx.index:
            rr, pp = tidx.at[pk, "rows"], np.asarray(tidx.at[pk, "precs"], float)
            trows = [r for r, q in zip(rr, pp) if abs(q - prec) <= 0.01][:200]
        else:
            trows = []
        has_ref.append(len(trows) > 0)
        jobs.append((mz, it, prec, trows))
    samp["has_ref_same_adduct"] = has_ref
    samp["max_cos"] = pmap(_dup, jobs, 200, _dup_init)
    samp.drop(columns=["smiles"]).to_parquet(EV / "dup_sample.parquet", index=False)

    # --- 要約 ---
    tims_struct = s[s.n_tims > 0]
    out = {
        "n_spectra": len(d), "n_struct": int(s.key.nunique()),
        "canon_ik14_eq_metric_key": float((d.canon_ik14 == d.key.str[:14]).mean()),
        "a_struct_not_train": int((~s.in_train).sum()),
        "a_spec_not_train": int((~d.in_train).sum()),
        "a_struct_not_train_not_msg": int((~s.in_train & ~s.in_msg).sum()),
        "b_struct_in_J": int(s.in_J.sum()),
        "b_by_panel": {pn: int(s[f"in_{pn}"].sum()) for pn in panel_keys},
        "b_panel_size": {pn: len(v) for pn, v in panel_keys.items()},
        "b_spec_in_J": int(d.in_J.sum()),
        "c_adduct_all": d.adduct.value_counts().to_dict(),
        "c_adduct_not_train": d.loc[~d.in_train, "adduct"].value_counts().to_dict(),
        "c_ion_mode_not_train": d.loc[~d.in_train, "ionization_mode"].value_counts().to_dict(),
        "c_tims_spec": int(d.tims.sum()), "c_tims_struct": int(len(tims_struct)),
        "c_tims_struct_not_train": int((~tims_struct.in_train).sum()),
        "c_instr_not_train_top": d.loc[~d.in_train, "instrument_type"].value_counts().head(12).to_dict(),
        "c_np_score_not_train_q": {str(q): float(new.np_score.quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "c_np_score_train_q": {str(q): float(g.np_score.quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "c_np_score_Jalt_threshold": 0.48,
        "c_not_train_np_ge_048": int((new.np_score >= 0.48).sum()),
        "c_mass_not_train_q": {str(q): float(v) for q, v in
                                d[~d.in_train].drop_duplicates("key").exact_mass.quantile([0.1, 0.5, 0.9]).items()},
        "d_not_train_in_pool_v1": int((~s.in_train & s.in_pool_v1).sum()),
        "d_not_train_in_coconut": int((~s.in_train & s.in_coconut).sum()),
        "d_not_train_in_pubchem": int(new.in_pubchem.fillna(False).astype(bool).sum()),
        "d_not_train_not_pubchem_not_pool": int((~new.in_pubchem.fillna(False).astype(bool)
                                                  & ~new.key.isin(pool_keys)).sum()),
        "d_e180_rest_in_open": int(s.in_e180_rest.sum()), "d_e180_rest_n": len(e180_rest),
        "d_mb_rest_in_open": int(s.in_mb_rest.sum()), "d_mb_rest_n": len(mb_rest),
        "dup_n": len(samp), "dup_has_ref_frac": float(samp.has_ref_same_adduct.mean()),
        "dup_cos_q_with_ref": {str(q): float(samp.loc[samp.has_ref_same_adduct, "max_cos"].quantile(q))
                               for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "dup_frac_cos_ge_095_with_ref": float((samp.loc[samp.has_ref_same_adduct, "max_cos"] >= 0.95).mean()),
        "dup_frac_cos_ge_099_with_ref": float((samp.loc[samp.has_ref_same_adduct, "max_cos"] >= 0.99).mean()),
        "dup_by_source": samp.groupby("source").apply(
            lambda x: {"n": len(x), "has_ref": float(x.has_ref_same_adduct.mean()),
                       "cos_ge_095": float((x.max_cos >= 0.95).mean())}).to_dict(),
        "dup_by_library_top": {k: {"n": len(x), "cos_ge_095": float((x.max_cos >= 0.95).mean()),
                                   "cos_med": float(x.max_cos.median())}
                               for k, x in samp.groupby("library") if len(x) >= 200},
    }
    json.dump(out, open(EV / "g0.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


def lambda_pc_chunk(items):
    return [_pc(t) for t in items]


if __name__ == "__main__":
    main()
