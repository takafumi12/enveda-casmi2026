"""PROP-003 §2 #2: MassSpecGym (ICEBERG msg_all / GLACIER の学習集合) と J 構造・候補の重なり。

- in_msg: MSG の SMILES を casmi.metric の key にして、J 分子の正解 key 集合と突合 (分子単位、正解のどれかが入れば in)
- 最近傍 Tanimoto (ECFP4 2048): 正解・候補それぞれの MSG 内最近傍 (B4 の交絡層別用)
- MSG 1.0 (MassSpecGym.tsv) と 1.5 の差分も記録 (ckpt の学習版は未確認のため)
- spectrum 単位の重なり (記述): in_msg 分子の query spectrum と、MSG の同 key・同 adduct・|Δprecursor| ≤ 0.01 の spectrum の
  最大 cosine (0.01 Da 丸め、√強度)

出力: data/processed/p003/msg_keys.parquet / cand_msg.parquet / mol_msg.parquet、evidence p003-gate0/msg_overlap.json
"""
from __future__ import annotations

import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MSG = ROOT / "data/external/massspecgym"
OUT = ROOT / "data/processed/p003"
EV = ROOT / "experiments/evidence/p003-gate0"
POOL = ROOT / "data/processed/candidate_db/pool_v1"
BANDS = [(-1, 0.5, "<0.5"), (0.5, 0.8, "0.5-0.8"), (0.8, 1.01, "≥0.8")]


def _key(s):
    from casmi.metric import metric_key
    return metric_key(s)


def keys_parallel(smiles):
    w = int(os.environ.get("CASMI_MAX_WORKERS", 8))
    with get_context("spawn").Pool(w) as p:
        return p.map(_key, smiles, chunksize=500)


def band(x):
    out = np.full(len(x), "", dtype=object)
    for lo, hi, name in BANDS:
        out[(x >= lo) & (x < hi)] = name
    return out


def nn_tanimoto(A, B, chunk=64):
    """A [m,W] の各行について B [n,W] 内の最大 Tanimoto。"""
    from casmi.fp import popcount
    pb = popcount(B)
    res = np.zeros(len(A))
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        inter = np.bitwise_count(a[:, None, :] & B[None, :, :]).sum(-1, dtype=np.int64)
        union = popcount(a)[:, None] + pb[None, :] - inter
        res[i:i + chunk] = np.where(union > 0, inter / np.maximum(union, 1), 0.0).max(1)
    return res


def bin_vec(mz, it):
    mz = np.asarray(mz, float); it = np.sqrt(np.clip(np.asarray(it, float), 0, None))
    d = {}
    for m, v in zip(np.round(mz, 2), it):
        d[m] = d.get(m, 0.0) + v
    return d


def cos(a, b):
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = np.sqrt(sum(v * v for v in a.values())); nb = np.sqrt(sum(v * v for v in b.values()))
    return float(num / (na * nb)) if na > 0 and nb > 0 else 0.0


def main():
    from casmi.fp import fingerprints
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- MSG の key (1.0 / 1.5)
    msg = {}
    for ver, f in [("1.0", "MassSpecGym.tsv"), ("1.5", "MassSpecGym1.5.tsv")]:
        d = pd.read_csv(MSG / f, sep="\t", usecols=["identifier", "smiles", "inchikey", "adduct", "fold", "precursor_mz",
                                                     "mzs", "intensities", "instrument_type", "collision_energy"])
        msg[ver] = d
    us = sorted(set(msg["1.0"]["smiles"]) | set(msg["1.5"]["smiles"]))
    ks = keys_parallel(us)
    bad = [s for s, k in zip(us, ks) if k is None]
    kmap = dict(zip(us, ks))
    for ver in msg:
        msg[ver]["key"] = msg[ver]["smiles"].map(kmap)
    pd.DataFrame({"smiles": us, "key": ks}).to_parquet(OUT / "msg_keys.parquet", index=False)
    ver_diff = {
        "n_rows": {v: int(len(d)) for v, d in msg.items()},
        "n_keys": {v: int(d["key"].nunique()) for v, d in msg.items()},
        "n_unparsable_smiles": len(bad),
        "keys_only_in_1.0": int(len(set(msg["1.0"]["key"].dropna()) - set(msg["1.5"]["key"].dropna()))),
        "keys_only_in_1.5": int(len(set(msg["1.5"]["key"].dropna()) - set(msg["1.0"]["key"].dropna()))),
        "rows_key_changed": int((msg["1.0"].set_index("identifier")["key"]
                                 != msg["1.5"].set_index("identifier")["key"].reindex(msg["1.0"]["identifier"])).sum()),
        "fold_counts": msg["1.5"]["fold"].value_counts().to_dict(),
    }
    m15 = msg["1.5"].dropna(subset=["key"])
    keys_all = set(m15["key"])
    keys_by_fold = {f: set(g["key"]) for f, g in m15.groupby("fold")}
    keys_10 = set(msg["1.0"]["key"].dropna())

    # MSG 構造の fp (1.5 の key 代表 SMILES)
    rep = m15.drop_duplicates("key")[["key", "smiles"]].reset_index(drop=True)
    fp_msg = fingerprints(rep["smiles"].tolist())

    # ---- J 分子 (正解 key 集合) と候補
    ct = pd.read_parquet(OUT / "cand_table.parquet")
    mol = pd.read_parquet(OUT / "mol_table.parquet")
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    from casmi.pool import truth_keyset
    tk = {qid: truth_keyset(q.at[qid, "truth_smiles"]) for qid in mol["qid"]}
    mol["in_msg"] = [bool(tk[x] & keys_all) for x in mol["qid"]]
    mol["in_msg_10"] = [bool(tk[x] & keys_10) for x in mol["qid"]]
    for f in ["train", "val", "test"]:
        mol[f"in_msg_{f}"] = [bool(tk[x] & keys_by_fold.get(f, set())) for x in mol["qid"]]

    pool_fp = np.load(POOL / "fp.npy")
    up = np.unique(np.concatenate([ct["pidx"].to_numpy(), ct.loc[ct["decoy_pidx"] >= 0, "decoy_pidx"].to_numpy()]))
    pkey = pd.read_parquet(POOL / "pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
    nn = nn_tanimoto(pool_fp[up], fp_msg)
    cm = pd.DataFrame({"pidx": up, "key": pkey.reindex(up).to_numpy(), "msg_nn_tani": nn})
    cm["in_msg"] = cm["key"].isin(keys_all)
    cm.to_parquet(OUT / "cand_msg.parquet", index=False)
    cmi = cm.set_index("pidx")

    # 正解の最近傍: 窓内の正解 pidx の最大 (窓外 6 件は SMILES から)
    t_nn = ct[ct["is_truth"]].groupby("qid")["pidx"].apply(lambda s: float(cmi.loc[s, "msg_nn_tani"].max()))
    miss = [x for x in mol["qid"] if x not in t_nn.index]
    if miss:
        fps = fingerprints([q.at[x, "truth_smiles"].split(",")[0] for x in miss])
        for x, v in zip(miss, nn_tanimoto(fps, fp_msg)):
            t_nn[x] = float(v)
    mol["truth_msg_nn"] = t_nn.reindex(mol["qid"]).to_numpy()
    mol.loc[mol["in_msg"], "truth_msg_nn"] = 1.0
    mol["nn_band"] = band(mol["truth_msg_nn"].to_numpy())
    # 誤答 1 位の最近傍
    top1 = ct[ct["a_pos"] == 1].set_index("qid")["pidx"]
    mol["top1_msg_nn"] = cmi["msg_nn_tani"].reindex(top1.reindex(mol["qid"])).to_numpy()
    mol["top1_in_msg"] = cmi["in_msg"].reindex(top1.reindex(mol["qid"])).to_numpy()

    # ---- spectrum 単位の重なり (in_msg 分子の query spectrum)
    sp = pd.read_parquet(OUT / "spectra_table.parquet")
    sp = sp[sp["covered"] & sp["qid"].isin(mol.loc[mol["in_msg"], "qid"])]
    tr = pd.read_parquet(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities"])
    m15i = {k: g for k, g in m15.groupby("key")}
    spec_rows = []
    for _, r in sp.iterrows():
        cands = [m15i[k] for k in tk[r["qid"]] if k in m15i]
        if not cands:
            continue
        g = pd.concat(cands)
        g = g[(g["adduct"] == r["adduct"]) & ((g["precursor_mz"] - r["precursor_mz"]).abs() <= 0.01)]
        best = 0.0
        if len(g):
            a = bin_vec(tr.at[r["row"], "ms2_mzs"], tr.at[r["row"], "ms2_normalized_intensities"])
            for mz, it in zip(g["mzs"], g["intensities"]):
                best = max(best, cos(a, bin_vec([float(x) for x in mz.split(",")], [float(x) for x in it.split(",")])))
        spec_rows.append({"qid": r["qid"], "row": int(r["row"]), "n_msg_same_adduct_prec": int(len(g)), "max_cos": best})
    spov = pd.DataFrame(spec_rows)
    spov.to_parquet(OUT / "spec_msg_overlap.parquet", index=False)
    mol = mol.merge(spov.groupby("qid")["max_cos"].max().rename("spec_msg_max_cos"), left_on="qid",
                    right_index=True, how="left")
    mol.to_parquet(OUT / "mol_msg.parquet", index=False)

    # ---- 要約: 層別 n (R-1 B4 — 実測より前に)
    summ = {"msg_version_diff": ver_diff, "in_msg_basis": "MassSpecGym1.5.tsv 全 fold (msg_all は全 fold 学習)",
            "panels": {}}
    for p in ["J-np", "J-alt"]:
        m = mol[mol["panel"] == p]
        e = m["has_covered"]
        d = {"n_mol": int(len(m)), "in_msg": int(m["in_msg"].sum()), "in_msg_1.0": int(m["in_msg_10"].sum()),
             "in_msg_by_fold": {f: int(m[f"in_msg_{f}"].sum()) for f in ["train", "val", "test"]},
             "eligible(has_covered)": {"all": int(e.sum()), "msg_out": int((e & ~m["in_msg"]).sum()),
                                       "msg_in": int((e & m["in_msg"]).sum())},
             "eligible_by_stage_msg_out": m[e & ~m["in_msg"]]["stage"].value_counts().to_dict(),
             "eligible_L4_noref_msg_out": int((e & ~m["in_msg"] & m["L4_noref"]).sum()),
             "eligible_msg_out_nn_band": m[e & ~m["in_msg"]]["nn_band"].value_counts().to_dict(),
             "truth_msg_nn_quantiles_msg_out": [float(x) for x in
                                                np.quantile(m.loc[~m["in_msg"], "truth_msg_nn"], [.1, .25, .5, .75, .9])],
             "top1_wrong_in_msg_frac": float(m.loc[m["stage"] != "hit1", "top1_in_msg"].mean()),
             "top1_wrong_msg_nn_median": float(m.loc[m["stage"] != "hit1", "top1_msg_nn"].median()),
             }
        c = ct[(ct["panel"] == p) & ct["in_rerank"] & ~ct["is_truth"]]
        d["rerank_wrong_in_msg_frac"] = float(cmi["in_msg"].reindex(c["pidx"]).mean())
        d["rerank_wrong_msg_nn_median"] = float(cmi["msg_nn_tani"].reindex(c["pidx"]).median())
        s = spov[spov["qid"].isin(m["qid"])]
        d["spectrum_overlap_in_msg"] = {"n_covered_spectra": int(len(s)),
                                        "n_with_same_adduct_prec": int((s["n_msg_same_adduct_prec"] > 0).sum()) if len(s) else 0,
                                        "n_max_cos_ge_0.95": int((s["max_cos"] >= 0.95).sum()) if len(s) else 0,
                                        "n_max_cos_ge_0.99": int((s["max_cos"] >= 0.99).sum()) if len(s) else 0}
        summ["panels"][p] = d
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(summ, open(EV / "msg_overlap.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
