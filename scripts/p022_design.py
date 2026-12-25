#!/usr/bin/env python3
"""PROP-022 起案用の予備測定 (gate 0 ではない)。

(1) T-alt の A' の並び (p017 の talt_a) で、正解より上にいる候補が同じ分子式の異性体である割合と、MRR の損のうち
    「上が全部異性体」の分子の取り分。特徴は見ないので、gate 0 (T-alt) の独立性は崩さない。
(2) 学習 fold 0-3 の c2 分子 (T-alt・J は使わない) で、正解 vs 同じ式の候補の対について、MetFrag-lite の値と
    試作の断片特徴がどれだけ正解の側を指すか (対の勝率と、対の差の logistic の交差検証 AUC)。FPNet の対数尤度は
    OOF half の logits なので学習分子でも out-of-sample。

出力: experiments/evidence/p022-design/{talt_isomer_share.json, pair_auc.json, pair_feats.parquet}
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.metfrag import ABS_TOL, H, PPM, PREC_EXCL, PROTON, MAX_BONDS_PAIR, _ring_systems  # noqa: E402
from casmi.spectra import Store  # noqa: E402

OUT = ROOT / "experiments/evidence/p022-design"
NA = 22.98922070
G = {}


def frag_cuts(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """metfrag.fragment_masses と同じ断片集合に、作るのに要る最小の切断数 (0/1/2) を付けたもの。"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(0), np.zeros(0)
    pt = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    am = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb = len(bonds)
    best = {round(float(am.sum()), 5): 0}

    def comps(skip):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, (u, v) in enumerate(bonds):
            if k in skip:
                continue
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
        return np.array([find(i) for i in range(n)])

    def add(r, c):
        for root in np.unique(r):
            m = round(float(am[r == root].sum()), 5)
            if m not in best or best[m] > c:
                best[m] = c

    for i in range(nb):
        add(comps({i}), 1)
    ri = mol.GetRingInfo()
    in_ring = [ri.NumBondRings(k) > 0 for k in range(nb)]
    sys_of = _ring_systems(mol, ri) if any(in_ring) else {}
    if nb <= MAX_BONDS_PAIR:
        for i in range(nb):
            for j in range(i + 1, nb):
                if in_ring[i] != in_ring[j] or (in_ring[i] and sys_of.get(i) != sys_of.get(j)):
                    continue
                r = comps({i, j})
                if len(np.unique(r)) > 1:
                    add(r, 2)
    m = np.array(sorted(best))
    return m, np.array([best[x] for x in m], float)


def peak_cost(mz, frag, cuts, positive, na):
    """peak ごとの最小コスト (切断数 + 0.5|H 移動| + Na 付加なら 0.5)。説明できなければ inf。"""
    ks = np.arange(-2, 3)
    charges = [(PROTON if positive else -PROTON, 0.0)]
    if na and positive:
        charges.append((NA - 0.00054858, 0.5))
    cost = np.full(len(mz), np.inf)
    if len(frag) == 0:
        return cost
    tol = np.maximum(mz * PPM * 1e-6, ABS_TOL)
    for ch, pen in charges:
        for k in ks:
            ion = frag + k * H + ch
            j = np.clip(np.searchsorted(ion, mz), 1, len(ion) - 1)
            dl, dr = np.abs(ion[j - 1] - mz), np.abs(ion[j] - mz)
            jj = np.where(dl <= dr, j - 1, j)
            hit = np.minimum(dl, dr) <= tol
            c = cuts[jj] + 0.5 * abs(k) + pen
            cost = np.where(hit, np.minimum(cost, c), cost)
    return cost


def _frag(args):
    pidx, smi = args
    return pidx, frag_cuts(smi)


def _mol(task):
    """task = (qid, rows, pidx 配列)。候補 × 特徴 (spectrum 平均)。"""
    qid, rows, pids = task
    st, frags, pos, na = G["store"], G["frags"], G["pos"], G["na"]
    feats = {k: np.zeros((len(pids), len(rows))) for k in ("mf_ref", "mf_ref_na", "mf1", "mfc", "top3", "rare")}
    valid = np.zeros(len(rows), bool)
    for s, r in enumerate(rows):
        mz, it = st.get(r)
        mz, it = mz.astype(np.float64), it.astype(np.float64)
        keep = np.abs(mz - st.precursor_mz[r]) > PREC_EXCL
        mz, it = mz[keep], it[keep]
        if len(mz) == 0:
            continue
        valid[s] = True
        w = it / it.sum()
        top = np.argsort(-it)[:3]
        C = np.stack([peak_cost(mz, *frags[p], pos[r], False) for p in pids])          # [cand, peak]
        Cn = np.stack([peak_cost(mz, *frags[p], pos[r], na[r]) for p in pids]) if na[r] else C
        E = np.isfinite(C)
        share = E.mean(0)                                                             # 候補集合のうち説明できる割合
        feats["mf_ref"][:, s] = E @ w
        feats["mf_ref_na"][:, s] = np.isfinite(Cn) @ w
        feats["mf1"][:, s] = (C <= 1.5) @ w
        feats["mfc"][:, s] = np.where(E, np.exp(-np.where(E, C, 0)), 0) @ w
        feats["top3"][:, s] = E[:, top].mean(1)
        feats["rare"][:, s] = (E * (1 - share)[None, :]) @ w
    out = {k: (v[:, valid].mean(1) if valid.any() else np.full(len(pids), np.nan)) for k, v in feats.items()}
    return qid, pids, out


def talt_isomer_share(pool):
    a = pd.read_parquet(ROOT / "data/processed/p017/data/talt_a.parquet")
    a = a.merge(pool[["key", "formula"]], on="key", how="left")
    assert a["formula"].notna().mean() > 0.99, "pool との key 結合が失敗"
    res = []
    for qid, g in a.groupby("qid"):
        t = g[g["is_truth"]]
        if t.empty:
            continue
        pt, ft = int(t["pos"].iloc[0]), t["formula"].iloc[0]
        above = g[g["pos"] < pt]
        res.append({"qid": qid, "pos": pt, "n_above": len(above), "n_above_iso": int((above["formula"] == ft).sum()),
                    "n_iso_list": int((g["formula"] == ft).sum()) - 1})
    d = pd.DataFrame(res)
    d["loss"] = 1 - 1 / d["pos"]
    lost = d[d["pos"] > 1]
    all_iso = lost["n_above"] == lost["n_above_iso"]
    return {
        "n_mol_talt": int(a["qid"].nunique()), "n_truth_in_list": len(d), "n_pos_gt1": len(lost),
        "mrr_given_c": float((1 / d["pos"]).mean()),
        "share_above_isomer (候補単位)": float(lost["n_above_iso"].sum() / lost["n_above"].sum()),
        "share_mol_all_above_isomer": float(all_iso.mean()),
        "share_loss_all_above_isomer": float(lost.loc[all_iso, "loss"].sum() / lost["loss"].sum()),
        "share_mol_top1_isomer": float((lost["n_above_iso"] >= 1).mean()),
        "median_iso_in_list": float(d["n_iso_list"].median()),
        "loss_sum_per_mol_in_list": float(d["loss"].mean()),
        "note": "A' の並び (talt_a = PROP-017 の A' 側、5 本平均)。分子式は pool_v1 の formula。特徴は見ていない",
    }


def pair_auc(df, feats_sets, n_split=5, seed=0):
    """対 (正解, 同じ式の候補) の差の logistic。符号を対称化 (両向き) し、分子でまとめた 5 分割の AUC。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    qids = df["qid"].unique()
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(qids, rng.integers(0, n_split, len(qids))))
    f = df["qid"].map(fold_of).to_numpy()
    out = {}
    for name, cols in feats_sets.items():
        X = df[[c + "_d" for c in cols]].fillna(0).to_numpy()
        X2, y2, f2 = np.vstack([X, -X]), np.r_[np.ones(len(X)), np.zeros(len(X))], np.r_[f, f]
        p = np.zeros(len(y2))
        for k in range(n_split):
            tr, te = f2 != k, f2 == k
            mu, sd = X2[tr].mean(0), X2[tr].std(0) + 1e-9
            m = LogisticRegression(C=1.0, max_iter=1000, fit_intercept=False).fit((X2[tr] - mu) / sd, y2[tr])
            p[te] = m.decision_function((X2[te] - mu) / sd)
        out[name] = round(float(roc_auc_score(y2, p)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mol", type=int, default=1500)
    ap.add_argument("--top", type=int, default=20, help="FPNet 順の上位何本を希少度の参照集合に入れるか")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 8)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "key", "smiles", "formula"])

    share = talt_isomer_share(pool)
    json.dump(share, open(OUT / "talt_isomer_share.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(share, ensure_ascii=False, indent=1), flush=True)

    # (2) 学習 fold 0-3 の c2 分子
    own = ROOT / "data/processed/p008/own"
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    q = q[(q["set"] == "train") & (q["mode"] == "c2") & (q["fold"].isin(["0", "1", "2", "3", 0, 1, 2, 3]))]
    fm = pd.read_parquet(own / "features_molecule.parquet", columns=["qid", "pidx", "fp_ll_mean", "mf_mean", "mf_max", "mf_npeak"])
    cand = pd.read_parquet(ROOT / "data/processed/p002/cand.parquet")
    cand = cand[cand["qid"].isin(q["qid"])].merge(fm, on=["qid", "pidx"]).merge(pool[["pidx", "formula", "smiles"]], on="pidx")
    has_t = cand.groupby("qid")["is_truth"].any()
    qids = has_t[has_t].index.to_numpy()
    qids = np.random.default_rng(0).permutation(np.sort(qids))[: a.n_mol]
    cand = cand[cand["qid"].isin(qids)].copy()
    cand["fp_rank"] = cand.groupby("qid")["fp_ll_mean"].rank(ascending=False, method="first")
    tf = cand[cand["is_truth"]].set_index("qid")["formula"]
    cand["iso"] = cand["formula"].to_numpy() == cand["qid"].map(tf).to_numpy()
    sel = cand[(cand["fp_rank"] <= a.top) | cand["is_truth"] | (cand["iso"] & (cand["fp_rank"] <= 50))]
    print(f"学習分子 {len(qids):,}、計算する候補 {len(sel):,} (うち同じ式 {int((sel['iso'] & ~sel['is_truth']).sum()):,})", flush=True)

    t = time.time()
    need = sel[["pidx", "smiles"]].drop_duplicates("pidx")
    with get_context("spawn").Pool(a.workers) as p:
        frags = dict(p.imap_unordered(_frag, list(zip(need["pidx"].tolist(), need["smiles"])), chunksize=16))
    print(f"断片 {len(frags):,} 構造 {time.time() - t:.0f}s", flush=True)

    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["ionization_mode", "adduct"])
    G["store"], G["frags"] = Store(), frags
    G["pos"] = (meta["ionization_mode"] == "positive").to_numpy()
    G["na"] = meta["adduct"].astype(str).str.contains("Na").to_numpy()
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    rows_of = qs[qs["qid"].isin(qids)].groupby("qid")["row"].apply(np.asarray)
    tasks = [(qid, rows_of[qid], g["pidx"].to_numpy()) for qid, g in sel.groupby("qid", sort=True)]
    res = []
    with get_context("fork").Pool(a.workers) as p:
        for qid, pids, out in p.imap_unordered(_mol, tasks, chunksize=8):
            res.append(pd.DataFrame({"qid": qid, "pidx": pids, **out}))
    F = pd.concat(res, ignore_index=True)
    sel = sel.merge(F, on=["qid", "pidx"])
    assert sel["mf_ref"].fillna(0).gt(0).mean() > 0.3, "試作の説明割合がほぼ全ゼロ (配線を疑う)"
    ident = float(np.corrcoef(sel["mf_ref"].fillna(0), sel["mf_mean"].fillna(0))[0, 1])
    print(f"identity: 試作 mf_ref と既存 mf_mean の相関 {ident:.4f} 、|差|>1e-6 の割合 "
          f"{float((np.abs(sel['mf_ref'].fillna(0) - sel['mf_mean'].fillna(0)) > 1e-6).mean()):.4f}  {time.time() - t:.0f}s", flush=True)

    # 対 (正解 vs 同じ式の候補)
    FE = ["fp_ll_mean", "mf_mean", "mf_max", "mf_npeak", "mf_ref_na", "mf1", "mfc", "top3", "rare"]
    tr = sel[sel["is_truth"]].set_index("qid")
    oth = sel[sel["iso"] & ~sel["is_truth"]].copy()
    for c in FE:
        oth[c + "_d"] = oth["qid"].map(tr[c]).to_numpy() - oth[c].to_numpy()
    oth["fp_lose"] = oth["fp_ll_mean_d"] < 0
    oth.to_parquet(OUT / "pair_feats.parquet", index=False)

    def win(d, c):
        x = d[c + "_d"].to_numpy()
        w = np.where(np.isnan(x), 0.5, (x > 1e-9) + 0.5 * (np.abs(x) <= 1e-9))
        return round(float(pd.Series(w).groupby(d["qid"].to_numpy()).mean().mean()), 4)

    def wdiff(d, c, B=2000):
        def per(col):
            x = d[col + "_d"].to_numpy()
            w = np.where(np.isnan(x), 0.5, (x > 1e-9) + 0.5 * (np.abs(x) <= 1e-9))
            return pd.Series(w).groupby(d["qid"].to_numpy()).mean()
        diff = (per(c) - per("mf_mean")).to_numpy()
        rng = np.random.default_rng(1)
        bs = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)])
        return [round(float(diff.mean()), 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]

    sets = {"fp": ["fp_ll_mean"], "fp+mf": ["fp_ll_mean", "mf_mean", "mf_max", "mf_npeak"],
            "fp+mf+new": ["fp_ll_mean", "mf_mean", "mf_max", "mf_npeak", "mf_ref_na", "mf1", "mfc", "top3", "rare"],
            "mf": ["mf_mean", "mf_max", "mf_npeak"], "new": ["mf_ref_na", "mf1", "mfc", "top3", "rare"],
            "mf+new": ["mf_mean", "mf_max", "mf_npeak", "mf_ref_na", "mf1", "mfc", "top3", "rare"]}
    lose = oth[oth["fp_lose"]]
    out = {
        "n_mol": int(len(qids)), "n_mol_with_isomer_pair": int(oth["qid"].nunique()), "n_pairs": len(oth),
        "n_pairs_fp_lose": len(lose), "identity_corr_mf_ref_vs_mf_mean": ident,
        "win_rate_all (分子平均、同点 0.5)": {c: win(oth, c) for c in FE},
        "win_rate_fp_lose (FPNet が負けている対)": {c: win(lose, c) for c in FE},
        "tie_rate_mf_mean": float((np.abs(oth["mf_mean_d"]) <= 1e-9).mean()),
        "pair_auc_cv_all": pair_auc(oth, sets),
        "pair_auc_cv_fp_lose (fp を含む組は選別で自明になるので除く)": pair_auc(lose, {k: v for k, v in sets.items() if "fp" not in k}),
        "win_diff_vs_mf_mean_ci (分子 bootstrap 2000)": {c: {"all": wdiff(oth, c), "fp_lose": wdiff(lose, c)}
                                                         for c in ["mf_ref_na", "mf1", "mfc", "top3", "rare"]},
        "note": "学習 fold 0-3 の c2 分子 (T-alt・J 不使用)。対 = 正解 vs FPNet 上位 50 内の同じ分子式の候補。FPNet は OOF half",
    }
    json.dump(out, open(OUT / "pair_auc.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
