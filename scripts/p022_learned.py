#!/usr/bin/env python3
"""PROP-022 起案用の予備測定 (2): 結合の切れやすさを学習 spectrum から数えた「学習した MetFrag」(F6 の試作)。

学習: 学習 fold 0-1 の c2 分子の正解構造で、切断 (非環 1 本 / 同じ環系の環 2 本) ごとに、できた断片が peak で
観測されたか (±2H、proton) を数え、結合の種類 (両端の元素・ヘテロ隣接・C=O、結合次数、環) ごとの観測率を作る
(後退つき平滑化)。採点: 候補の断片ごとの確からしさ = 生成する切断の観測率の積の最大、spectrum の特徴
mfl = Σ 強度 × (説明する断片の確からしさの最大) / Σ 強度。
評価: p022_design.py の対 (pair_feats.parquet) のうち fold 2-3 の分子 (学習と分子が重ならない)。
出力: experiments/evidence/p022-design/learned.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.channels.metfrag import ABS_TOL, H, MAX_BONDS_PAIR, PPM, PREC_EXCL, PROTON, _ring_systems  # noqa: E402
from casmi.spectra import Store  # noqa: E402
from p022_design import pair_auc  # noqa: E402

OUT = ROOT / "experiments/evidence/p022-design"
G = {}


def _atom_desc(a, partner):
    het = sum(1 for n in a.GetNeighbors() if n.GetIdx() != partner and n.GetSymbol() in ("O", "N", "S"))
    co = any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(a).GetSymbol() == "O" for b in a.GetBonds())
    return f"{a.GetSymbol()}{min(het, 2)}{'k' if co else ''}"


def cut_sets(smiles):
    """[(結合 key の組, 断片質量の配列 (分子全体以外))]、断片の質量は metfrag と同じ定義。"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    pt = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    am = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    bl = list(mol.GetBonds())
    nb = len(bl)
    ri = mol.GetRingInfo()
    in_ring = [ri.NumBondRings(k) > 0 for k in range(nb)]
    keys = []
    for b in bl:
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        d = sorted([_atom_desc(u, v.GetIdx()), _atom_desc(v, u.GetIdx())])
        keys.append((d[0], d[1], str(b.GetBondType()), in_ring[b.GetIdx()]))
    pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bl]

    def comps(skip):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, (u, v) in enumerate(pairs):
            if k in skip:
                continue
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
        return np.array([find(i) for i in range(n)])

    out = []
    for i in range(nb):
        if in_ring[i]:
            continue
        r = comps({i})
        out.append(((keys[i],), np.array([am[r == x].sum() for x in np.unique(r)])))
    sys_of = _ring_systems(mol, ri) if any(in_ring) else {}
    if nb <= MAX_BONDS_PAIR:
        for i in range(nb):
            for j in range(i + 1, nb):
                if in_ring[i] != in_ring[j] or (in_ring[i] and sys_of.get(i) != sys_of.get(j)):
                    continue
                r = comps({i, j})
                u = np.unique(r)
                if len(u) > 1:
                    out.append(((keys[i], keys[j]), np.array([am[r == x].sum() for x in u])))
    return out


def matched(mz, masses, positive):
    """masses の各断片が peak で観測されたか (±2H、proton)。"""
    if len(mz) == 0:
        return np.zeros(len(masses), bool)
    ch = PROTON if positive else -PROTON
    ion = (masses[:, None] + np.arange(-2, 3)[None, :] * H + ch)
    srt = np.sort(mz)
    j = np.clip(np.searchsorted(srt, ion), 1, len(srt) - 1)
    d = np.minimum(np.abs(srt[j] - ion), np.abs(srt[j - 1] - ion))
    return (d <= np.maximum(ion * PPM * 1e-6, ABS_TOL)).any(1)


def _peaks(r):
    mz, it = G["store"].get(r)
    keep = np.abs(mz - G["store"].precursor_mz[r]) > PREC_EXCL
    return mz[keep].astype(np.float64), it[keep].astype(np.float64)


def _learn(task):
    """正解構造 1 つ × その spectrum。返り値 = {key: [観測数, 試行数]} (非環 1 本は 1 結合、環 2 本は両方に数える)。"""
    smi, rows = task
    cs = cut_sets(smi)
    cnt = defaultdict(lambda: [0, 0])
    for r in rows:
        mz, _ = _peaks(r)
        if len(mz) == 0:
            continue
        for ks, ms in cs:
            if len(ks) == 2 and not ks[0][3]:
                continue                                   # 非環 2 本は 1 本の積で表すので学習に使わない
            hit = bool(matched(mz, ms, G["pos"][r]).any())
            for k in ks:
                cnt[k][0] += hit
                cnt[k][1] += 1
    return dict(cnt)


def _score(task):
    qid, rows, items = task                                 # items = [(pidx, smiles)]
    rate, back, glob = G["rate"], G["back"], G["glob"]

    def pr(k):
        return rate.get(k, back.get(k[2:], glob))

    vals = []
    for pidx, smi in items:
        cs = cut_sets(smi)
        prob = {}
        for ks, ms in cs:
            p = float(np.prod([pr(k) for k in ks]))
            for m in ms:
                mm = round(float(m), 5)
                prob[mm] = max(prob.get(mm, 0.0), p)
        fm = np.array(sorted(prob))
        fp = np.array([prob[x] for x in fm])
        per = []
        for r in rows:
            mz, it = _peaks(r)
            if len(mz) == 0 or len(fm) == 0:
                continue
            ch = PROTON if G["pos"][r] else -PROTON
            best = np.zeros(len(mz))
            tol = np.maximum(mz * PPM * 1e-6, ABS_TOL)
            for k in range(-2, 3):
                ion = fm + k * H + ch
                j = np.clip(np.searchsorted(ion, mz), 1, len(ion) - 1)
                dl, dr = np.abs(ion[j - 1] - mz), np.abs(ion[j] - mz)
                jj = np.where(dl <= dr, j - 1, j)
                hit = np.minimum(dl, dr) <= tol
                best = np.where(hit, np.maximum(best, fp[jj] * (0.7 ** abs(k))), best)
            per.append(float((best * it).sum() / it.sum()))
        vals.append((pidx, float(np.mean(per)) if per else np.nan))
    return qid, vals


def main():
    workers = int(os.environ.get("CASMI_MAX_WORKERS", 8))
    t = time.time()
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet")
    q["fold"] = q["fold"].astype(str)
    pf = pd.read_parquet(OUT / "pair_feats.parquet")
    fold_of = q.set_index("qid")["fold"]
    pf["fold"] = pf["qid"].map(fold_of)
    ev = pf[pf["fold"].isin(["2", "3"])].copy()
    learn_q = q[(q["set"] == "train") & (q["mode"] == "c2") & q["fold"].isin(["0", "1"])]
    assert not set(learn_q["qid"]) & set(ev["qid"]), "学習と評価の分子が重なる"
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    rows_of = qs.groupby("qid")["row"].apply(np.asarray)
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["ionization_mode"])
    G["store"] = Store()
    G["pos"] = (meta["ionization_mode"] == "positive").to_numpy()

    tasks = [(s, rows_of[qid]) for qid, s in zip(learn_q["qid"], learn_q["truth_smiles"])]
    tot = defaultdict(lambda: [0, 0])
    with get_context("fork").Pool(workers) as p:
        for c in p.imap_unordered(_learn, tasks, chunksize=16):
            for k, (h, n) in c.items():
                tot[k][0] += h
                tot[k][1] += n
    H_ = sum(v[0] for v in tot.values())
    N_ = sum(v[1] for v in tot.values())
    glob = H_ / N_
    bk = defaultdict(lambda: [0, 0])
    for k, (h, n) in tot.items():
        bk[k[2:]][0] += h
        bk[k[2:]][1] += n
    back = {k: (h + 5 * glob) / (n + 5) for k, (h, n) in bk.items()}
    rate = {k: (h + 5 * back[k[2:]]) / (n + 5) for k, (h, n) in tot.items()}
    top = sorted(((v[1], k, rate[k]) for k, v in tot.items()), reverse=True)[:15]
    print(f"学習 {len(tasks):,} 分子、結合 key {len(tot):,}、全体の観測率 {glob:.3f}  {time.time() - t:.0f}s", flush=True)
    G["rate"], G["back"], G["glob"] = rate, back, glob

    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["pidx", "smiles"]).set_index("pidx")
    cand = pd.read_parquet(ROOT / "data/processed/p002/cand.parquet")
    tr = cand[cand["qid"].isin(ev["qid"]) & cand["is_truth"]][["qid", "pidx"]]
    need = pd.concat([tr, ev[["qid", "pidx"]]]).drop_duplicates()
    need["smiles"] = pool.loc[need["pidx"], "smiles"].to_numpy()
    stasks = [(qid, rows_of[qid], list(zip(g["pidx"], g["smiles"]))) for qid, g in need.groupby("qid")]
    sc = {}
    with get_context("fork").Pool(workers) as p:
        for qid, vals in p.imap_unordered(_score, stasks, chunksize=4):
            for pidx, v in vals:
                sc[(qid, pidx)] = v
    assert np.nanmean([v > 0 for v in sc.values()]) > 0.3, "mfl がほぼ全ゼロ (配線を疑う)"
    tmap = tr.set_index("qid")["pidx"]
    ev["mfl_d"] = [sc[(qq, tmap[qq])] - sc[(qq, pp)] for qq, pp in zip(ev["qid"], ev["pidx"])]
    print(f"採点 {len(sc):,}  {time.time() - t:.0f}s", flush=True)

    def per(d, col):
        x = d[col + "_d"].to_numpy()
        w = np.where(np.isnan(x), 0.5, (x > 1e-9) + 0.5 * (np.abs(x) <= 1e-9))
        return pd.Series(w).groupby(d["qid"].to_numpy()).mean()

    def diff_ci(d, a_, b_):
        x = (per(d, a_) - per(d, b_)).to_numpy()
        rng = np.random.default_rng(1)
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return [round(float(x.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]

    lose = ev[ev["fp_lose"]]
    base = ["mf_mean", "mf_max", "mf_npeak"]
    sets = {"fp+mf": ["fp_ll_mean"] + base, "fp+mf+mfc": ["fp_ll_mean"] + base + ["mfc"],
            "fp+mf+mfl": ["fp_ll_mean"] + base + ["mfl"], "fp+mf+mfc+mfl": ["fp_ll_mean"] + base + ["mfc", "mfl"],
            "mf": base, "mf+mfc": base + ["mfc"], "mf+mfl": base + ["mfl"], "mf+mfc+mfl": base + ["mfc", "mfl"]}
    out = {
        "n_learn_mol": len(tasks), "n_bond_keys": len(tot), "glob_rate": glob,
        "top_keys (試行数, key, 観測率)": [[n, "|".join(map(str, k)), round(r, 3)] for n, k, r in top],
        "n_eval_mol": int(ev["qid"].nunique()), "n_eval_pairs": len(ev), "n_eval_pairs_fp_lose": len(lose),
        "win_rate_all": {c: round(float(per(ev, c).mean()), 4) for c in ["fp_ll_mean", "mf_mean", "mfc", "mfl"]},
        "win_rate_fp_lose": {c: round(float(per(lose, c).mean()), 4) for c in ["mf_mean", "mfc", "mfl"]},
        "win_diff_ci": {"mfl-mf_mean": {"all": diff_ci(ev, "mfl", "mf_mean"), "fp_lose": diff_ci(lose, "mfl", "mf_mean")},
                        "mfl-mfc": {"all": diff_ci(ev, "mfl", "mfc"), "fp_lose": diff_ci(lose, "mfl", "mfc")}},
        "pair_auc_cv_all": pair_auc(ev, sets),
        "pair_auc_cv_fp_lose": pair_auc(lose, {k: v for k, v in sets.items() if "fp" not in k}),
        "note": "学習 = fold 0-1 の c2 正解構造、評価 = p022_design の対のうち fold 2-3 (T-alt・J 不使用)",
    }
    json.dump(out, open(OUT / "learned.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
