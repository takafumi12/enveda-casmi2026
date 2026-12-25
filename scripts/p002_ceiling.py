#!/usr/bin/env python3
"""PROP-002 §2.1 #0 天井表 (ranker 無し)。

panel 別に: recall_c (pool 内に正解) / 窓外率 (±10 ppm、分子内 spectrum の窓の和集合) / 窓内候補数の分布 /
cap で落ちる率 (窓内を |Δppm| 昇順に並べたときの正解の位置) / 同式率の帰無 (窓内の誤答のうち正解と同じ分子式の割合) /
自然被覆 (J を強制挿入しない pool = 学習 fold ∪ COCONUT に正解があるか) / PubChem (公開 pubchem-tier、診断専用) の membership と窓内件数。

pool は §2.2: J 系 panel = 学習 fold (0-4) ∪ COCONUT ∪ 当該 panel の J 構造、T-iso = 学習 fold ∪ COCONUT。

使い方:
  .venv/bin/python scripts/p002_ceiling.py --coconut data/processed/candidate_db/coconut_2026-10.parquet \
      --pubchem data/external/pubchem-tier --out experiments/evidence/p002-ceiling/
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import bootstrap_ci, metric_key, standardize_candidate  # noqa: E402
from casmi.pool import (SPLIT_DIR, WINDOW_PPM, MassIndex, load_split, merge_pools,  # noqa: E402
                        neutral_equiv_mass, panel_queries, structures_from_groups,
                        train_structures,
                        truth_keyset)

CAPS = (25, 80, 200, 500)
PANELS = ["J-np", "J-e180", "J-alt", "J-c1", "T-iso"]


# ---------------- PubChem (診断専用) ----------------
_PC = {}


def _pc_init(d):
    _PC["mass"] = np.load(f"{d}/pc_mass.npy", mmap_mode="r")
    _PC["off"] = np.load(f"{d}/pc_off.npy", mmap_mode="r")
    _PC["smi"] = np.load(f"{d}/pc_smiles.npy", mmap_mode="r")


def _pc_member(args):
    """正解の質量 ±ppm の PubChem 行に、正解と同じ構造があるか。

    照合は「InChIKey 第 1 block (tautomer 正規化なし)」— 全行に metric_key (tautomer canonical) を掛けると
    同式異性体が数千ある窓で 1 分子数十秒かかるため。正解側も同じ規則 (標準化 → stereo 除去 → InChIKey14) の値と、
    metric_key と同一の値の両方を許す。tautomer 違いの表記だけが一致する行は取りこぼす (membership は下限側)。
    """
    from rdkit import Chem

    tik_set, tmass, ppm = args
    m, off, smi = _PC["mass"], _PC["off"], _PC["smi"]
    lo = int(np.searchsorted(m, tmass * (1 - ppm * 1e-6), "left"))
    hi = int(np.searchsorted(m, tmass * (1 + ppm * 1e-6), "right"))
    for i in range(lo, hi):
        mol = Chem.MolFromSmiles(bytes(smi[off[i]:off[i + 1]]).decode())
        if mol is None:
            continue
        if Chem.MolToInchiKey(mol)[:14] in tik_set:
            return True, hi - lo
    return False, hi - lo


def _plain_ik14(smiles: str) -> str | None:
    from rdkit import Chem

    from casmi.metric import strip_stereo_smiles

    st = standardize_candidate(smiles)
    ss = strip_stereo_smiles(st) if st else None
    mol = Chem.MolFromSmiles(ss) if ss else None
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def pubchem_window_count(mass_arr, qmasses, ppm):
    """分子内 spectrum の窓の和集合に入る PubChem 行数 (区間の和集合で数える)。"""
    lo = np.searchsorted(mass_arr, qmasses * (1 - ppm * 1e-6), "left")
    hi = np.searchsorted(mass_arr, qmasses * (1 + ppm * 1e-6), "right")
    iv = sorted(zip(lo.tolist(), hi.tolist()))
    n, cur_lo, cur_hi = 0, None, None
    for a, b in iv:
        if cur_hi is None or a > cur_hi:
            if cur_hi is not None:
                n += cur_hi - cur_lo
            cur_lo, cur_hi = a, b
        else:
            cur_hi = max(cur_hi, b)
    if cur_hi is not None:
        n += cur_hi - cur_lo
    return n


# ---------------- 本体 ----------------
def molecule_table(panel: str, pool: pd.DataFrame, q: pd.DataFrame, truth: pd.DataFrame,
                   natural_keys: set, train_keys: set, coco_keys: set) -> pd.DataFrame:
    idx = MassIndex(pool)
    key_arr = pool["key"].to_numpy()
    form_arr = pool["formula"].to_numpy()
    key_pos = {k: i for i, k in enumerate(key_arr)}
    out = []
    for mid, g in q.groupby("molecule_id", sort=True):
        t = truth.loc[mid]
        qm = g["neutral_mass"].to_numpy(float)
        w = idx.window(qm)
        tks = t["truth_keys"]
        tps = np.array(sorted(key_pos[k] for k in tks if k in key_pos), np.int64)
        in_pool = len(tps) > 0
        hit = np.isin(w, tps)
        in_win = bool(hit.any())
        others = w[~hit]
        n_sf = int((form_arr[others] == t["truth_formula"]).sum()) if len(others) else 0
        # |Δppm| 昇順 (分子内 spectrum の最小値) での正解の位置 (cap で落ちるか)
        cap_rank = np.nan
        if in_win:
            dm = np.abs(idx.mass[w][:, None] - qm[None, :]) / qm[None, :] * 1e6
            d = dm.min(1)
            cap_rank = int((d < d[hit].min()).sum() + 1)
        tmass = t["truth_mass"]
        out.append({
            "molecule_id": mid, "panel": panel, "n_spectra": len(g), "truth_key": t["truth_key"],
            "in_pool": in_pool, "in_window": in_win, "n_window": int(len(w)),
            "n_others": int(len(others)), "n_same_formula_others": n_sf,
            "null_same_formula": n_sf / len(others) if len(others) else np.nan,
            "cap_rank": cap_rank,
            "truth_ppm_min": float(np.min(np.abs(qm - tmass) / tmass * 1e6)),
            "in_natural": bool(tks & natural_keys), "in_train_folds": bool(tks & train_keys),
            "in_coconut": bool(tks & coco_keys),
            "truth_mass": tmass, "truth_formula": t["truth_formula"], "truth_smiles": t["truth_smiles"],
        })
    return pd.DataFrame(out)


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    nul = df["null_same_formula"].dropna().to_numpy()
    s = {
        "n_mol": n,
        "recall_c": float(df["in_pool"].mean()),
        "recall_window": float(df["in_window"].mean()),
        "out_of_window_given_pool": float((df["in_pool"] & ~df["in_window"]).sum() / max(df["in_pool"].sum(), 1)),
        "n_window": {k: float(v) for k, v in df["n_window"].describe(percentiles=[.1, .5, .9, .99]).items()},
        "frac_window_le25": float((df["n_window"] <= 25).mean()),
        "cap_loss": {str(c): float((df["cap_rank"] > c).sum() / max(df["in_window"].sum(), 1)) for c in CAPS},
        "null_same_formula_mean": float(nul.mean()) if len(nul) else float("nan"),
        "null_same_formula_ci": list(bootstrap_ci(nul)) if len(nul) else None,
        "n_mol_for_null": int(len(nul)),
        "natural_recall": float(df["in_natural"].mean()),
        "natural_in_train_folds": float(df["in_train_folds"].mean()),
        "natural_in_coconut": float(df["in_coconut"].mean()),
        "truth_ppm_min_p99": float(df["truth_ppm_min"].quantile(.99)),
    }
    if "in_pubchem" in df:
        nat_out = ~df["in_natural"]
        s["pubchem_member"] = float(df["in_pubchem"].mean())
        s["pubchem_member_given_natural_out"] = float(df.loc[nat_out, "in_pubchem"].mean()) if nat_out.any() else None
        s["n_natural_out"] = int(nat_out.sum())
        s["pubchem_window"] = {k: float(v) for k, v in df["pc_window"].describe(percentiles=[.1, .5, .9]).items()}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coconut", default=None, help="build_coconut.py の parquet (無ければ train のみ)")
    ap.add_argument("--pubchem", default=None, help="pubchem-tier dir (診断専用)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 64)))
    ap.add_argument("--pubchem-cache", default=str(ROOT / "data/processed/p002/pubchem_membership.parquet"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g, _, _ = load_split()
    panels = pd.read_parquet(SPLIT_DIR / "panels.parquet")
    q = panel_queries()
    tr = train_structures()
    print(f"LOADED 学習 fold 構造 {len(tr):,} / panel spectrum {len(q):,}", flush=True)
    parts = [tr]
    coco = None
    if a.coconut:
        coco = pd.read_parquet(a.coconut)
        assert len(coco) > 100_000, f"COCONUT が小さすぎる: {len(coco)}"
        parts.append(coco[["key", "smiles", "formula", "mass"]].assign(group_id=-1))
        print(f"LOADED COCONUT {len(coco):,}", flush=True)
    natural = merge_pools(*parts)
    train_keys = set(tr["key"])
    coco_keys = set(coco["key"]) if coco is not None else set()
    natural_keys = set(natural["key"])

    # 正解: truth_smiles の metric_key (solution と同じ扱い)、式・質量は groups の行から
    gg = g.drop_duplicates("group_id").set_index("group_id")
    truth_all = panels[["molecule_id", "panel", "group_id", "truth_smiles"]].copy()
    truth_all["truth_keys"] = [truth_keyset(s) for s in truth_all["truth_smiles"]]
    truth_all["truth_key"] = [sorted(k)[0] for k in truth_all["truth_keys"]]  # 表示・PubChem 照合用の代表
    truth_all["truth_formula"] = truth_all["group_id"].map(gg["formula_rdkit"])
    truth_all["truth_mass"] = truth_all["group_id"].map(
        pd.Series(neutral_equiv_mass(gg["mono_mass"], gg["net_charge"]), index=gg.index))

    tabs, summ = [], {}
    for panel in PANELS:
        truth = truth_all[truth_all["panel"] == panel].set_index("molecule_id")
        pq = q[q["molecule_id"].isin(truth.index)]
        if panel.startswith("J-"):
            jg = g[g["group_id"].isin(panels.loc[panels["panel"] == panel, "group_id"])]
            pool = merge_pools(natural, structures_from_groups(jg))
        else:
            pool = natural
        df = molecule_table(panel, pool, pq, truth, natural_keys, train_keys, coco_keys)
        assert len(df) == (panels["panel"] == panel).sum()
        print(panel, f"pool={len(pool):,}", flush=True)
        tabs.append(df)
    mol = pd.concat(tabs, ignore_index=True)

    if a.pubchem:
        pc_mass = np.load(f"{a.pubchem}/pc_mass.npy", mmap_mode="r")
        qq = q.groupby("molecule_id")["neutral_mass"].apply(np.asarray)
        mol["pc_window"] = [pubchem_window_count(pc_mass, qq[m], WINDOW_PPM) for m in mol["molecule_id"]]
        cache = Path(a.pubchem_cache)
        uniq = mol.drop_duplicates("truth_key")[["truth_key", "truth_mass", "truth_smiles"]]
        if cache.exists():
            cm = pd.read_parquet(cache)
            mem = dict(zip(cm["truth_key"], cm["in_pubchem"]))
            assert set(uniq["truth_key"]) <= set(mem), "PubChem membership cache が不足"
            print(f"PubChem membership は cache {cache} から", flush=True)
        else:
            args = []
            for k, m_, ts in uniq.itertuples(index=False):
                iks = {x for x in (_plain_ik14(t) for t in ts.split(",")) if x} | {k}
                args.append((iks, m_, WINDOW_PPM))
            with get_context("spawn").Pool(a.workers, initializer=_pc_init, initargs=(a.pubchem,)) as p:
                res = p.map(_pc_member, args, chunksize=4)
            mem = dict(zip(uniq["truth_key"], [r[0] for r in res]))
            cache.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"truth_key": uniq["truth_key"].to_numpy(), "in_pubchem": [r[0] for r in res],
                          "pc_truth_window": [r[1] for r in res]}).to_parquet(cache, index=False)
        mol["in_pubchem"] = mol["truth_key"].map(mem)
        print("PubChem membership 済", flush=True)

    for panel in PANELS:
        summ[panel] = summarize(mol[mol["panel"] == panel])
    mol.to_parquet(out / "ceiling_molecules.parquet", index=False)
    meta = {"split_sha": json.load(open(SPLIT_DIR / "meta.json"))["split_sha"], "window_ppm": WINDOW_PPM,
            "n_train_structures": len(tr), "n_coconut": 0 if coco is None else len(coco),
            "n_natural_pool": len(natural), "pubchem": bool(a.pubchem)}
    json.dump({"meta": meta, "panels": summ}, open(out / "ceiling.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
