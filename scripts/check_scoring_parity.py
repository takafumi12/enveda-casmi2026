#!/usr/bin/env python3
"""G1: 採点ハーネス (casmi.scoring) と公式 metric (reference/metric/metric.py) の end-to-end 突合。

全 panel (`--version` の split) の分子に合成予測を作り、panel ごとに 公式 score と ハーネス mrr25 の差 = 0 を検査する。
合成ケース (review B5 i-viii): 正解 rank r / 全誤答 / tautomer 変種 / stereo 付き正解 / random 表記 /
parse 不能 guess 混入 / ちょうど 25 個 / 欠落 id / 未知 id。`,` 区切り複数正解は case と独立に 15% の分子へ付け、
その半数は 2 つ目の正解の方を当てる (review IR4)。
提出全体の reject (26 個以上・重複 id・NaN・空・候補 0) は双方が例外になることを検査する。
加えて各 panel から 300 分子を 1 分子 solution で公式に通し、分子単位 rr も一致させる。

--inject: 採点ハーネスに既知の故障 (FAULTS) を入れ、どの故障でも公式との差が出ることを確かめる (review IB2)。

使い方: .venv/bin/python scripts/check_scoring_parity.py --version split_v2 --inject --out experiments/evidence/<id>/
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import importlib.util
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rdkit import Chem  # noqa: E402
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

import casmi.scoring as sc  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.scoring import SubmissionError, molecule_ranks, reciprocal_ranks, summarize  # noqa: E402

_spec = importlib.util.spec_from_file_location("official_metric", ROOT / "reference/metric/metric.py")
official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official)

CASES = ["correct", "all_wrong", "tautomer", "stereo", "random_smiles", "unparseable_mix",
         "exact25", "missing_id", "correct", "tautomer"]


def tautomer_variant(smi: str, rng: np.random.Generator) -> str | None:
    """truth と別表記の tautomer (列挙の中から canonical 以外を 1 つ)。無ければ None。"""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumHeavyAtoms() > 60:
        return None
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(50)
    can = Chem.MolToSmiles(mol)
    alts = sorted({Chem.MolToSmiles(t) for t in te.Enumerate(mol)} - {can})
    return alts[int(rng.integers(len(alts)))] if alts else None


def stereo_variant(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    opts = StereoEnumerationOptions(onlyUnassigned=True, maxIsomers=4, unique=True, rand=7)
    for iso in EnumerateStereoisomers(mol, options=opts):
        s = Chem.MolToSmiles(iso)
        if any(c in s for c in "@/\\"):
            return s
    return None


def random_smiles(smi: str, rng: np.random.Generator) -> str:
    mol = Chem.MolFromSmiles(smi)
    for _ in range(5):
        s = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
        if s != smi:
            return s
    return smi


def build_one(args):
    """1 分子分の (提出 guess 列 or None=欠落, case 名, solution smiles)。"""
    mid, truth, decoys, case, seed, multi, alt_hit = args
    rng = np.random.default_rng(seed)
    t0 = truth.split(",")[0]
    dec = list(decoys)
    sol = truth
    if multi and dec:                       # 別構造をもう 1 つ正解に足す (公式の `,` 区切り)
        sol, alt = f"{truth},{dec[-1]}", dec[-1]
        dec = dec[:-1]
    r = int(rng.integers(1, 26))
    if case == "missing_id":
        return mid, None, case, sol
    if case == "all_wrong":
        return mid, dec[:25] or ["CCCCCCCCCCCCCCCC"], case, sol
    hit = {"correct": t0, "random_smiles": random_smiles(t0, rng), "exact25": t0,
           "unparseable_mix": t0}.get(case)
    if case == "tautomer":
        hit = tautomer_variant(t0, rng)
    elif case == "stereo":
        hit = stereo_variant(t0)
    if hit is None:                        # 変種が作れない分子は correct に落とし、case 名で数える
        case, hit = case + "->correct", t0
    if multi and alt_hit and dec is not None and sol != truth:
        case, hit = case + "+alt_truth", alt   # 2 つ目の正解に当てる
    if case.startswith("exact25"):
        r = 25
    g = dec[: r - 1]
    if case.startswith("unparseable_mix"):
        g = (["C1CC(", "not_a_smiles"] + g)[: max(r - 1, 0)]
    g = g + [hit] + dec[r - 1: r - 1 + (25 - r)]
    g = g[:25]
    if case.startswith("exact25"):
        g = (g + ["C" * (i + 2) for i in range(25)])[:25]
        g[24] = hit
    return mid, g, case, sol


def _raw_ik14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def _first_truth_only(solution):
    return {m: {k} for m, s in zip(solution["molecule_id"], solution["smiles"])
            for k in [sc.official_key(str(s).split(",")[0])] if k}


_orig_parse = sc.parse_submission


def _drop_unparseable(sub, max_rank=25):
    return {m: [g for g in gs if Chem.MolFromSmiles(g) is not None] for m, gs in _orig_parse(sub, max_rank).items()}


# 名前: (差し替える casmi.scoring の属性, 故障版)。どれも「それらしい数字」を返す型の故障
FAULTS = {
    "no_tautomer_key": ("official_key", _raw_ik14),
    "strip_stereo_on_guess": ("official_key", metric_key),
    "first_truth_only": ("truth_keys", _first_truth_only),
    "drop_unparseable_before_rank": ("parse_submission", _drop_unparseable),
}


def faulty_score(name, sub, sol):
    attr, fn = FAULTS[name]
    orig = getattr(sc, attr)
    setattr(sc, attr, fn)
    try:
        return summarize(sc.molecule_ranks(sub, sol), ci=False)["mrr25"]
    finally:
        setattr(sc, attr, orig)


def faulty_denominator(sub, sol):
    """分母を提出に在る分子だけにする故障 (欠落 id を 0 点にしない)。"""
    ranks = molecule_ranks(sub, sol)
    return summarize(ranks[ranks.index.isin(sub["molecule_id"])], ci=False)["mrr25"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per_mol_n", type=int, default=300)
    ap.add_argument("--inject", action="store_true")
    a = ap.parse_args()
    split = ROOT / "data/processed/splits" / a.version
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    pan = pd.read_parquet(split / "panels.parquet")
    dec = pd.read_parquet(split / "tiso_decoys.parquet")
    assert len(pan) > 0 and len(dec) > 0
    dec_by = dec.groupby("molecule_id")["decoy_smiles"].apply(list).to_dict()
    pool_smiles = np.sort(pan["truth_smiles"].str.split(",").str[0].unique())

    report = {"version": a.version, "panels": {}, "rejects": {}, "case_counts": {}}
    store = {}
    all_ok = True
    for name, p in pan.groupby("panel", sort=True):
        jobs = []
        for i, (mid, truth) in enumerate(zip(p["molecule_id"], p["truth_smiles"])):
            d = dec_by.get(mid) or []
            extra = [s for s in rng.choice(pool_smiles, 30, replace=False) if s not in truth.split(",")]
            d = (d + extra)[:30]
            multi = bool(rng.random() < 0.15)
            jobs.append((mid, truth, d, CASES[i % len(CASES)], int(rng.integers(1 << 31)), multi,
                         bool(rng.random() < 0.5)))
        with Pool(a.workers) as pool:
            built = pool.map(build_one, jobs, chunksize=32)
        sol = pd.DataFrame({"molecule_id": [b[0] for b in built], "smiles": [b[3] for b in built],
                            "Usage": "Public"})
        sub = pd.DataFrame([(b[0], ";".join(b[1])) for b in built if b[1] is not None],
                           columns=["molecule_id", "smiles"])
        sub = pd.concat([sub, pd.DataFrame({"molecule_id": [f"unknown_{i}" for i in range(5)],
                                            "smiles": ["CCO"] * 5})], ignore_index=True)
        ranks = molecule_ranks(sub, sol)
        ours = summarize(ranks, ci=False)["mrr25"]
        off = official.score(sol.copy(), sub.copy(), "molecule_id")
        store[name] = (sub, sol, off)
        # 分子単位: 一部を 1 分子 solution で公式に通す (提出は当該分子の行 + 未知 id 行だけに絞る)
        idx = rng.choice(len(sol), size=min(a.per_mol_n, len(sol)), replace=False)
        rr = pd.Series(reciprocal_ranks(ranks), index=ranks.index)
        mism = []
        for j in idx:
            s1 = sol.iloc[[j]]
            sub1 = sub[sub["molecule_id"].isin([s1["molecule_id"].iloc[0], "unknown_0"])]
            o1 = official.score(s1.copy(), sub1.copy(), "molecule_id")
            if o1 != rr[s1["molecule_id"].iloc[0]]:
                mism.append(s1["molecule_id"].iloc[0])
        cc = Counter(b[2] for b in built)
        n_multi = int(sol["smiles"].str.contains(",").sum())
        n_alt_hit = sum(1 for b in built if b[2].endswith("+alt_truth"))
        ok = (ours == off) and not mism
        all_ok &= ok
        report["panels"][name] = {"n_mol": len(sol), "official": off, "harness": ours, "diff": ours - off,
                                  "per_mol_checked": len(idx), "per_mol_mismatch": len(mism),
                                  "mismatch_examples": mism[:5], "pass": ok, "n_multi_truth": n_multi,
                                  "n_alt_truth_hit": n_alt_hit,
                                  "hit1": float((ranks == 1).mean()), "hit25": float((ranks > 0).mean())}
        report["case_counts"][name] = dict(cc)
        print(name, report["panels"][name], flush=True)

    # 提出全体の reject: 双方が例外
    sol = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO", "c1ccccc1"]})
    bad = {
        "26_guesses": pd.DataFrame({"molecule_id": ["a", "b"], "smiles": [";".join(["CCO"] * 26), "C"]}),
        "dup_id": pd.DataFrame({"molecule_id": ["a", "a"], "smiles": ["CCO", "CCO"]}),
        "nan": pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO", None]}),
        "empty": pd.DataFrame({"molecule_id": [], "smiles": []}),
        "no_guess": pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO", " ; "]}),
        "missing_col": pd.DataFrame({"molecule_id": ["a"], "smi": ["CCO"]}),
    }
    for k, sub in bad.items():
        o = h = False
        try:
            official.score(sol.copy(), sub.copy(), "molecule_id")
        except official.ParticipantVisibleError:
            o = True
        try:
            molecule_ranks(sub, sol)
        except SubmissionError:
            h = True
        report["rejects"][k] = {"official_raises": o, "harness_raises": h, "pass": o and h}
        all_ok &= o and h
    report["all_pass"] = bool(all_ok)
    (out / "g1_parity.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("G1", "PASS" if all_ok else "FAIL", json.dumps(report["rejects"], ensure_ascii=False))

    if a.inject:
        inj = {}
        for fname in list(FAULTS) + ["denominator_submitted_only"]:
            per = {}
            for name, (sub, sol, off) in store.items():
                f = faulty_denominator(sub, sol) if fname == "denominator_submitted_only" else faulty_score(fname, sub, sol)
                per[name] = {"official": off, "faulty": f, "diff": f - off}
            inj[fname] = {"panels": per, "detected": any(v["diff"] != 0 for v in per.values())}
            print("inject", fname, inj[fname]["detected"], {k: round(v["diff"], 5) for k, v in per.items()}, flush=True)
        inj["all_detected"] = all(v["detected"] for v in inj.values())
        (out / "g1_fault_injection.json").write_text(json.dumps(inj, ensure_ascii=False, indent=1))
        print("故障注入:", "全て検出" if inj["all_detected"] else "未検出あり")
        all_ok &= inj["all_detected"]
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
