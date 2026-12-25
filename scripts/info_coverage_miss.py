#!/usr/bin/env python3
"""検査 b (info、PROP なし): J-alt で truth_pc_v2 が「どこにも無い」(nowhere) とした分子から 60 分子を抜き、見つからない理由を分類する。

分類 (優先順):
  (1) 索引の欠け: 全体の PubChem (CID-SMILES 2026-09-27 の生ファイル) に正解の metric key が在るが、軽量索引 (pubchem_idx) に無い
      (索引の規則 = 質量 150-1250・元素・同位体・parse で落ちた)
  (3) 窓のずれ: 索引に正解の key が在るが query 窓 (spectrum の ±10 ppm) の外 (pc_in_truth_mass、または索引の同じ重原子組成の行で key 一致)
  (2) 形の違い: 正解の key は無いが、塩・電荷・プロトン化の違いだけの行が在る
      (同じ骨格で、標準 InChI から /p /q と立体の層を除いた核が一致。索引 = 最大 fragment・中和済み、生ファイル = 重原子組成で照合)
  (4) 本当に未収載: 上のどれにも当たらない (同じ骨格の別異性体が在るかは参考に記録)
出力: experiments/evidence/info-coverage-miss/{coverage_miss.json, molecules.csv}
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_coverage_miss.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import metric_key  # noqa: E402
from casmi.pubchem import PubChemIndex, heavy_formula, hform_hash, skeleton  # noqa: E402

P = ROOT / "data/processed"
RAW = ROOT / "data/external/pubchem"
OUT = ROOT / "experiments/evidence/info-coverage-miss"
N_SAMPLE = 60
# 陽性対照 (配線の検査): CONTROL=1 で J-alt の pubchem_only から 20 分子 → idx_key・raw_key が立つことを確かめる
CONTROL = os.environ.get("CONTROL") == "1"
if CONTROL:
    OUT, N_SAMPLE = OUT / "control_pubchem_only", 20
RE_H = re.compile(r"H\d*(?![a-z])")


def inchi_core(smi: str) -> str | None:
    """標準 InChI から電荷・プロトン化 (/q /p) と立体 (/b /t /m /s) の層を除いた核 (塩は最大 fragment で比べる側が揃える)。"""
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    s = Chem.MolToInchi(m)
    if not s:
        return None
    return "/".join(x for x in s.split("/") if x[:1] not in ("q", "p", "b", "t", "m", "s"))


def comps(truth: str):
    """正解 (`,` 区切り、各々 `.` で多成分もありうる) → 成分 SMILES の集合 (全体と各 fragment)。"""
    out = set()
    for s in truth.split(","):
        if s:
            out.add(s)
            out.update(x for x in s.split(".") if x)
    return out


def heavy_from_formula(f: str) -> str:
    """CID-Mass の分子式 (例 C9H18NO4+) → 重原子組成 (H と電荷を除く、元素記号順) — heavy_formula と同じ書式。"""
    f = re.sub(r"[+-]\d*$", "", f)
    c = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el in ("H", "D", "T"):
            continue
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return "".join(f"{k}{c[k]}" for k in sorted(c))


def _skel_task(args):
    smi, = args
    return skeleton(smi)


def main():
    t0 = time.time()
    from rdkit import Chem

    tp = pd.read_parquet(P / "p010/truth_pc_v2/truth_pc.parquet")
    j = tp[tp["set"] == "J-alt"]
    nw = j[j["cls"] == ("pubchem_only" if CONTROL else "nowhere")]
    assert len(nw) > N_SAMPLE, f"nowhere の分子が少ない {len(nw)}"
    rng = np.random.default_rng(0)
    s = nw.loc[sorted(rng.choice(nw.index, N_SAMPLE, replace=False))].copy()
    mol_info = {}
    for u, truth, keys in zip(s["qid"], s["truth_smiles"], s["truth_keys"]):
        cs = comps(truth)
        hf, sk, core = set(), set(), set()
        for c in cs:
            m = Chem.MolFromSmiles(c)
            if m is None:
                continue
            hf.add(heavy_formula(m))
            x = skeleton(c)
            if x:
                sk.add(x)
            y = inchi_core(c)
            if y:
                core.add(y)
        mol_info[u] = {"keys": set(keys), "hf": hf, "sk": sk, "core": core}
        assert keys, f"正解 key が無い {u}"
    # ---- 索引: 同じ重原子組成の行 (質量に関係なく全体から)
    ix = PubChemIndex()
    hf_all = sorted({h for v in mol_info.values() for h in v["hf"]})
    hh = {hform_hash(h): h for h in hf_all}
    hform = np.asarray(ix.hform)
    rows = np.flatnonzero(np.isin(hform, np.array(list(hh), dtype=hform.dtype)))
    print(f"索引: 同じ重原子組成の行 {len(rows):,} ({time.time() - t0:.0f}s)", flush=True)
    rsmi = ix.smiles(rows)
    rhf = [hh[int(x)] for x in hform[rows]]
    nw_ = int(os.environ.get("CASMI_MAX_WORKERS", 16))
    with get_context("spawn").Pool(nw_) as p:
        rsk = p.map(_skel_task, [(x,) for x in rsmi], chunksize=512)
    idx_by_hf = {}
    for r, sm, h, k in zip(rows, rsmi, rhf, rsk):
        idx_by_hf.setdefault(h, []).append((int(r), sm, k))
    print(f"索引の骨格 {time.time() - t0:.0f}s", flush=True)
    # ---- 生ファイル: CID-Mass で重原子組成が一致する CID → CID-SMILES
    want = set(hf_all)
    cid_hf = {}
    with gzip.open(RAW / "CID-Mass.gz", "rt") as f:
        for line in f:
            a = line.split("\t", 2)
            hfx = heavy_from_formula(a[1])
            if hfx in want:
                cid_hf[int(a[0])] = hfx
    print(f"生 CID-Mass: 一致 CID {len(cid_hf):,} ({time.time() - t0:.0f}s)", flush=True)
    raw = {}
    with gzip.open(RAW / "CID-SMILES.gz", "rt") as f:
        for line in f:
            a = line.rstrip("\n").split("\t")
            c = int(a[0])
            if c in cid_hf:
                raw[c] = a[1]
    print(f"生 CID-SMILES: 取得 {len(raw):,} ({time.time() - t0:.0f}s)", flush=True)
    rc = list(raw)
    with get_context("spawn").Pool(nw_) as p:
        rk = p.map(_skel_task, [(raw[c],) for c in rc], chunksize=512)
    raw_by_hf = {}
    for c, k in zip(rc, rk):
        raw_by_hf.setdefault(cid_hf[c], []).append((c, raw[c], k))
    # ---- 分類
    recs = []
    for _, r in s.iterrows():
        u = r["qid"]
        v = mol_info[u]
        idx_hits = [x for h in v["hf"] for x in idx_by_hf.get(h, []) if x[2] in v["sk"]]
        raw_hits = [x for h in v["hf"] for x in raw_by_hf.get(h, []) if x[2] in v["sk"]]
        idx_key = any(metric_key(sm) in v["keys"] for _, sm, _ in idx_hits)
        raw_key = any(metric_key(sm) in v["keys"] for _, sm, _ in raw_hits)
        idx_core = any(inchi_core(sm) in v["core"] for _, sm, _ in idx_hits)
        raw_core_cids = [c for c, sm, _ in raw_hits
                         if inchi_core(sm) in v["core"] or any(inchi_core(x) in v["core"] for x in sm.split("."))]
        if r["pc_in_truth_mass"] or idx_key:
            cls = "3_window"
        elif raw_key:
            cls = "1_index_gap"
        elif idx_core or raw_core_cids:
            cls = "2_form"
        else:
            cls = "4_absent"
        recs.append({"qid": u, "truth_smiles": r["truth_smiles"], "r7_reason": r["r7_reason"],
                     "pc_in_truth_mass": bool(r["pc_in_truth_mass"]), "cls": cls,
                     "n_same_skeleton_index": len(idx_hits), "n_same_skeleton_raw": len(raw_hits),
                     "idx_key": idx_key, "raw_key": raw_key, "idx_core": idx_core, "raw_core_cids": raw_core_cids[:5],
                     "query_lib": r["query_lib"], "multi_component": "." in r["truth_smiles"],
                     "charged": any(ch in r["truth_smiles"] for ch in ("+]", "-]"))})
    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "molecules.csv", index=False)
    n = len(df)
    frac = df["cls"].value_counts().reindex(["1_index_gap", "2_form", "3_window", "4_absent"], fill_value=0)

    def wilson(k, n, z=1.96):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return [round(c - h, 3), round(c + h, 3)]

    fix = int(frac[["1_index_gap", "2_form", "3_window"]].sum())
    nowhere_frac = float((j["cls"] == "nowhere").mean())
    res = {"panel": "J-alt", "n_panel": len(j), "nowhere_frac": round(nowhere_frac, 4), "n_sample": n, "seed": 0,
           "counts": frac.to_dict(), "frac": {k: round(v / n, 3) for k, v in frac.items()},
           "frac_ci95": {k: wilson(v, n) for k, v in frac.items()},
           "fixable_123": fix, "fixable_frac": round(fix / n, 3), "fixable_ci95": wilson(fix, n),
           "coverage_gain_pt": round(100 * nowhere_frac * fix / n, 2),
           "coverage_gain_pt_ci95": [round(100 * nowhere_frac * x, 2) for x in wilson(fix, n)],
           "near_isomer_in_index_among_absent": int(((df["cls"] == "4_absent") & (df["n_same_skeleton_index"] > 0)).sum()),
           "multi_component": int(df["multi_component"].sum()), "charged_truth": int(df["charged"].sum()),
           "r7_dropped": df["r7_reason"].value_counts().to_dict(),
           "pubchem_source": "CID-SMILES / CID-Mass 2026-09-27 (data/external/pubchem)", "seconds": round(time.time() - t0)}
    if CONTROL:
        res["control"] = {"idx_key": int(df["idx_key"].sum()), "raw_key": int(df["raw_key"].sum()), "n": n}
        # 索引の照合 (分類 2・3 の検出器) は全分子で立つこと。生ファイルの照合は CID-Mass の式が塩の対イオン込みなので塩の登録を取りこぼす
        # (分類 1 の検出器の死角 — 塩は索引が最大 fragment で拾うので、分類 1 に入るのは「索引の規則で落ちた塩」だけ)
        res["control"]["raw_miss_qids"] = df.loc[~df["raw_key"], "qid"].tolist()
        assert df["idx_key"].all(), f"陽性対照で索引の key が見つからない分子あり {res['control']}"
    json.dump(res, open(OUT / "coverage_miss.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
