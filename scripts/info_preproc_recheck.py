#!/usr/bin/env python3
"""info 調査 (ledger info-preproc-window) の検算: E180 の「PubChem 窓外」91 分子を、骨格の前選別なしで数え直す。

背景: `casmi.pubchem.skeleton` は stereo の印 (@) を持つ入力と stereo を除いた入力で別の文字列を返すことがある
(chirality tag が canonical の順位付けに残り、同じグラフを別の順で書く)。PubChem 索引の SMILES は stereo 除去済みなので、
stereo つきの正解は骨格の前選別で落ち、key の照合まで行かない → pc_reach (PROP-028) の窓外に誤って数えられる。
ここでは窓 (正解の中性質量 ±10 ppm と本線の target ±10 ppm) の中で重原子組成 (hform) が一致する全行に metric key を計算する。
出力: data/processed/info-preproc/e180_out91_recheck.parquet
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_preproc_recheck.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import info_preproc_window as W  # noqa: E402
import p006_truth_pc as T  # noqa: E402
from casmi.metric import metric_key, strip_stereo_smiles  # noqa: E402
from casmi.pubchem import heavy_formula, hform_hash, skeleton  # noqa: E402

G = W.G


def own_nofilter(rows, keys, hf):
    ix = G["ix"]
    cand = rows[np.isin(np.asarray(ix.hform[rows]), list(hf))]
    for r, s in zip(cand, ix.smiles(cand)):
        if metric_key(s) in keys:
            return True, len(cand)
    return False, len(cand)


def pct_nofilter(rows, keys, hf):
    from rdkit import Chem
    off, buf = G["po"], G["pb"]
    n = 0
    for r in rows:
        s = bytes(buf[off[r]:off[r + 1]]).decode()
        mol = Chem.MolFromSmiles(s)
        if mol is None or hform_hash(heavy_formula(mol)) not in hf:
            continue
        n += 1
        if metric_key(s) in keys:
            return True, n
    return False, n


def work(task):
    mid, smi, target = task
    keys, hf, ms, _ = T.truth_info(smi)
    out = dict(molecule_id=mid, skel_stereo_sensitive=skeleton(smi) != skeleton(strip_stereo_smiles(smi)))
    w = G["ix"].window(np.array(sorted(ms)))
    out["own_truthwin_nofilter"], out["own_truthwin_n_hform"] = own_nofilter(w, keys, hf)
    if target is not None and np.isfinite(target):
        w2 = G["ix"].window(np.array([target]))
        out["own_targetwin_nofilter"], _ = own_nofilter(w2, keys, hf)
        out["pct_targetwin_nofilter"], out["pct_targetwin_n_hform"] = pct_nofilter(W.pct_rows([target]), keys, hf)
    # 骨格の前選別を stereo 除去後の正解でやり直した版 (修正案の検算)
    sk2 = {skeleton(strip_stereo_smiles(x)) for x in smi.split(",") if x} - {None}
    h, _ = T.member(w, keys, hf, sk2)
    out["own_truthwin_skel_stripped"] = h >= 0
    return out


def main():
    t0 = time.time()
    m = pd.read_parquet(W.OUT_D / "e180_window_per_mol.parquet")
    o = m[~m.in_window]
    assert len(o) == 91
    tasks = [(r.molecule_id, r.smiles, r.target if r.in_panel else None) for r in o.itertuples()]
    with ProcessPoolExecutor(W.W, initializer=W.init) as ex:
        res = pd.DataFrame(list(ex.map(work, tasks, chunksize=1)))
    assert len(res) == 91
    res.to_parquet(W.OUT_D / "e180_out91_recheck.parquet")
    print(res.drop(columns="molecule_id").describe(include="all").T.to_string())
    print(f"[recheck done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
