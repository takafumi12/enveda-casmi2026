#!/usr/bin/env python3
"""PROP-016: 提出 NB 用の casmi.pubchem_cands.pubchem_list が、panel で使った PubChem の候補表 (scripts/p010_pubchem_cands.py の
出力、K1 = 2,000) の上位 n 本と同じ key・同じ順になるかを、J の分子の抜き取りで照合する (配線の parity)。

  CASMI_P002_DIR=data/processed/p008/own .venv/bin/python scripts/p016_parity.py --n-mol 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p010_pubchem_cands import a_prime_keys  # noqa: E402

from casmi.pool import neutral_mass  # noqa: E402
from casmi.pubchem import PubChemIndex  # noqa: E402
from casmi.pubchem_cands import pubchem_list  # noqa: E402

P = ROOT / "data/processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mol", type=int, default=60)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    D = P / "p008/own"
    q = pd.read_parquet(D / "queries.parquet").set_index("qid")
    rng = np.random.default_rng(0)
    ids = sorted(rng.choice(q.index[q["set"].isin(["J-alt", "J-np"])], a.n_mol, replace=False))
    q = q.loc[ids]
    ak = a_prime_keys(q)
    qs = pd.read_parquet(D / "query_spectra.parquet")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    meta = pd.read_parquet(P / "train_meta.parquet", columns=["row", "precursor_mz", "adduct"])
    m_of = pd.Series(neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"]), index=meta["row"])
    lrows = np.load(D / "fpnet_logit_rows.npy")
    lpos = pd.Series(np.arange(len(lrows)), index=lrows)
    LA = [np.load(D / f"fpnet_h{h}_logits.npy", mmap_mode="r") for h in (0, 1)]
    LP = [np.load(D / f"logits_h{h}.npy", mmap_mode="r") for h in (0, 1)]
    bits = np.load(P / "p008/public/coco/fp_bits.npy")
    ix = PubChemIndex()
    ref = pd.read_parquet(P / "p010/pc/t0_k1x2000_fix.parquet", columns=["qid", "key", "r2"])
    ref = ref[ref["qid"].isin(ids)].sort_values(["qid", "r2"]).groupby("qid")["key"].apply(lambda x: list(x)[:a.n]).to_dict()
    bad, n_ok = [], 0
    for u in ids:
        p = pos[u]
        rows = qs["row"].to_numpy()[p]
        pa = lpos.reindex(rows).to_numpy().astype(np.int64)
        la = (LA[0][pa].astype(np.float32) + LA[1][pa].astype(np.float32)) / 2
        lp = (LP[0][p].astype(np.float32) + LP[1][p].astype(np.float32)) / 2
        got, _ = pubchem_list(ix, m_of.reindex(rows).to_numpy(), la, lp, ak.get(u, {}), bits, k1=2000, n=a.n)
        gk = [k for _, k in got]
        if gk == ref.get(u, []):
            n_ok += 1
        else:
            bad.append({"qid": u, "got": gk, "ref": ref.get(u, [])})
    res = {"n_mol": len(ids), "match": n_ok, "mismatch": len(bad), "examples": bad[:5]}
    print(json.dumps(res, ensure_ascii=False))
    out = ROOT / "experiments/evidence/p016-nb"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "parity_pubchem_list.json", "w"), ensure_ascii=False, indent=1)
    assert not bad, "提出用の関数と panel の候補表が一致しない"


if __name__ == "__main__":
    main()
