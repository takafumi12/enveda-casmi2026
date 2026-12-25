#!/usr/bin/env python3
"""PROP-010 §6.2: 骨格の前選別つきの歩行が「key を全部計算した歩行」と同じ結果か、全件で照合する。

前選別で key を見ずに採った行だけが違いうる (key を計算した行の採否は全計算版と同じ)。全計算版との違いは
  (a) 採った行の key がリスト内の他の行の key と同じ (重複)
  (b) 採った行の key が A' の候補 (自然被覆) の key と同じ
のどちらかとしてだけ現れる。リストの全行の key は計算済み (post_keys) なので、(a)・(b) が 0 件なら全計算版と一致する。
加えて正解ラベル is_truth を正解の key 集合で全行計算し直して照合する。
  CASMI_P002_DIR=data/processed/p008/own .venv/bin/python scripts/p010_check_walk.py --pc data/processed/p010/pc/t0_k1x2000_fix.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p010_pubchem_cands import P002, a_prime_keys  # noqa: E402

from casmi.pool import truth_keyset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pc", required=True)
    ap.add_argument("--sets", default="")
    a = ap.parse_args()
    pc = pd.read_parquet(a.pc, columns=["qid", "k1", "key", "is_truth"])
    q = pd.read_parquet(P002 / "queries.parquet").set_index("qid")
    q = q.loc[sorted(pc["qid"].unique())]
    if a.sets:
        q = q[q["set"].isin(a.sets.split(","))]
        pc = pc[pc["qid"].isin(q.index)]
    ak = a_prime_keys(q)
    dup = int(pc.duplicated(["qid", "k1", "key"]).sum())
    over = sum(k in ak.get(u, {}) for u, k in zip(pc["qid"], pc["key"]))
    tk = {u: truth_keyset(s) for u, s in q["truth_smiles"].items()}
    lab = pd.Series([k in tk[u] for u, k in zip(pc["qid"], pc["key"])], index=pc.index)
    res = {"pc": a.pc, "n_rows": len(pc), "n_mol": int(pc["qid"].nunique()), "dup_in_list": dup,
           "overlap_with_aprime": int(over), "label_mismatch": int((lab != pc["is_truth"]).sum()),
           "by_set": pc.assign(s=q["set"].reindex(pc["qid"]).to_numpy()).groupby("s")["qid"].nunique().to_dict()}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
