"""PROP-136 I1 の rest_0 の A.parquet の不一致 (A_a が 1 分子 78 行で最大 0.042) の出どころを確かめる (記述、CPU 数秒)。

参照 (p121 の smoke) と O の smoke の A.parquet で、A_a の違う分子の行だけを取り、α_d の頭 4 本 (casmi26-p121-a の head_s*.txt) で
(1) 参照の特徴 → 参照の A_a が再現するか (2) 参照の特徴の lib・lib_gap・ctx_libmax だけを O の値に替えると O の A_a になるか
(3) 頭の木の lib・lib_gap・ctx_libmax の分岐の閾値のうち、2 つの値の間にあるものを数える。
  python scripts/p136/i1_a_flip.py --out experiments/evidence/p136-smoke-o/i1_a_flip.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from a121 import head as H  # noqa: E402

PR = Path(os.path.realpath(REPO / "data")) / "processed"
REF = PR / "p121/smoke/rest_0/kroot/kaggle/working/p121/A.parquet"
NEW = PR / "p136/smoke_o/rest_0/kroot/kaggle/working/p121/A.parquet"
HEAD = PR / "kaggle_assets/casmi26-p121-a/casmi26-p121-a/head"
COLS = ["lib", "lib_gap", "ctx_libmax"]


def thresholds(b, feat):
    d = b.dump_model()
    fi = d["feature_names"].index(feat)
    out = []

    def walk(n):
        if "split_feature" in n:
            if n["split_feature"] == fi:
                out.append(float(n["threshold"]))
            walk(n["left_child"]); walk(n["right_child"])
    for t in d["tree_info"]:
        walk(t["tree_structure"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    A, B = pd.read_parquet(REF), pd.read_parquet(NEW)
    assert len(A) == len(B) and (A.molecule_id.values == B.molecule_id.values).all() and (A.key.values == B.key.values).all()
    d = np.abs(A.A_a.values.astype(float) - B.A_a.values.astype(float)) > 1e-9
    mols = sorted(set(A.molecule_id[d]))
    assert mols, "A_a の違う行が 0 (前提と違う)"
    boosters, _ = H.load_heads(str(HEAD))
    res = dict(ref=str(REF), new=str(NEW), mols=mols, n_rows_diff=int(d.sum()), per_mol={})
    for m in mols:
        sel = (A.molecule_id == m).values
        Ta, Tb = A[sel].reset_index(drop=True), B[sel].reset_index(drop=True)
        other = [c for c in H.FEATS if c not in COLS]
        same_other = bool(all(np.array_equal(Ta[c].values, Tb[c].values, equal_nan=True) for c in other))
        sa = H.score(Ta, boosters); sb = H.score(Tb, boosters)
        Tx = Ta.copy()
        for c in COLS:
            Tx[c] = Tb[c].values
        sx = H.score(Tx, boosters)
        lo_hi = {}
        for c in COLS:   # 違う行の (参照, O) の値の範囲
            dd = Ta[c].values != Tb[c].values
            v = np.r_[Ta[c].values[dd], Tb[c].values[dd]].astype(float)
            lo_hi[c] = [float(v.min()), float(v.max())] if dd.any() else []
        thr = {}
        for c in COLS:
            if not lo_hi[c]:
                thr[c] = dict(n_split=None, between=[]); continue
            lo, hi = lo_hi[c]
            ts = [t for sd in H.SEEDS for t in thresholds(boosters[sd], c)]
            thr[c] = dict(n_split=len(ts), between=sorted({t for t in ts if lo <= t < hi}))
        res["per_mol"][m] = dict(rows=int(sel.sum()), other_feats_identical=same_other,
                                 values=lo_hi,
                                 ref_reproduced_max_abs=float(np.max(np.abs(sa - Ta.A_a.values))),
                                 new_reproduced_max_abs=float(np.max(np.abs(sb - Tb.A_a.values))),
                                 swap_3cols_to_new_max_abs_vs_new=float(np.max(np.abs(sx - Tb.A_a.values))),
                                 ref_vs_new_max_abs=float(np.max(np.abs(Ta.A_a.values - Tb.A_a.values))),
                                 thresholds_between=thr,
                                 A_a_inB_same=bool((Ta.A_a_inB.values == Tb.A_a_inB.values).all()))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
