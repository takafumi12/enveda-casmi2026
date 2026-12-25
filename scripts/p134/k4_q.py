#!/usr/bin/env python3
"""PROP-134 段 1 K4 (b)(c): p008_fpnet の新しい引数 (--exclude-rows・--no-j-filter・excl_keys) の配線の検査 (CPU、GPU は使わない)。

(b) 今の除外 (fold J の行 + H ∪ J の key) を新しい引数で入れると、今の all_q の Data (--exclude-keys h_set --drop-j-keys) と
    学習の行・val の行・decoy の pool の key の集合が一致する
(c) up1 の除外 (roles_v1 の spectra.excl・excl_keys) で、戻す行 (fold J の行のうち外さない物) が Q の正例に入った数 = 期待値
    (台帳だけから数えた数)、pool で引けずに落ちた行 0。封印の器 (assert_upstream_sealed) も通る
出力: experiments/evidence/p134-up/k4_q.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MEM_GB=96 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p134/k4_q.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import p008_fpnet as F  # noqa: E402

DATA = Path(os.path.realpath(ROOT / "data")) / "processed"
RV = DATA / "splits/roles_v1"
H_SET = DATA / "p096/h_set.parquet"
EV = ROOT / "experiments/evidence/p134-up"


def summ(D):
    return dict(rows=set(D.row.tolist()), tr=set(D.row[D.tr].tolist()), va=set(D.row[D.va].tolist()), pkey=set(D.pkey.tolist()))


def main():
    EV.mkdir(parents=True, exist_ok=True)
    out = {}
    rows = pd.read_parquet(F.SPLIT / "rows.parquet", columns=["row", "group_id", "fold"])
    g = pd.read_parquet(F.SPLIT / "groups.parquet", columns=["metric_key", "fold"])
    J = set(g.loc[g.fold == "J", "metric_key"])
    H = set(pd.read_parquet(H_SET).metric_key)
    # (b) 今の all_q
    old = F.Data(-1, 0.02, 7, 0, True, "ahmed", str(H_SET), False)
    so = summ(old); del old
    with tempfile.TemporaryDirectory() as td:
        fr = Path(td) / "rows_J.parquet"; fk = Path(td) / "keys_HJ.parquet"
        rows.loc[rows.fold == "J", ["row"]].to_parquet(fr)
        pd.DataFrame({"key": sorted(H | J)}).to_parquet(fk)
        os.environ["P134_K4_NOSEAL"] = "1"
        cur = F.Data(-1, 0.02, 7, 0, False, "ahmed", str(fk), False, str(fr), True)
        del os.environ["P134_K4_NOSEAL"]
    sc = summ(cur); del cur
    out["b"] = {k: dict(old=len(so[k]), new=len(sc[k]), sym_diff=len(so[k] ^ sc[k])) for k in so}
    out["b_pass"] = all(v["sym_diff"] == 0 for v in out["b"].values())
    print("K4 (b)", json.dumps(out["b"]), "pass", out["b_pass"], flush=True)
    # (c) up1
    up = F.Data(-1, 0.02, 7, 0, False, "ahmed", str(RV / "excl_keys.parquet"), False, str(RV / "spectra.parquet"), True)
    su = summ(up)
    sp = pd.read_parquet(RV / "spectra.parquet", columns=["row", "group_id", "library", "excl"])
    ek = set(pd.read_parquet(RV / "excl_keys.parquet").key)
    st = pd.read_parquet(RV / "structs.parquet", columns=["group_id", "key", "role", "source"])
    ex = set(pd.read_parquet(F.SPLIT / "excluded_rows.parquet").row)
    off = np.load(F.P008 / "pp_pub.npz")["off"]
    t = sp.merge(rows[["row", "fold"]], on="row").merge(st, on="group_id", how="left")
    t["peaks"] = np.diff(off)[t.row.to_numpy()] > 0
    ret = t[(t.fold == "J") & (t.excl.fillna("") == "") & ~t.key.isin(ek) & ~t.row.isin(ex) & t.peaks]
    got = ret.row.isin(su["rows"])
    out["c"] = dict(expected_return_rows=int(len(ret)), got=int(got.sum()), missing=int((~got).sum()),
                    n_pool_miss_all=int(up.n_pool_miss),
                    by_source=ret.assign(got=got).groupby(["role", "source", "library"], dropna=False).got.agg(["size", "sum"])
                    .reset_index().astype({"size": int, "sum": int}).to_dict("records"),
                    # 新旧の差 (行・構造)
                    rows_old=len(so["rows"]), rows_up1=len(su["rows"]), rows_added=len(su["rows"] - so["rows"]),
                    rows_removed=len(so["rows"] - su["rows"]), pool_old=len(so["pkey"]), pool_up1=len(su["pkey"]))
    # 外した行と excl_keys が up1 の学習に 0 (封印の器は Data の中で通っている。ここでは数で記録)
    er = set(sp.row[sp.excl.fillna("") != ""])
    out["c"]["excl_rows_in_up1"] = len(er & su["rows"])
    out["c"]["excl_keys_in_up1_pool"] = len(ek & su["pkey"])
    out["c_pass"] = out["c"]["missing"] == 0 and out["c"]["excl_rows_in_up1"] == 0 and out["c"]["excl_keys_in_up1_pool"] == 0
    print("K4 (c)", json.dumps({k: v for k, v in out["c"].items() if k != "by_source"}), "pass", out["c_pass"], flush=True)
    json.dump(out, open(EV / "k4_q.json", "w"), indent=1, ensure_ascii=False, default=int)
    assert out["b_pass"] and out["c_pass"], "K4 (b)(c) が崩れた"


if __name__ == "__main__":
    main()
