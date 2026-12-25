"""PROP-003 R-2 C3: J-c1 (class 1 型: 正解の参照 spectrum が他装置で library にある) での模擬組み込み。**事後・探索的**。

λ は J-alt 主判定層全体で選んだ 1.0 を固定 (J-c1 では選ばない)。ICE / GL の z 平均。並べ替え集合 = A (c1 モード) の top-25。
in_msg = 構造 key が MSG 1.5 にある、または query spectrum が MSG にある (spec_msg_any の行、J-np と共有する行のみ判定可)。
出力: experiments/evidence/p003-gate0/jc1_explore.json
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P003 = ROOT / "data/processed/p003"
_spec = importlib.util.spec_from_file_location("p003_eval", ROOT / "scripts/p003_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
LAM = 1.0


def main():
    from casmi.pool import truth_keyset
    ct = pd.read_parquet(P003 / "cand_table_jc1.parquet")
    mol = pd.read_parquet(P003 / "mol_table_jc1.parquet")
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    mk = set(pd.read_parquet(P003 / "msg_keys.parquet")["key"].dropna())
    mol["in_msg_struct"] = [bool(truth_keyset(q.at[x, "truth_smiles"]) & mk) for x in mol["qid"]]
    sp = pd.read_parquet(P003 / "spectra_table_jc1.parquet")
    sa = pd.read_parquet(P003 / "spec_msg_any.parquet")
    hit_rows = set(sa.loc[sa["max_cos_1.5"] >= 0.99, "row"])
    known_rows = set(sa["row"])
    cov = sp[sp["covered"]]
    mol["spec_rows_unchecked"] = mol["qid"].map(cov.groupby("qid")["row"].apply(lambda r: int((~r.isin(known_rows)).sum()))).fillna(0).astype(int)
    mol["in_msg_spec"] = mol["qid"].isin(cov.loc[cov["row"].isin(hit_rows), "qid"])
    mol["in_msg"] = mol["in_msg_struct"] | mol["in_msg_spec"]
    mol["query_lib"] = q["query_lib"].reindex(mol["qid"]).to_numpy()
    fwd = ev.load_fwd(P003 / "sims_jc1.parquet", "main")
    P = ev.Panel(ct, mol)
    out = {"lambda": LAM, "note": "事後・探索的 (事前登録外)。λ は J-alt 主判定層で選んだ 1.0 を固定", "layers": {}}
    for zk, models in [("main", ("ice", "gl")), ("ice", ("ice",)), ("gl", ("gl",))]:
        z = P.fwd_z(fwd, models)
        d = P.rr(z, LAM) - P.rr_a
        m = P.mol
        masks = {"all": np.ones(len(m), bool), "in_msg": m["in_msg"].to_numpy(), "msg_out": ~m["in_msg"].to_numpy(),
                 "np-examples": (m["query_lib"] == "enveda-np-examples").to_numpy(),
                 "enveda-180": (m["query_lib"] == "enveda-180").to_numpy()}
        out["layers"][zk] = {k: {"n_mol": int(v.sum()), "n_eligible": int((v & m["has_covered"].to_numpy()).sum()),
                                 "mrr_a": float(P.rr_a[v].mean()) if v.any() else None,
                                 "delta": float(d[v].mean()) if v.any() else None, "ci95": ev.boot_ci(d[v])}
                             for k, v in masks.items()}
        lost, gained = P.harm(z, LAM)
        out["layers"][zk]["hit1_lost"], out["layers"][zk]["hit1_gained"] = lost, gained
        if zk == "main":
            out["grid_all"] = {str(l): float((P.rr(z, l) - P.rr_a).mean()) for l in ev.LAMS}
    out["n_in_msg"] = int(mol["in_msg"].sum())
    out["n_spec_rows_unchecked"] = int(mol["spec_rows_unchecked"].sum())
    json.dump(out, open(ROOT / "experiments/evidence/p003-gate0/jc1_explore.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
