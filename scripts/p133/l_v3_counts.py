"""PROP-133 改訂 6 の数え (CPU、数秒): roles_v1 (凍結) の HOLDX の中身を、2×2 (A〜D) と FC1 の C2b の案 (i)/(ii) の材料として数える。

- HOLDX の源 × 外し方 (問いだけ / 構造ごと) の構造の数
- HOLDX の印 (代理の印 = gnps の `ToF`) の構造を、COCONUT・PubChem・窓の内・外し方で
- FC1 の C2b の案 (i) の材料: roles_alloc の FC1 の候補の条件 (印・窓の内・MSG の外・COCONUT に居ない・PubChem に居る) を満たし
  HOLDX に入った構造。p134-roles の alloc.json の fc1_pool の C2b 104 − FC1 の C2b 33 = 71 と照らす
- その構造と塊 (cluster) を共有する他の構造 (役割・源ごと) = 案 (i) で HOLDX から外す兄弟の上限

出力: experiments/evidence/p133-g5/v3_counts.json (構造の数だけ。key・SMILES は書かない)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ROLES = ROOT / "data/processed/splits/roles_v1/structs.parquet"
ALLOC = ROOT / "experiments/evidence/p134-roles/alloc.json"
OUT = ROOT / "experiments/evidence/p133-g5/v3_counts.json"


def vc(s: pd.Series) -> dict:
    return {str(k): int(v) for k, v in s.value_counts(dropna=False).items()}


def main() -> None:
    s = pd.read_parquet(ROLES)
    assert len(s) > 270_000, len(s)
    hx = s[(s.role == "sim") & (s.source != "h")]
    assert len(hx) == 9250, len(hx)
    out: dict = {"src": "roles_v1 structs.parquet (凍結、p134-roles)", "n_holdx": int(len(hx))}
    out["holdx_source_holdout"] = {f"{a}|{b}": int(n) for (a, b), n in hx.groupby(["source", "holdout"]).size().items()}

    ht = hx[hx.ht == True]  # noqa: E712
    out["holdx_ht"] = {
        "n": int(len(ht)),
        "by": {"|".join(map(str, k)): int(n) for k, n in
               ht.groupby(["source", "holdout", "in_coco", "in_pubchem", "ht_win"], dropna=False).size().items()},
        "used_sets": vc(ht.used_sets), "e1_sib": vc(ht.e1_sib),
    }
    # 案 (i) の材料: roles_alloc の FC1 の C2b の条件 (ht_win・MSG の外・COCONUT に居ない・PubChem に居る) で HOLDX に入った物
    c = hx[(hx.ht == True) & (hx.ht_win == True) & (hx.in_msg != True) & (hx.in_coco == False)  # noqa: E712
           & (hx.in_pubchem == True) & (hx.holdout == "struct")]
    alloc = json.loads(ALLOC.read_text())
    pool_c2b = alloc["stats"]["fc1_pool"]["C2b"]
    fc1_c2b = alloc["cells"]["final"]["C2b"]["n_mol"]
    out["fc1_c2b_option_i"] = {
        "n_cand_filter": int(len(c)), "e1_sib": vc(c.e1_sib), "nlib": vc(c.nlib), "source": vc(c.source),
        "alloc_pool_c2b": int(pool_c2b), "alloc_fc1_c2b": int(fc1_c2b), "alloc_left_in_holdx": int(pool_c2b - fc1_c2b),
        "note": "roles_alloc の elig (塊が used・sim・guard に触れない) は塊の表が要るので段 0 で同じ関数で決める。ここは上限の数え",
    }
    cl = set(c.cluster.dropna())
    m = s[s.cluster.isin(cl) & ~s.index.isin(c.index)]
    out["fc1_c2b_option_i"]["same_cluster_others"] = {f"{a}|{b}": int(n) for (a, b), n in m.groupby(["role", "source"]).size().items()}
    out["fc1_c2b_option_i"]["n_clusters"] = int(len(cl))
    # 2×2 の材料: C1 の候補の 2 つの半分 (問いだけ = query、構造ごとの側の C1 の候補は alloc の holdx_trial C1 − query)
    q = hx[hx.holdout == "query"]
    out["c1_halves"] = {"query_structs": int(len(q)), "query_by_source": vc(q.source),
                        "c1_cand_total_alloc": int(alloc["stats"]["holdx_trial"]["C1"]),
                        "struct_side_c1_cand": int(alloc["stats"]["holdx_trial"]["C1"] - len(q)),
                        "query_ht": int((q.ht == True).sum()), "query_e1_sib": int((q.e1_sib == True).sum())}  # noqa: E712
    out["holdx_trial_alloc"] = alloc["stats"]["holdx_trial"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
