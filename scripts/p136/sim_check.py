"""PROP-136 段 1: 模擬の問いと ranker の (固) の検査 (rules.json fixed_exact.sim_queries・ranker)。

  .venv/bin/python scripts/p136/sim_check.py sim <name> <sim_dir> [expect_structs]
      構造の数 (drawlog の sid の一意) = expect、恒等式 draw − 候補 0 件 = 行に残った問い、meta の行と npz の群の数が一致。
      15,701・11,086 (Ahmed の問い・正解を含む群) との差は記述
  .venv/bin/python scripts/p136/sim_check.py ranker <name> <ranker.pkl>
      160 列の名前の集合が ranker_v4b.json と一致
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
AH = REPO / "scripts" / "p136" / "ahmed"
EV = REPO / "experiments" / "evidence" / "p136-s1"


def sim(name: str, d: str, expect: int):
    d = Path(d)
    dl = []
    for f in sorted(d.glob("rows_*_drawlog.txt")):
        for ln in f.read_text().split("\n"):
            if ln.strip():
                s, a, b = ln.split()
                dl.append((int(s), int(a), int(b)))
    dl = pd.DataFrame(dl, columns=["sid", "n_draw", "n_kept"])
    assert dl.sid.is_unique, "drawlog の sid が重複 (再開で 2 回数えた)"
    metas = sorted(d.glob("rows_[0-9]_meta.parquet"))
    assert len(metas) == 6, metas
    m = pd.concat([pd.read_parquet(p) for p in metas], ignore_index=True)
    ng = 0
    for p in sorted(d.glob("rows_[0-9].npz")):
        with np.load(p, allow_pickle=True) as z:
            ng += len(np.unique(z["g"]))
            assert z["X"].shape[1] == 94, z["X"].shape
    n_struct = int(dl.sid.nunique())
    out = dict(name=name, structs_drawn=n_struct, expect_structs=expect, n_draw=int(dl.n_draw.sum()),
               n_empty=int((dl.n_draw - dl.n_kept).sum()), n_kept=int(dl.n_kept.sum()), meta_rows=len(m), npz_groups=ng,
               structs_with_query=int(m.sid.nunique()), has_truth=int(m.has_truth.sum()),
               regime=m.regime.value_counts().to_dict(), fold=m.fold.value_counts().to_dict(),
               n_cand_median=float(m.n_cand.median()), sec_per_q=float(m.t_query.mean()),
               ahmed=dict(queries=15701, groups_with_truth=11086, structs=5350))
    sk = [ln.split() for f in sorted(d.glob("rows_*_c1skip.txt")) for ln in f.read_text().split("\n") if ln.strip()]
    if sk:                                       # R_m: 戻す写しでない行が 0 本で外した c1 (窓の候補 0 本 / 全部写し)
        sk = pd.DataFrame(sk, columns=["sid", "qlib", "n_cand", "n_copy"]).astype(int)
        out["c1_skipped"] = dict(n=len(sk), no_cand=int((sk.n_cand == 0).sum()), all_copy=int((sk.n_cand > 0).sum()))
    if "c1_copy" in m:
        c1 = m[m.regime == "c1"]
        out["c1_readd"] = dict(median=float(c1.c1_readd.median()), with_copy_removed=int((c1.c1_copy > 0).sum()), n=len(c1))
    assert n_struct == expect, (n_struct, expect)
    assert out["n_draw"] - out["n_empty"] == out["n_kept"] == len(m) == ng, out
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"sim_check_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))


def ranker(name: str, pkl: str):
    """train_v4_ranker.py が pkl の隣に書く json (ranker_v4b.json と同じ形) で照合する"""
    ref = json.loads((AH / "fe_v4" / "ranker_v4b.json").read_text())
    ours = json.loads(Path(pkl.replace(".pkl", ".json")).read_text())
    f, rf = ours["features"], ref["features"]
    out = dict(name=name, n_features=len(f), ref_n=len(rf), set_equal=sorted(f) == sorted(rf), order_equal=f == rf,
               only_ours=sorted(set(f) - set(rf)), only_ref=sorted(set(rf) - set(f)),
               n_groups=ours["n_groups"], n_rows=ours["n_rows"], ref_n_groups=ref["n_groups"], ref_n_rows=ref["n_rows"],
               rounds=ours["rounds"], seeds=ours["seeds"], lr=ours["params"]["learning_rate"],
               top10_overlap=len({n for n, _ in ours["top_gain"][:10]} & {n for n, _ in ref["top_gain"][:10]}))
    assert len(f) == 160 and out["set_equal"], out
    (EV / f"ranker_check_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        sim(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 5350)
    else:
        ranker(sys.argv[2], sys.argv[3])
