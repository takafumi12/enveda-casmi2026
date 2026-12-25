"""PROP-066: 同じ Ahmed の PubChem 窓・同じ J-np の query で、学習への露出が違う FPNet の正解の順位を並べる。

  F100   (自前、split_v2 の J = J-np の構造を全ライブラリで学習に使っていない)            p048 の f100_all_dot_rank
  A+B    (Ahmed v3、np-examples の行は学習から除くが、同じ構造の他ライブラリの spectrum は学習)  bench の fpnet_score
  eng2   (prvsiyan、np-examples の spectrum そのものを学習)                             p048 の eng2_all_dot_rank
順位 = 1 + 正解の最良の点より点が高い非正解の行の数 (行単位。p048 の dot_rank と同じ定義。窓の中心は bench = 実測質量 /
p048 = exact mass で少し違う)。
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p066_fpexpo.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

B = ROOT / "data/external/np-panel-bench"
OUT = ROOT / "experiments/evidence/p066"

cand = pd.read_parquet(B / "pubchem_candidates.parquet", columns=["molecule", "fpnet_score", "is_truth"])
cand["molecule"] = cand.molecule.astype(str)
cand = cand[np.isfinite(cand.fpnet_score)]
tb = cand[cand.is_truth].groupby("molecule").fpnet_score.max()
nt = cand[~cand.is_truth].merge(tb.rename("t"), left_on="molecule", right_index=True)
ab_rank = ((nt.fpnet_score > nt.t).groupby(nt.molecule).sum() + 1).reindex(tb.index).fillna(1).astype(int)

p48 = pd.read_parquet(ROOT / "experiments/evidence/p048/per_molecule.parquet")
p48 = p48[p48.panel == "J-np"].copy()
p48["molecule"] = [metric_key(s) for s in p48.tsmi]
assert p48.molecule.notna().all() and p48.molecule.is_unique
d = p48.set_index("molecule")[["f100_all_dot_rank", "eng2_all_dot_rank", "group"]].join(ab_rank.rename("ab_rank"), how="inner")
assert len(d) >= 240, len(d)


def summ(r):
    r = np.asarray(r, float)
    return {"top1": round(float((r == 1).mean()), 3), "top5": round(float((r <= 5).mean()), 3),
            "top25": round(float((r <= 25).mean()), 3), "mrr25": round(float(np.where(r <= 25, 1 / r, 0).mean()), 4)}


res = {"n": int(len(d)), "F100 (構造を見ていない)": summ(d.f100_all_dot_rank), "A+B (構造は他ライブラリで見た)": summ(d.ab_rank),
       "eng2 (np-examples の spectrum を見た)": summ(d.eng2_all_dot_rank)}
for gname, gg in d.groupby("group"):
    res[f"group={gname}"] = {"n": int(len(gg)), "F100": summ(gg.f100_all_dot_rank), "A+B": summ(gg.ab_rank), "eng2": summ(gg.eng2_all_dot_rank)}
# 分子ごとの対: A+B と F100 の top-1 の食い違い
res["paired_top1"] = {"AB_only": int(((d.ab_rank == 1) & (d.f100_all_dot_rank != 1)).sum()),
                      "F100_only": int(((d.ab_rank != 1) & (d.f100_all_dot_rank == 1)).sum())}
d.reset_index().to_parquet(OUT / "fp_exposure.parquet", index=False)
json.dump(res, open(OUT / "fp_exposure.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
