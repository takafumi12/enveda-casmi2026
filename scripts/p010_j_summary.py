#!/usr/bin/env python3
"""PROP-010 §3 の判定の単位で J を要約する (eval_panels.py の採点と同じ順位表から)。

各 panel について、分子ごとに (seed, 抽出) で平均した自然被覆の rr の paired 差 (arm − A') と分子 bootstrap CI、
利得 g (ベースライン被覆外の分子あたり) / 希釈 δ (ベースライン被覆内の分子あたり) / r* = −δ / g (同じ bootstrap で CI)、
悲観側 g (新たに届いた分子のうち正解の ana_tmax が下半分)、δ の分解 (δ_insert / δ_reorder、p010_talt_eval と同じ定義)。
ベースライン被覆 = eval-protocol v2 の候補源 (学習 fold + COCONUT、J-c1 は jc1_reference も)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_panels import baseline_sources  # noqa: E402
from p010_talt_eval import rr, table  # noqa: E402

from casmi.evalv2 import boot_ci, coverage_keys, covered_flags  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

RUNS = {"J-alt": [(e, s) for e in ("t0", "t101", "t102") for s in range(5)],
        "J-np": [("t0", s) for s in range(5)], "J-c1": [("t0", s) for s in range(5)]}


def tab(d: Path, e: str, s: int, tk: dict) -> pd.DataFrame:
    sub = ROOT / "data/processed/p010/_views" / d.name / e   # table() は <dir>/t0/ を読むので抽出ごとに見せ方だけ作る (元の dir には書かない)
    (sub / "t0").mkdir(parents=True, exist_ok=True)
    link = sub / "t0" / f"cands_s{s}.parquet"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to((d / e / f"cands_s{s}.parquet").resolve())
    return table(sub, s, tk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="p010_score.py の出力 dir (抽出/cands_s*.parquet)")
    ap.add_argument("--base", default=str(ROOT / "data/processed/p008/own_cands"))
    ap.add_argument("--ana-feat", default=str(ROOT / "data/processed/p010/m1b/t0/features_molecule.parquet"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    srcs, j_keys = baseline_sources()
    rng = np.random.default_rng(0)
    f = pd.read_parquet(a.ana_feat, columns=["qid", "is_truth", "ana_tmax"])
    ana = f[f["is_truth"]].groupby("qid")["ana_tmax"].max()
    res = {"arm": a.arm, "base": a.base}
    for p, runs in RUNS.items():
        qq = q[q["set"] == p]
        tk = {u: truth_keyset(x) for u, x in qq["truth_smiles"].items()}
        cov = covered_flags(q, p, coverage_keys(srcs, j_keys, p)[0]).reindex(sorted(tk)).to_numpy()
        ra, rb, ins, reo, above = [], [], [], [], []
        for e, s in runs:
            ta, tb = tab(Path(a.arm), e, s, tk), tab(Path(a.base), e, s, tk)
            tb.loc[~cov, "rank"] = 0                    # 自然被覆 (被覆外は 0 点)
            ra.append(rr(ta["rank"]))
            rb.append(rr(tb["rank"]))
            t, b = ta[cov], tb[cov]
            assert not t["truth_pc"].any(), f"{p}: 被覆内の分子の正解が PubChem の行から来ている"
            i_ = rr(t["rank_nat"] + t["m"]) * (t["rank_nat"] > 0) - rr(t["rank_nat"])
            r_ = rr(t["rank_nat"]) - rr(b["rank"])
            assert np.allclose(i_ + r_, rr(t["rank"]) - rr(b["rank"])), "δ の分解が閉じない"
            ins.append(np.asarray(i_))
            reo.append(np.asarray(r_))
            above.append((t["m"] > 0).mean())
        d = np.mean(ra, 0) - np.mean(rb, 0)
        g_all, dl = d[~cov], d[cov]
        new_hit = np.mean(ra, 0)[~cov] > 0
        o = {"n_mol": len(d), "n_cov": int(cov.sum()), "arm_mrr": float(np.mean(ra)), "base_mrr": float(np.mean(rb)),
             "diff": float(d.mean()), "diff_ci": boot_ci(d, rng), "delta": float(dl.mean()), "delta_ci": boot_ci(dl, rng),
             "delta_insert": float(np.mean(ins)), "delta_reorder": float(np.mean(reo)),
             "frac_cov_with_pc_above": float(np.mean(above)),
             "by_extraction": {e: float(np.mean([ra[i] - rb[i] for i, (ee, _) in enumerate(runs) if ee == e]))
                               for e in sorted({e for e, _ in runs})}}
        if (~cov).any() and new_hit.any():
            g = g_all[new_hit]
            o.update(n_new_hit=int(new_hit.sum()), g=float(g.mean()), g_ci=boot_ci(g, rng))
            bs = [-rng.choice(dl, len(dl)).mean() / rng.choice(g, len(g)).mean() for _ in range(2000)]
            o.update(r_star=float(-dl.mean() / g.mean()), r_star_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
            at = ana.reindex(np.array(sorted(tk))[~cov][new_hit]).to_numpy()
            if np.isfinite(at).sum() >= 20:
                lo = g[at < np.nanmedian(at)]
                bs = [-rng.choice(dl, len(dl)).mean() / rng.choice(lo, len(lo)).mean() for _ in range(2000)]
                o.update(g_pessimistic=float(lo.mean()), r_star_pessimistic=float(-dl.mean() / lo.mean()),
                         r_star_pessimistic_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
        res[p] = o
    print(json.dumps(res, ensure_ascii=False, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
