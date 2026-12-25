"""PROP-003 R-2 考察レビューの追加集計 (事後・記述。判定には使わない)。

C1: 余地をそろえた比較 (主判定層 vs MSG 内) の差の非 paired bootstrap CI、MSG 内を「query spectrum そのものが MSG にある / 構造だけ」
    × 自然被覆 / 強制挿入で層別
S1: 予測失敗 (元素対象外の 1 構造) を含む分子を主判定層から除いたクロスフィットの感度分析
S3: 主判定層の予測対象分子 (186) だけでの差
λ は記述用の 1.0 (J-alt 主判定層全体で選んだ値) を固定。
出力: experiments/evidence/p003-gate0/r2_extras.json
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


def boot_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def main():
    ct = pd.read_parquet(P003 / "cand_table.parquet")
    mol = pd.read_parquet(P003 / "mol_msg.parquet")
    ceil = pd.read_parquet(ROOT / "experiments/evidence/p002-ceiling/ceiling_molecules.parquet")
    nat = pd.Series(ceil["in_natural"].astype(bool).to_numpy(), index=(ceil["panel"] + ":" + ceil["molecule_id"]).to_numpy())
    mol["in_natural"] = nat.reindex(mol["qid"]).to_numpy()
    fwd = ev.load_fwd(P003 / "sims.parquet", "main")
    m = mol[mol["panel"] == "J-alt"].reset_index(drop=True)
    P = ev.Panel(ct[ct["panel"] == "J-alt"], m)
    z = P.fwd_z(fwd)
    d = P.rr(z, LAM) - P.rr_a
    m = P.mol
    elig = m["has_covered"].to_numpy()
    judge = (m["in_natural"] & ~m["in_msg"]).to_numpy()
    inm = m["in_msg"].to_numpy()
    spec = m["in_msg_spec_1.5"].to_numpy()
    natv = m["in_natural"].to_numpy()

    def row(mask):
        return {"n_mol": int(mask.sum()), "n_eligible": int((mask & elig).sum()),
                "mrr_a": float(P.rr_a[mask].mean()) if mask.any() else None,
                "delta": float(d[mask].mean()) if mask.any() else None, "ci95": ev.boot_ci(d[mask])}

    out = {"lambda": LAM, "C1": {
        "judge": row(judge), "msg_in": row(inm),
        "diff_msg_in_minus_judge": {"delta": float(d[inm].mean() - d[judge].mean()), "ci95_unpaired": boot_diff(d[inm], d[judge])},
        "diff_eligible_only": {"delta": float(d[inm & elig].mean() - d[judge & elig].mean()),
                               "ci95_unpaired": boot_diff(d[inm & elig], d[judge & elig])},
        "msg_in_spectrum_in_msg": row(inm & spec), "msg_in_structure_only": row(inm & ~spec),
        "msg_in_natural": row(inm & natv), "msg_in_forced": row(inm & ~natv),
        "msg_in_natural_spectrum_in_msg": row(inm & natv & spec), "msg_in_natural_structure_only": row(inm & natv & ~spec),
        "diff_spec_minus_structure_only": {"delta": float(d[inm & spec].mean() - d[inm & ~spec].mean()),
                                           "ci95_unpaired": boot_diff(d[inm & spec], d[inm & ~spec])},
    }}
    out["S3_judge_eligible_only"] = row(judge & elig)

    # S1: 予測失敗を含む分子を除いたクロスフィット
    s = pd.read_parquet(P003 / "sims.parquet")
    s = s[s["variant"] == "main"]
    failq = set(s.loc[~np.isfinite(s["sim"]), "qid"])
    keep = ~m["qid"].isin(failq).to_numpy()
    folds = pd.read_parquet(P003 / "judge_folds.parquet").set_index("qid")["fold"]
    fj = folds.reindex(m["qid"]).to_numpy()
    gd = {lam: P.rr(z, lam) - P.rr_a for lam in ev.LAMS}

    def crossfit(mask):
        dd = np.full(len(fj), np.nan); used = {}
        for f in (0, 1):
            tr, te = mask & (fj == f), mask & (fj == 1 - f)
            lb = max(ev.LAMS, key=lambda lam: gd[lam][tr].mean())
            dd[te] = gd[lb][te]; used[f"fit{f}->apply{1 - f}"] = lb
        return dd[mask], used

    full, u0 = crossfit(judge)
    exc, u1 = crossfit(judge & keep)
    out["S1_sensitivity"] = {"failed_molecules_in_judge": sorted(set(m.loc[judge & ~keep, "qid"])),
                             "crossfit_full": {"n_mol": int(judge.sum()), "delta": float(full.mean()), "ci95": ev.boot_ci(full), "lambdas": u0},
                             "crossfit_excl_failed": {"n_mol": int((judge & keep).sum()), "delta": float(exc.mean()),
                                                      "ci95": ev.boot_ci(exc), "lambdas": u1}}
    json.dump(out, open(ROOT / "experiments/evidence/p003-gate0/r2_extras.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
