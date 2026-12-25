#!/usr/bin/env python3
"""PROP-010 G1 と論点 2 の選択 (T-alt、J は見ない)。

arm の順位表 (p010_score.py の出力、seed 0-4) を T-alt の自然被覆で採点する:
  MRR (自然被覆) / 利得 g (ベースライン被覆外で M1 が正解を候補に入れた分子の rr) /
  δ (ベースライン被覆内の分子の rr の差、M1 − A') / δ の分解 (§2.3):
    r_i = M1 のスコア順を pool_v1 の候補 (source ≠ pubchem) に制限した正解の順位、m_i = 正解より上の PubChem 候補の数
    δ_insert  = mean[rr(r_i + m_i) − rr(r_i)]、δ_reorder = mean[rr(r_i) − rr(r_i^{A'})]  (rr は @25 打ち切り)
    δ_insert + δ_reorder = δ の残差 0 を assert (同点なし: 順位表は一意)
分子ごとに seed で平均し、paired 差 (M1 − A') の分子 bootstrap CI。
G1 (§2.3): M1 の δ ≤ 固定枠の算術 δ (G0-1 の T-alt) かつ M1 − A' ≤ 0 なら、J を回さず閉じる。
論点 2: natural / cap30 のうち T-alt の自然被覆 MRR が高い方を選ぶ。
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

from casmi.evalv2 import MAX_RANK, boot_ci  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

P = ROOT / "data/processed/p010"
SEEDS = range(5)


def rr(r):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= MAX_RANK), 1.0 / np.maximum(r, 1), 0.0)


def table(d: Path, s: int, tk: dict) -> pd.DataFrame:
    """分子ごとの正解の順位 (全体・pool_v1 の候補だけ)、正解より上の PubChem 候補の数。"""
    c = pd.read_parquet(d / "t0" / f"cands_s{s}.parquet")
    c = c[(c["pos"] > 0) & c["qid"].isin(tk)].copy()
    c["truth"] = [k in tk[u] for u, k in zip(c["qid"], c["key"])]
    c["pc"] = c["source"] == "pubchem"
    c["pos_nat"] = c.assign(n=~c["pc"]).groupby("qid")["n"].cumsum()
    c["pc_above"] = c.groupby("qid")["pc"].cumsum() - c["pc"]
    h = c[c["truth"]].sort_values("pos").drop_duplicates("qid").set_index("qid")
    out = pd.DataFrame(index=sorted(tk))
    out["rank"] = h["pos"].reindex(out.index).fillna(0).astype(int)
    out["truth_pc"] = h["pc"].reindex(out.index).fillna(False).astype(bool)
    out["rank_nat"] = np.where(out["truth_pc"], 0, h["pos_nat"].reindex(out.index).fillna(0)).astype(int)
    out["m"] = np.where(out["truth_pc"], 0, h["pc_above"].reindex(out.index).fillna(0)).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="natural,cap30")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = pd.read_parquet(P / "talt/queries.parquet").set_index("qid")
    tk = {u: truth_keyset(s) for u, s in q["truth_smiles"].items()}
    cov = pd.read_parquet(P / "talt_pc/truth_pc.parquet", columns=["qid", "base_cov"]).set_index("qid")["base_cov"]
    cov = cov.reindex(sorted(tk)).astype(bool)
    slot = json.load(open(ROOT / "experiments/evidence/p010-g0/arith_talt.json"))["panels"]["T-alt"]["delta_slot"]
    rng = np.random.default_rng(0)
    base = {s: table(P / "aprime_talt", s, tk) for s in SEEDS}
    for s, t in base.items():
        assert not ((t["rank"] > 0) & ~cov).any(), "A' の T-alt で被覆外の分子に正解がある (自然被覆の除去を疑う)"
    rr_a = np.mean([rr(base[s]["rank"]) for s in SEEDS], 0)
    res = {"n": len(cov), "n_cov": int(cov.sum()), "aprime_mrr": float(rr_a.mean()), "slot_delta_arith": slot, "arms": {}}
    for v in a.variants.split(","):
        for arm in (f"talt_m1_{v}", f"talt_m1pc_{v}"):
            d = P / arm
            ts = {s: table(d, s, tk) for s in SEEDS}
            r_m = np.mean([rr(ts[s]["rank"]) for s in SEEDS], 0)
            dlt = r_m - rr_a
            o = {"mrr": float(r_m.mean()), "diff": float(dlt.mean()), "diff_ci": boot_ci(dlt, rng),
                 "coverage": float(np.mean([(ts[s]["rank"] > 0).mean() for s in SEEDS])),
                 "delta_cov": float(dlt[cov.to_numpy()].mean()), "delta_cov_ci": boot_ci(dlt[cov.to_numpy()], rng)}
            new = ~cov.to_numpy()
            o["g_per_uncovered_mol"] = float(r_m[new].mean())   # ベースライン被覆外の全分子の平均
            hit = r_m[new] > 0
            o["n_new_hit"] = int(hit.sum())                       # seed 平均で rr > 0 の分子
            o["g_per_new_hit"] = float(r_m[new][hit].mean()) if hit.any() else 0.0   # J (p010_j_summary) と同じ定義
            # 恒等式: 差 = (n_new_hit · g + n_cov · δ) / n
            assert abs(o["diff"] - (r_m[new][hit].sum() + dlt[cov.to_numpy()].sum() - rr_a[new].sum()) / len(dlt)) < 1e-9
            if "m1pc" not in arm:
                di, dr = [], []
                for s in SEEDS:
                    t, b = ts[s][cov], base[s][cov]
                    assert not t["truth_pc"].any(), "被覆内の分子の正解が PubChem の行から来ている (重複除去を疑う)"
                    ins = rr(t["rank_nat"] + t["m"]) * (t["rank_nat"] > 0) - rr(t["rank_nat"])
                    reo = rr(t["rank_nat"]) - rr(b["rank"])
                    tot = rr(t["rank"]) - rr(b["rank"])
                    assert np.allclose(ins + reo, tot), "δ_insert + δ_reorder ≠ δ (分解の配線を疑う)"
                    di.append(np.asarray(ins))
                    dr.append(np.asarray(reo))
                o["delta_insert"] = float(np.mean(di))
                o["delta_reorder"] = float(np.mean(dr))
                o["frac_cov_with_pc_above"] = float(np.mean([(ts[s][cov]["m"] > 0).mean() for s in SEEDS]))
                o["G1_close"] = bool(o["delta_cov"] <= slot and o["diff"] <= 0)
            res["arms"][arm] = o
    m1 = {v: res["arms"][f"talt_m1_{v}"]["mrr"] for v in a.variants.split(",")}
    res["choice"] = max(m1, key=m1.get)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
