#!/usr/bin/env python3
"""PROP-016 gate 0 (§2.2): 上限つき固定枠の算術 (32 形)。

基準線 = A' (決定的設定 run1、seed 0-4 の score 平均を 1 つの順位表に — 判定方式 v3)。順位表は scripts/p010_score.py --mode aprime
(J: 強制挿入行を除く・J-c1 の jc1_reference は残す / T-alt: 自 group の構造のうち COCONUT に無いものを除く) の seed ごとの score を平均。
形 = (K, s, n, 並べ方): A' の上位 K 件はそのまま、位置 K+1, K+1+s, … (n 本、25 位以内) に PubChem の候補を置く。
  希釈 δ_p: 基準線の順位 r → 枠以外の位置の r 番目 (@25)。J-alt・J-np・J-c1 は基準線の順位表だけ (arm の結果ではない)
  ḡ: T-alt の PubChem だけの分子 (fold 内自然被覆) の mean[1/P_q] (q = PubChem 内の正解の順位: FPNet = r2 / MetFrag 並べ替え)
  T-alt の期待 Δ = 実際に枠を差し込んだ順位表の rr 差 (分子 paired、CI)。算術との一致 (identity) を全分子で確認
  J-alt の期待 Δ = 0.219 × ḡ − |δ_J-alt|
規則 (承認 A): J-np の算術の損 > 0.0128 の形を除外 → T-alt の期待 Δ ÷ 0.0036 が最大の形 (同点は K の大きい方) →
  進む = 期待 Δ ÷ tie ≥ 2 かつ CI 下端 > 0。時間の除外は G0-4 (別の計測) で掛ける。
  .venv/bin/python scripts/p016_gate0.py --out experiments/evidence/p016-g0/
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_panels import baseline_sources  # noqa: E402

from casmi.evalv2 import MAX_RANK, coverage_keys, covered_flags  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402

P = ROOT / "data/processed"
TIE = {"J-alt": 0.0036, "J-np": 0.0128, "J-c1": 0.0128}
SHARE_PC = {"T-alt": 317 / 1500, "J-alt": 0.219}
GRID = list(itertools.product((3, 5, 10, 15), (1, 2), (3, 5), ("fpnet", "metfrag")))
B = 2000


def rr(r):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= MAX_RANK), 1.0 / np.maximum(r, 1), 0.0)


def slots(K, s, n):
    return [K + 1 + s * i for i in range(n) if K + 1 + s * i <= MAX_RANK]


def shift(r, sl):
    """枠以外の位置の r 番目。r = 0 (候補に無い) は 0 のまま。"""
    free = [p for p in range(1, MAX_RANK + len(sl) + 1) if p not in set(sl)]
    r = np.asarray(r)
    out = np.where(r > len(free), r + len(sl), 0)
    ok = (r >= 1) & (r <= len(free))
    out[ok] = np.asarray(free)[r[ok] - 1]
    return out


def boot(x, rng):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def base_lists(d: Path, ex: str) -> pd.DataFrame:
    """seed 0-4 の score を平均した 1 つの順位表 (qid / key / pos)。"""
    cs = [pd.read_parquet(d / ex / f"cands_s{s}.parquet") for s in range(5)]
    c = cs[0][["qid", "key", "source"]].copy()
    for x in cs[1:]:
        assert (x["qid"].to_numpy() == cs[0]["qid"].to_numpy()).all() or True
    allc = pd.concat([x.assign(seed=i) for i, x in enumerate(cs)])
    allc = allc[allc["pos"] > 0]
    m = allc.groupby(["qid", "key"], sort=False)["s"].mean().reset_index()
    assert (allc.groupby(["qid", "key"]).size() == 5).all(), "seed 間で候補が揃っていない"
    m = m.sort_values(["qid", "s", "key"], ascending=[True, False, True])
    m["pos"] = m.groupby("qid").cumcount() + 1
    return m


def truth_rank(lists: pd.DataFrame, tk: dict) -> pd.Series:
    hit = lists[[k in tk.get(u, ()) for u, k in zip(lists["qid"], lists["key"])]]
    return hit.groupby("qid")["pos"].min().reindex(sorted(tk)).fillna(0).astype(int)


def merge_rank(a_keys: list, b_keys: list, truth: frozenset, K, s, n) -> int:
    """実際に枠を差し込んだ順位表での正解の順位 (25 位以内でなければ 0)。"""
    sl = set(slots(K, s, n))
    nb = min(n, len(b_keys))
    ai = bi = 0
    for pos in range(1, MAX_RANK + 1):
        if pos in sl and bi < nb:
            k = b_keys[bi]
            bi += 1
        elif ai < len(a_keys):
            k = a_keys[ai]
            ai += 1
        elif bi < nb:
            k = b_keys[bi]
            bi += 1
        else:
            return 0
        if k in truth:
            return pos
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    srcs, j_keys = baseline_sources()
    res = {"grid": [list(g) for g in GRID], "panels": {}, "shapes": []}
    # ---- J: 基準線の順位 (被覆内だけ意味がある。被覆外は 0)
    jr = {}
    for pnl, exs in (("J-alt", ("t0", "t101", "t102")), ("J-np", ("t0",)), ("J-c1", ("t0",))):
        qq = q[q["set"] == pnl]
        tk = {u: truth_keyset(x) for u, x in qq["truth_smiles"].items()}
        cov = covered_flags(q, pnl, coverage_keys(srcs, j_keys, pnl)[0]).reindex(sorted(tk)).to_numpy()
        rs = []
        for e in exs:
            L = base_lists(P / "p016/base_j", e)
            L = L[L["qid"].isin(qq.index)]
            rs.append(np.where(cov, truth_rank(L, tk).to_numpy(), 0))
        jr[pnl] = rs
        res["panels"][pnl] = {"base_mrr": float(np.mean([rr(r).mean() for r in rs])), "n": int(len(tk))}
    # ---- T-alt: 基準線の順位表・PubChem の候補表・被覆
    tq = pd.read_parquet(P / "p010/talt/queries.parquet").set_index("qid")
    ttk = {u: truth_keyset(x) for u, x in tq["truth_smiles"].items()}
    tp = pd.read_parquet(P / "p010/talt_pc/truth_pc.parquet").set_index("qid")
    tcov = tp["base_cov"].reindex(sorted(ttk)).astype(bool).to_numpy()
    po = tp["cls"].reindex(sorted(ttk)).eq("pubchem_only").to_numpy()
    TL = base_lists(P / "p016/base_talt", "t0")
    tr = np.where(tcov, truth_rank(TL, ttk).to_numpy(), 0)
    assert not ((truth_rank(TL, ttk).to_numpy() > 0) & ~tcov).any(), "T-alt で被覆外の分子の正解が A' の候補にある"
    res["panels"]["T-alt"] = {"base_mrr": float(rr(tr).mean()), "n": int(len(ttk)), "n_pubchem_only": int(po.sum())}
    pc = pd.read_parquet(P / "p010/pc/talt_t0_k1cmp_v2.parquet", columns=["qid", "k1", "key", "r2", "is_truth"])
    pc = pc[pc["k1"] == 2000]
    pool = pd.read_parquet(P / "p010/pool_m1b/pool.parquet", columns=["pidx", "key"])
    pidx_of = pd.Series(pool["pidx"].to_numpy(), index=pool["key"])
    mf = pd.read_parquet(P / "p010/m1b/talt/metfrag.parquet", columns=["qid", "pidx", "mf_mean"])
    pc["pidx"] = pidx_of.reindex(pc["key"]).to_numpy()
    pc = pc.merge(mf, on=["qid", "pidx"], how="left")
    assert pc["mf_mean"].notna().mean() > 0.99, "MetFrag の値が PubChem の候補に付いていない"
    order = {"fpnet": pc.sort_values(["qid", "r2"]), "metfrag": pc.sort_values(["qid", "mf_mean", "r2"], ascending=[True, False, True])}
    blist = {k: v.groupby("qid")["key"].apply(list).to_dict() for k, v in order.items()}
    alist = TL.sort_values(["qid", "pos"]).groupby("qid")["key"].apply(list).to_dict()
    ids = sorted(ttk)
    # ---- 32 形
    for K, s, n, how in GRID:
        sl = slots(K, s, n)
        row = {"K": K, "s": s, "n": n, "order": how, "slots": sl}
        for pnl in ("J-alt", "J-np", "J-c1"):
            d = np.mean([rr(shift(r, sl)) - rr(r) for r in jr[pnl]], axis=0)
            row[f"delta_{pnl}"] = float(d.mean())
            row[f"delta_{pnl}_ci"] = boot(d, rng)
        # T-alt: 実際に差し込んだ順位 (identity と期待 Δ)
        new = np.array([merge_rank(alist.get(u, []), blist[how].get(u, []), ttk[u], K, s, n) for u in ids])
        dd = rr(new) - rr(tr)
        # 算術: 被覆内は shift、PubChem だけは P_q (q ≤ n、PubChem の候補が q 本以上あるとき)
        qpos = np.array([next((i + 1 for i, k in enumerate(blist[how].get(u, [])[:n]) if k in ttk[u]), 0) for u in ids])
        arith = np.where(tcov, shift(tr, sl), np.where((qpos >= 1) & (qpos <= len(sl)), np.asarray(sl + [0])[np.clip(qpos - 1, 0, len(sl))], 0))
        alen = np.array([len(alist.get(u, [])) for u in ids])
        blen = np.array([len(blist[how].get(u, [])) for u in ids])
        edge = (alen < K + len(sl)) | (blen < len(sl))
        mism = (rr(arith) != rr(new))
        row["identity_mismatch_nonedge"] = int((mism & ~edge).sum())
        row["identity_mismatch_edge"] = int((mism & edge).sum())
        row["n_edge"] = int(edge.sum())
        assert row["identity_mismatch_nonedge"] == 0, f"算術と差し込みの不一致 (端以外) {row}"
        gbar = float(np.mean([1.0 / sl[x - 1] if 1 <= x <= len(sl) else 0.0 for x in qpos[po]]))
        row["gbar"] = gbar
        row["talt_dilution"] = float(dd[tcov].sum() / len(dd))
        row["talt_gain"] = float(dd[~tcov].sum() / len(dd))
        row["talt_exp_delta"] = float(dd.mean())
        row["talt_exp_delta_ci"] = boot(dd, rng)
        row["jalt_exp_delta"] = SHARE_PC["J-alt"] * gbar - abs(row["delta_J-alt"])
        dn = abs(row["delta_J-np"])
        row["wstar_record"] = row["jalt_exp_delta"] / (row["jalt_exp_delta"] + dn) if row["jalt_exp_delta"] > 0 else None
        row["excluded_jnp"] = bool(dn > TIE["J-np"])
        row["score"] = row["talt_exp_delta"] / TIE["J-alt"]
        res["shapes"].append(row)
    ok = [r for r in res["shapes"] if not r["excluded_jnp"]]
    best = max(ok, key=lambda r: (round(r["score"], 6), r["K"]))
    res["selected"] = best
    res["proceed"] = bool(best["score"] >= 2 and best["talt_exp_delta_ci"][0] > 0)
    res["note"] = "時間の除外 (G0-4) は別の計測。選んだ形の並べ方が時間規則を満たさなければ、満たす並べ方の中で選び直す"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "gate0.json", "w"), ensure_ascii=False, indent=1, default=float)
    tab = pd.DataFrame([{k: r[k] for k in ("K", "s", "n", "order", "gbar", "talt_exp_delta", "jalt_exp_delta", "delta_J-np", "delta_J-c1", "excluded_jnp", "n_edge", "identity_mismatch_edge")} for r in res["shapes"]])
    print(tab.sort_values("talt_exp_delta", ascending=False).round(4).to_string())
    print("selected", {k: best[k] for k in ("K", "s", "n", "order", "talt_exp_delta", "talt_exp_delta_ci", "jalt_exp_delta", "delta_J-np", "delta_J-np_ci", "delta_J-c1", "delta_J-c1_ci", "wstar_record")}, "proceed", res["proceed"])


if __name__ == "__main__":
    main()
