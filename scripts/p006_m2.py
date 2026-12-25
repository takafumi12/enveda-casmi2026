#!/usr/bin/env python3
"""PROP-006 §2.3 M2 (別リスト差し込み): 枠の規則を tuning 側 (学習 fold 4、§2.4 fold 内自然被覆) で選び、J panel の候補表を書く。

入力:
  A の順位表 (M0) = p006_a_lists の a_lists/{抽出}/s{seed}.parquet
  PubChem 別リスト = p006_rank_gate --mode all の rank_gate_all_{抽出}.parquet (lst_keys / lst_smiles / lst_fp / lst_mf)
規則 (grid):
  並べ方 order ∈ {fp, mf@K, rs@K}: 別リスト上位 K を MetFrag 平均 / (FPNet 順位 + MetFrag 順位) で並べ替え
  gate: 分子の lib_max (A の候補の最大) < τ のときだけ差し込む
  枠: 位置 s, s+d, …, n 本 (≤ 25)。A の項目は枠以外の位置に順に詰め、25 位で切る
選択 (B3): tuning 側で「既存被覆分子 (fold 内自然被覆) の MRR 変化 δ ≥ −0.0030」を満たす中で差 (利得 + 希釈) 最大。
J panel は選んだ 1 規則でだけ候補表を書く (J-alt を見るのは 1 回 — §3)。
出力:
  --out/tuning_grid.parquet・selected_rule.json
  data/processed/p006/m2_cands/{抽出}/s{seed}.parquet (eval_panels の --arm 入力、source = pubchem / A の source)
  data/processed/p006/pubchem_keys.parquet (eval_panels の --extra-source、key 列)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.evalv2 import rr_from_rank  # noqa: E402

WORK = Path(os.environ.get("P006_WORK", ROOT / "data/processed/p006"))
KS = (25, 50, 100, 200)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, np.inf)
STARTS = (1, 2, 3, 4, 6, 11)
STEPS = (1, 2, 3, 5)
NS = (1, 2, 3, 5, 8)
SEEDS = (0, 1, 2, 3, 4)
DELTA_MIN = -0.0030
SUF = ""


def order_lists(rg: pd.DataFrame, order: str) -> dict:
    """qid → 並べ替えた別リスト (key の list)。"""
    out = {}
    if order == "fp":
        return dict(zip(rg["qid"], [list(k) for k in rg["lst_keys"]]))
    kind, K = order[:2], int(order[3:])
    for qid, keys, mf in zip(rg["qid"], rg["lst_keys"], rg["lst_mf"]):
        keys, mf = list(keys), np.asarray(mf, float)
        n = min(K, len(keys))
        fr = np.arange(n)
        o_mf = np.lexsort((fr, -mf[:n]))
        if kind == "mf":
            o = o_mf
        else:
            mr = np.empty(n)
            mr[o_mf] = fr
            o = np.lexsort((fr, fr + mr))
        out[qid] = [keys[i] for i in o] + keys[n:]
    return out


def slots(s, d, n):
    return [x for x in range(s, s + d * n, d) if x <= 25][:n]


def final_rank(p_a: np.ndarray, j_pc: np.ndarray, n_pc: np.ndarray, gate: np.ndarray, S: list, n_a: np.ndarray) -> np.ndarray:
    """A での正解順位 p_a (0 = 無し)、別リストでの正解位置 j_pc (0 = 無し)、別リストの長さ n_pc → 差し込み後の順位 (0 = 無し)。"""
    r = p_a.copy()
    m = np.minimum(len(S), n_pc)                        # 使う枠の数
    Sarr = np.array(S + [10 ** 6])
    # A の項目: p 番目は「枠以外の p 番目の位置」へ
    pos = p_a.copy()
    for k in range(len(S)):
        use = gate & (k < m) & (pos > 0) & (Sarr[k] <= pos)
        pos = np.where(use, pos + 1, pos)
    r = np.where(gate & (p_a > 0), pos, r)
    # 別リストの項目: j 番目 (j ≤ 使う枠の数) は j 番目の枠へ
    from_pc = gate & (j_pc >= 1) & (j_pc <= m)
    # A が枠より短いときは詰める (write 段の merge と同じ)
    r = np.where(from_pc, np.minimum(Sarr[np.clip(j_pc - 1, 0, len(S))], n_a + j_pc), r)
    return r


def truth_pos_in(lists: dict, qids, truth_keys: dict) -> np.ndarray:
    out = []
    for q in qids:
        lst = lists.get(q, [])
        tk = truth_keys[q]
        out.append(next((i + 1 for i, k in enumerate(lst) if k in tk), 0))
    return np.array(out)


def molecule_table(ex: str, qids, tp: pd.DataFrame) -> dict:
    """抽出 ex の分子表: seed ごとの A 順位、lib_max、別リスト。"""
    rg = pd.read_parquet(WORK / f"rank_gate_all_{ex}{SUF}.parquet")
    al = {s: pd.read_parquet(WORK / "a_lists" / ex / f"s{s}.parquet") for s in SEEDS}
    tk = dict(zip(tp["qid"], [set(k) for k in tp["truth_keys"]]))
    p_a = {}
    for s, d in al.items():
        d = d[d["qid"].isin(qids) & d["key"].notna()]
        hit = d[[k in tk[q] for q, k in zip(d["qid"], d["key"])]]
        p_a[s] = hit.groupby("qid")["pos"].min().reindex(qids).fillna(0).astype(int).to_numpy()
    lib = al[0].groupby("qid")["lib_max"].max().reindex(qids).fillna(0).to_numpy()
    n_a = al[0][al[0]["pos"] > 0].groupby("qid").size().reindex(qids).fillna(0).astype(int).to_numpy()
    return {"rg": rg, "al": al, "p_a": p_a, "lib": lib, "tk": tk, "n_a": n_a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="tune", choices=["tune", "write"])
    ap.add_argument("--kmax", type=int, required=True, help="p006_rank_gate の --kmax (実行時間だけで選んだ K)")
    a = ap.parse_args()
    global KS, SUF
    KS = tuple(k for k in KS if k <= a.kmax)
    SUF = "" if a.kmax == 200 else f"_k{a.kmax}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tp = pd.read_parquet(WORK / "truth_pc.parquet")
    tp["grp"] = np.where(tp["set"] == "train", "train_f" + tp["fold"].astype(str), tp["set"])
    if a.stage == "tune":
        tq = tp[(tp["grp"] == "train_f4") & tp["cls"].isin(["base", "pubchem_only"])]
        qids = tq["qid"].tolist()
        mt = molecule_table("t0", qids, tp)
        base = (tq["cls"] == "base").to_numpy()
        new = (tq["cls"] == "pubchem_only").to_numpy()
        n_all = int((tp["grp"] == "train_f4").sum())   # 分母 = fold 4 の全分子 (nowhere は両 arm 0 点)
        rows = []
        orders = ["fp"] + [f"{k}@{K}" for k in ("mf", "rs") for K in KS]
        for order in orders:
            lists = order_lists(mt["rg"][mt["rg"]["qid"].isin(qids)], order)
            j_pc = truth_pos_in(lists, qids, mt["tk"])
            n_pc = np.array([len(lists.get(q, [])) for q in qids])
            for tau, s, d, n in itertools.product(TAUS, STARTS, STEPS, NS):
                S = slots(s, d, n)
                if len(S) < n or (n == 1 and d != 1):
                    continue
                gate = mt["lib"] < tau
                dd, dl, gn = [], [], []
                for sd in SEEDS:
                    pa = mt["p_a"][sd]
                    r0 = np.where(base, pa, 0)
                    r1 = final_rank(r0, np.where(new, j_pc, 0), n_pc, gate, S, mt["n_a"])
                    x = rr_from_rank(r1) - rr_from_rank(r0)
                    dd.append(x.sum() / n_all)
                    dl.append(x[base].mean())
                    gn.append(x[new].mean())
                rows.append({"order": order, "tau": tau, "start": s, "step": d, "n": n, "slots": S,
                             "diff": float(np.mean(dd)), "delta_cov": float(np.mean(dl)), "g_new": float(np.mean(gn)),
                             "gate_open": float(gate.mean())})
        grid = pd.DataFrame(rows)
        grid.to_parquet(out / "tuning_grid.parquet", index=False)
        ok = grid[grid["delta_cov"] >= DELTA_MIN]
        best = ok.sort_values(["diff", "n", "start"], ascending=[False, True, False]).iloc[0].to_dict()
        best["slots"] = list(best["slots"])
        best = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best.items()}
        # 選んだ規則の fold 4 の窓の大きさ別 (PubChem 窓の件数の四分位) の利得・希釈 (司令指示: tuning 側の窓は J-alt より大きい)
        lists = order_lists(mt["rg"][mt["rg"]["qid"].isin(qids)], best["order"])
        j_pc = truth_pos_in(lists, qids, mt["tk"])
        n_pc = np.array([len(lists.get(q, [])) for q in qids])
        gate = mt["lib"] < best["tau"]
        xs = []
        for sd in SEEDS:
            r0 = np.where(base, mt["p_a"][sd], 0)
            r1 = final_rank(r0, np.where(new, j_pc, 0), n_pc, gate, best["slots"], mt["n_a"])
            xs.append(rr_from_rank(r1) - rr_from_rank(r0))
        x = np.mean(xs, 0)
        wn = tq["pc_window_n"].to_numpy()
        qb = np.quantile(wn, [0, .25, .5, .75, 1])
        strata = []
        for i in range(4):
            m = (wn >= qb[i]) & ((wn < qb[i + 1]) if i < 3 else (wn <= qb[i + 1]))
            strata.append({"window_lo": float(qb[i]), "window_hi": float(qb[i + 1]), "n_base": int((m & base).sum()),
                           "n_new": int((m & new).sum()),
                           "g_new": float(x[m & new].mean()) if (m & new).any() else None,
                           "delta_cov": float(x[m & base].mean()) if (m & base).any() else None})
        ja_w = tp.loc[tp["grp"] == "J-alt", "pc_window_n"]
        res_w = {"tuning_window_median": float(np.median(wn)), "J-alt_window_median": float(ja_w.median()),
                 "strata": strata}
        res = {"window_strata": res_w, "selected": best, "n_tuning_mol": n_all, "n_base": int(base.sum()), "n_new": int(new.sum()),
               "n_rules": len(grid), "n_feasible": len(ok), "constraint": f"delta_cov >= {DELTA_MIN}",
               "top10": ok.sort_values("diff", ascending=False).head(10).assign(slots=lambda x: x["slots"].map(list))
               .to_dict("records")}
        json.dump(res, open(out / "selected_rule.json", "w"), ensure_ascii=False, indent=1, default=float)
        print(json.dumps(res["selected"], ensure_ascii=False), res["n_feasible"], "/", res["n_rules"])
        return
    # ---- write: 選んだ規則で J panel の候補表
    rule = json.load(open(out / "selected_rule.json"))["selected"]
    S = list(rule["slots"])
    keys_out = set()
    for ex in ("t0", "t101", "t102"):
        rg = pd.read_parquet(WORK / f"rank_gate_all_{ex}{SUF}.parquet")
        rg = rg[rg["set"].str.startswith("J-")]
        lists = order_lists(rg, rule["order"])
        smi_of = {}
        for qid, ks, ss in zip(rg["qid"], rg["lst_keys"], rg["lst_smiles"]):
            smi_of.update(zip(ks, ss))
        for sd in SEEDS:
            al = pd.read_parquet(WORK / "a_lists" / ex / f"s{sd}.parquet")
            al = al[al["qid"].str.startswith("J-")]
            lib = al.groupby("qid")["lib_max"].max().fillna(0)
            parts = []
            for qid, d in al.groupby("qid", sort=True):
                d = d.sort_values("pos")
                if d["pos"].iloc[0] == 0:          # 窓内候補 0 (A 側) の行はそのまま
                    a_items = []
                else:
                    a_items = list(zip(d["key"], d["source"]))
                pc = lists.get(qid, [])
                if lib.get(qid, 0) < rule["tau"] and pc:
                    m = min(len(S), len(pc))
                    use = set(S[:m])
                    merged, ai, pcq = [], 0, list(pc[:m])
                    p = 0
                    while ai < len(a_items) or pcq:
                        p += 1
                        if (p in use or ai >= len(a_items)) and pcq:   # A が尽きたら残りの枠は詰める
                            merged.append((pcq.pop(0), "pubchem"))
                        else:
                            merged.append(a_items[ai])
                            ai += 1
                    assert len(merged) == len(a_items) + m
                    keys_out.update(pc[:m])
                else:
                    merged = a_items
                if not merged:
                    parts.append(pd.DataFrame({"qid": [qid], "key": [None], "pos": [0], "source": ["train_folds"]}))
                    continue
                parts.append(pd.DataFrame({"qid": qid, "key": [k for k, _ in merged],
                                           "pos": np.arange(1, len(merged) + 1), "source": [s for _, s in merged]}))
            c = pd.concat(parts, ignore_index=True)
            assert not c.groupby("qid")["key"].apply(lambda x: x.dropna().duplicated().any()).any(), "key 重複"
            od = WORK / "m2_cands" / ex
            od.mkdir(parents=True, exist_ok=True)
            c.to_parquet(od / f"s{sd}.parquet", index=False)
            print(ex, sd, f"分子 {c['qid'].nunique():,} / pubchem 行 {(c['source'] == 'pubchem').sum():,}", flush=True)
    # 被覆の判定用: PubChem にある正解 key (正解の質量窓で見つかったもの) + 差し込んだ key
    pk = set(keys_out)
    for ks, ok in zip(tp["truth_keys"], tp["pc_in_truth_mass"]):
        if ok:
            pk.update(ks)
    pd.DataFrame({"key": sorted(pk)}).to_parquet(WORK / "pubchem_keys.parquet", index=False)


if __name__ == "__main__":
    main()
