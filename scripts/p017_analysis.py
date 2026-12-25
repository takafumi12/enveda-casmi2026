#!/usr/bin/env python3
"""PROP-017 §6-7 の考察用の算術 (考察レビュー B1・B2・B4・R2・R5): evidence に分子ごとの表と要約を残す。

1. J-alt t0 の分子ごとの表 (正解が PubChem の表にある分子): 正解の r2 / R1 の ranker 内の順位 / R0・R1 で差し込んだ 5 本の中の位置 /
   上位 50 本の中で正解と同じ重原子組成の候補の数 (異性体) と、そのうち ranker で正解より上の数 
   → 取り返し率を 3 つの物差しで (換算した天井・分子数・位置 4)、届かなかった分子の層別
2. ranker の gain (seed 5 本の平均) と T-alt の ablation (scripts/p017_r1.py --tag talt_no*) の表
3. 混合の天井 (K0 = 3、T-alt): A' の被覆内は基準線のまま (PubChem を下に置く)、PubChem だけの分子は正解を K0 + q 位に置く最良の
   置き方。q = PubChem 内の正解の順位 — FPNet 順 (R0 基準) と R1 の ranker 順 (R1 基準) の 2 通り
4. LB の paired SE を本 arm の分子ごとの差から出し直す (R0 と R1 は ranker の版が同じ) + 予測 2 通りと「全部 timsTOF 参照あり」のシナリオ
5. 層ごとの利得を PubChem だけの分子の数で割る (露出と質の分離)
出力: experiments/evidence/p017-judge/analysis.json・mol_t0.parquet、experiments/evidence/p017-g0/merge_ceiling.json
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p017_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p016_gate0 import rr, shift, slots  # noqa: E402
from test_like_weight import layers, predict  # noqa: E402

from casmi.pubchem import heavy_formula  # noqa: E402
from casmi.pubchem_rank import pc_features  # noqa: E402

P = ROOT / "data/processed"
D = P / "p017/data"
EVJ = ROOT / "experiments/evidence/p017-judge"
EVG = ROOT / "experiments/evidence/p017-g0"
M = 50
W = 0.10


def hf(smi):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    return heavy_formula(m) if m is not None else None


def ranker_order(pc: pd.DataFrame, feats, models) -> pd.DataFrame:
    f = pc_features(pc)
    f = f[f["r2"] <= M].copy()
    f["sc"] = np.mean([b.predict(f[feats].to_numpy(np.float32), num_threads=4) for b in models], 0)
    f = f.sort_values(["qid", "sc", "r2"], ascending=[True, False, True])
    f["rk"] = f.groupby("qid").cumcount() + 1
    return f


def inserted_pos(path, ids, tkey):
    a = pd.read_parquet(path)
    a = a[(a["source"] == "pubchem") & a["qid"].isin(ids)].sort_values(["qid", "pos"])
    a["j"] = a.groupby("qid").cumcount() + 1
    hit = a[[tkey[u] == k for u, k in zip(a["qid"], a["key"])]].set_index("qid")["j"]
    return hit.reindex(ids).fillna(0).astype(int)


def main():
    feats = json.load(open(EVG / "features.json"))["frozen"]["pc"]
    models = [lgb.Booster(model_file=str(P / f"p017/ranker/r1_m{M}_s{s}.txt")) for s in range(5)]
    res = {}
    # ---- 1. J-alt t0 の分子ごとの表
    q = pd.read_parquet(D / "jt0_q.parquet")
    pc = pd.read_parquet(D / "jt0_pc.parquet")
    ja = q.index[q["set"] == "J-alt"]
    pc = pc[pc["qid"].isin(ja)]
    tr = pc[pc["is_truth"]]
    tkey = dict(zip(tr["qid"], tr["key"]))
    ids = sorted(tkey)
    ro = ranker_order(pc, feats, models)
    t = pd.DataFrame(index=ids)
    t["truth_r2"] = tr.set_index("qid")["r2"].reindex(ids)
    t["truth_rk"] = ro[ro["is_truth"]].set_index("qid")["rk"].reindex(ids)          # r2 > 50 なら NaN (ranker の外)
    t["pos_r0"] = inserted_pos(P / "p016/judge/arm/t0/cands_s0.parquet", ids, tkey)
    t["pos_r1"] = inserted_pos(P / "p017/judge/s_all/t0/cands_s0.parquet", ids, tkey)
    top = pc[pc["r2"] <= M]
    fm = {s: hf(s) for s in top["smiles"].unique()}
    top = top.assign(hf=top["smiles"].map(fm))
    thf = top[top["is_truth"]].set_index("qid")["hf"]
    t["n_isomer_top50"] = [int(((top["qid"] == u) & (top["hf"] == thf.get(u)) & ~top["is_truth"]).sum()) for u in ids]
    rk = ro.assign(hf=ro["smiles"].map(fm))
    t["n_isomer_above_truth"] = [int(((rk["qid"] == u) & (rk["hf"] == thf.get(u)) & ~rk["is_truth"] & (rk["rk"] < t.at[u, "truth_rk"])).sum())
                                 if np.isfinite(t.at[u, "truth_rk"]) else -1 for u in ids]
    EVJ.mkdir(parents=True, exist_ok=True)
    t.reset_index(names="qid").to_parquet(EVJ / "mol_t0.parquet", index=False)
    reach = t["truth_r2"] <= M
    n0, n1 = int((t["pos_r0"] > 0).sum()), int((t["pos_r1"] > 0).sum())
    p40, p41 = int((t["pos_r0"] == 1).sum()), int((t["pos_r1"] == 1).sum())
    unreached = t[reach & (t["pos_r1"] == 0)]
    res["jalt_t0"] = {
        "n_truth_in_list": len(t), "n_truth_top50": int(reach.sum()), "in5_r0": n0, "in5_r1": n1, "pos4_r0": p40, "pos4_r1": p41,
        "recovery": {"converted_ceiling": round(0.0048 / (0.0255 * 0.219 / 0.211), 3),
                     "molecules_in5": round((n1 - n0) / (int(reach.sum()) - n0), 3),
                     "position4": round((p41 - p40) / (int(reach.sum()) - p40), 3)},
        "unreached_top50": {"n": len(unreached),
                            "truth_r2": unreached["truth_r2"].describe().round(1).to_dict(),
                            "with_isomer_above": int((unreached["n_isomer_above_truth"] > 0).sum()),
                            "isomer_above_median": float(unreached["n_isomer_above_truth"].median())},
        "reached_new": int(((t["pos_r0"] == 0) & (t["pos_r1"] > 0)).sum()), "lost": int(((t["pos_r0"] > 0) & (t["pos_r1"] == 0)).sum()),
    }
    # ---- 2. gain と ablation
    imp = np.mean([m.feature_importance("gain") for m in models], 0)
    res["gain_importance"] = {f: round(float(x), 1) for f, x in sorted(zip(feats, imp), key=lambda z: -z[1])}
    abl = {}
    for tag in ("talt", "talt_nomf", "talt_nogap2", "talt_nosim"):
        p = EVG / f"r1_{tag}.json"
        if p.exists():
            r = json.load(open(p))
            abl[tag] = {"drop": r.get("drop"), **{k: r["m"]["50"][k] for k in ("delta_r1_r0", "ci", "floor_sd")}}
    res["talt_ablation"] = abl
    # ---- 3. 混合の天井 (K0 = 3、T-alt)
    tq = pd.read_parquet(D / "talt_q.parquet")
    tid = sorted(tq.index)
    ta = pd.read_parquet(D / "talt_a.parquet")
    tp = pd.read_parquet(D / "talt_pc.parquet")
    r = ta[ta["is_truth"]].groupby("qid")["pos"].min().reindex(tid).fillna(0).astype(int).to_numpy()
    q_fp = tp[tp["is_truth"]].groupby("qid")["r2"].min().reindex(tid).fillna(0).astype(int).to_numpy()
    tro = ranker_order(tp, feats, models)
    q_rk = tro[tro["is_truth"]].groupby("qid")["rk"].min().reindex(tid).fillna(0).astype(int).to_numpy()
    base = rr(r)
    sl = slots(3, 2, 5)

    def fixed(qv):
        pcv = np.where((qv >= 1) & (qv <= 5), 1 / np.array(sl + [1])[np.clip(qv - 1, 0, 5)], 0)
        return np.where(r > 0, rr(shift(r, sl)), pcv)

    r0, r1 = fixed(q_fp), fixed(q_rk)
    mc = {"definition": "被覆内 = 基準線の rr (PubChem は正解の下)、PubChem だけ = 1/(K0 + q) (q ≤ n_max)。端の分子の前詰めは算術に入れない (R0 − base は gate 0 の実測 +0.0142 に対して +0.0123)",
          "r0_minus_base": round(float((r0 - base).mean()), 4), "r1_minus_r0_arith": round(float((r1 - r0).mean()), 4)}
    for K0 in (1, 3):
        for nm in (5, 10):
            for nmq, qv, ref in (("fpnet_vs_r0", q_fp, r0), ("ranker_vs_r1", q_rk, r1)):
                orc = np.where(r > 0, base, np.where((qv >= 1) & (qv <= nm), 1 / (K0 + qv), 0))
                mc[f"K0={K0},n_max={nm},{nmq}"] = round(float((orc - ref).mean()), 4)
    json.dump(mc, open(EVG / "merge_ceiling.json", "w"), ensure_ascii=False, indent=1)
    res["merge_ceiling"] = mc
    # ---- 4. LB の paired SE (本 arm の分子ごとの差) と予測
    st = json.load(open(ROOT / "experiments/strata/p017-judge.json"))["panels"]
    da, dc = np.array(st["J-alt"]["mol"]["d"]), np.array(st["J-c1"]["mol"]["d"])
    sd = float(np.sqrt((1 - W) * da.var() + W * dc.var() + W * (1 - W) * (da.mean() - dc.mean()) ** 2))
    L = layers()
    md = {k: (st[k]["mol"]["qid"], st[k]["mol"]["d"]) for k in ("J-alt", "J-c1")}
    tl = predict(md, ("tims_ref", "np_cat"), W, L=L)
    wref = {c["cell"]: c["w_jnp"] for c in tl["cells"] if c["cell"].startswith("timsTOF")}
    tot = sum(wref.values())
    allref = predict(md, ("tims_ref", "np_cat"), W, L=L, fixed_weights={k: v / tot for k, v in wref.items()})
    f_read = 0.9 * 0.28 * float(da.mean())
    obs = 0.282 - 0.280
    res["lb"] = {"sd_per_mol_mix": round(sd, 4), "se": {f"n{n}": round(sd / np.sqrt(n), 4) for n in (100, 130, 200, 400)},
                 "pred_test_like": tl["dlb_test_like"], "pred_test_like_ci": tl["dlb_test_like_ci"],
                 "pred_f_reading": round(f_read, 4), "f_reading_formula": "ΔLB = 0.9 × f × ΔJ-alt (+ 0.1 × ΔJ-c1 = 0、希釈 0) — p016_lb_decomp の f (利得の比) と同じ式で、R1 は希釈も J-c1 の差も 0",
                 "pred_all_tims_ref": allref["dlb_test_like"], "obs": obs,
                 "z_vs_test_like": {f"n{n}": round((obs - tl["dlb_test_like"]) / (sd / np.sqrt(n)), 2) for n in (100, 400)},
                 "z_vs_f_reading": {f"n{n}": round((obs - f_read) / (sd / np.sqrt(n)), 2) for n in (100, 400)},
                 "readings_gap_in_se": {f"n{n}": round((tl["dlb_test_like"] - f_read) / (sd / np.sqrt(n)), 2) for n in (100, 400)}}
    # ---- 5. 層ごと: 利得 / PubChem だけの分子 (露出と質)
    tp2 = pd.read_parquet(P / "p010/truth_pc_v2/truth_pc.parquet").set_index("qid")
    po = tp2["cls"].eq("pubchem_only")
    Lj = L.loc[st["J-alt"]["mol"]["qid"]]
    cell = (Lj["tims_ref"].astype(str) + "|" + Lj["np_cat"].astype(str)).to_numpy()
    dser = pd.Series(da, index=st["J-alt"]["mol"]["qid"])
    rows = []
    for c in sorted(set(cell)):
        u = dser.index[cell == c]
        npo = int(po.reindex(u).fillna(False).sum())
        rows.append({"cell": c, "n": len(u), "n_pubchem_only": npo, "share_pubchem_only": round(npo / len(u), 3),
                     "d_mean": round(float(dser[u].mean()), 4), "d_per_pubchem_only": round(float(dser[u].sum() / max(npo, 1)), 4)})
    res["cells"] = rows
    json.dump(res, open(EVJ / "analysis.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
