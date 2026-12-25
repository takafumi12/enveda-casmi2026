#!/usr/bin/env python3
"""PROP-038 gate の採点: FP 単独の MRR@25 (p024_g0_score と同じ: 正解行の fp_ll_mean_rk の最小、25 位以内で 1/rank、分母 = panel の全分子)。

arm = data/processed/p038/feat_<arm>/features_molecule.parquet (experiments/evidence/p038-g0/feat.sh の出力)。
事前固定の規則 (§3): 主 Δ = Fs7D_<D> − F の J-alt。G-a 点推定 ≥ 0.012 かつ CI 下端 > 0 / G-b J-np・J-e180 の CI 上端 > 0 /
G-c Δ ≥ 2 × 床 (床 = max(|Δ_D0s0 − Δ_D0s1|, |MRR(F_s7) − MRR(F_s17)|)、J-alt) / 前提 = identity control 3・4。
副: 層 (query_lib gnps / 非 gnps・学習の兄弟 (正解と fold 0-4 構造の ECFP4 2048 最大 Tc)・正イオンの有無)・Spearman・RRF (1/(3+r))・
Tc (PROP-036 と同じ: 分子の確率 = spectrum の sigmoid 平均、閾値 0.2/0.4、6,930 bit 中の ECFP4-4096 部分 vs 正解の ECFP4-4096 全体)。
出力: experiments/evidence/p038-g0/{gate.json, per_molecule.parquet, sibling_tc.parquet (キャッシュ)}

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p038_score.py --d d0s0 [--floor-d d0s1]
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
from casmi.evalv2 import boot_ci  # noqa: E402
from casmi.fp import tanimoto_matrix  # noqa: E402

P = ROOT / "data/processed/p038"
OUT = ROOT / "experiments/evidence/p038-g0"
SETS = ["J-alt", "J-np", "J-c1", "J-e180"]
THR = 0.012
q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")


def feat(arm, cols=("qid", "is_truth", "fp_ll_mean_rk")):
    p = P / f"feat_{arm}/features_molecule.parquet"
    f = pd.read_parquet(p, columns=list(cols))
    assert len(f) > 0 and f["is_truth"].any(), f"空の特徴表: {p}"
    return f


def rr_of(arm):
    f = feat(arm)
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    return pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)


def rank_of(arm):
    return feat(arm)[lambda d: d["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()


def rrf(a, b):
    """fp_ll の順位の RRF (1/(3+r)、p027 と同じ)。同点は悲観的 (min でなく max の順位)。"""
    cols = ["qid", "pidx", "is_truth", "fp_ll_mean"]
    A, B = feat(a, cols), feat(b, cols)
    m = A.merge(B[["qid", "pidx", "fp_ll_mean"]], on=["qid", "pidx"], suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(A) == len(B)
    ra = m.groupby("qid")["fp_ll_mean_a"].rank(ascending=False, method="min")
    rb = m.groupby("qid")["fp_ll_mean_b"].rank(ascending=False, method="min")
    m["s"] = 1 / (3 + ra) + 1 / (3 + rb)
    m["rk"] = m.groupby("qid")["s"].rank(ascending=False, method="max")
    t = m[m["is_truth"]].groupby("qid")["rk"].min()
    return pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)


def sibling_tc():
    """J の正解と学習 fold 0-4 の構造の ECFP4 (pool_v1 の 2048 bit) 最大 Tanimoto。キャッシュ。"""
    c = OUT / "sibling_tc.parquet"
    if c.exists():
        return pd.read_parquet(c).set_index("qid")["nn_tc"]
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "metric_key", "fold"])
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key"])
    fp = np.load(ROOT / "data/processed/candidate_db/pool_v1/fp.npy")
    k2p = pd.Series(np.arange(len(pool)), index=pool["key"]).groupby(level=0).first()
    trk = g.loc[g["fold"].isin(list("01234")), "metric_key"].dropna().unique()
    tp = k2p.reindex(trk).dropna().astype(np.int64).to_numpy()
    assert len(tp) > 250_000, len(tp)
    TR = fp[tp]
    jq = q[q["set"].isin(SETS)]
    gk = g.drop_duplicates("group_id").set_index("group_id")["metric_key"]
    jp = k2p.reindex(gk.reindex(jq["group_id"]).to_numpy()).to_numpy()
    out = np.full(len(jq), np.nan)
    ok = np.isfinite(jp)
    A = fp[jp[ok].astype(np.int64)]
    res = np.zeros(len(A))
    for s in range(0, len(A), 64):
        res[s:s + 64] = np.max([tanimoto_matrix(A[s:s + 64], TR[c0:c0 + 50000]).max(1) for c0 in range(0, len(TR), 50000)], 0)
    out[ok] = res
    d = pd.DataFrame({"qid": jq.index, "nn_tc": out})
    d.to_parquet(c, index=False)
    return d.set_index("qid")["nn_tc"]


def tc_table(arms):
    """PROP-036 の Tc: 分子の確率 = spectrum の sigmoid 平均 (D 単独は D のある行だけ)、ECFP4-4096 部分を閾値で 2 値化。"""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    bits = np.load(ROOT / "data/processed/kaggle_assets/casmi26-p017/fp_bits.npy")
    sel = np.where(bits < 4096)[0]
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    jq = q[q["set"].isin(SETS)]
    truth = {}
    for qid, smi in jq["truth_smiles"].items():
        m = Chem.MolFromSmiles(smi)
        v = np.zeros(4096, np.float32)
        if m is not None:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096), v)
        truth[qid] = v
    rows = []
    for arm, path, only_d in arms:
        L = np.load(path, mmap_mode="r")
        for qid in jq.index:
            ix = pos[qid]
            lg = np.asarray(L[ix][:, sel], np.float32)
            if only_d:
                lg = lg[np.abs(lg).sum(1) > 0]
                if len(lg) == 0:
                    continue
            p = (1 / (1 + np.exp(-np.clip(lg, -60, 60)))).mean(0)
            t = truth[qid]
            r = {"qid": qid, "arm": arm}
            for th in (0.2, 0.4):
                c = np.zeros(4096, np.float32)
                c[bits[sel]] = (p >= th)
                i = float((c * t).sum())
                r[f"tc@{th}"] = i / max(1.0, float(c.sum() + t.sum() - i))
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", required=True, help="val で選んだ D の tag (例 d0s0 / d1s0)")
    ap.add_argument("--floor-d", default="d0s1", help="D0 の別 seed の tag (床用)")
    ap.add_argument("--d-ref", default="d0s0", help="床の相方 (D0 seed 0)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res = {"d": a.d, "rule": {"threshold": THR, "reading": "点推定 (CI 下端 > 0 は確認)", "primary": f"Fs7D_{a.d} − F (J-alt)"}}

    # identity control 3: F_s7 を同じ経路で再現 (p024-g0 の f100_s7)
    ref = pd.read_parquet(ROOT / "experiments/evidence/p024-g0/per_molecule.parquet").set_index("qid")["f100_s7"]
    fs7 = rr_of("Fs7").reindex(ref.index).fillna(0.0)
    res["identity3_fs7_max_abs_diff"] = float((fs7 - ref).abs().max())
    assert res["identity3_fs7_max_abs_diff"] < 1e-6, res["identity3_fs7_max_abs_diff"]

    arms = ["F", "Fs7", "Fs17", f"Fs7D_{a.d}", f"FD_{a.d}", "Fp", f"Fs7Dp_{a.d}", f"Dalone_{a.d}"]
    extra = [x for x in [f"Fs7D_{a.floor_d}", f"Fs7D_{a.d_ref}", f"Dalone_{a.floor_d}"] if (P / f"feat_{x}").exists()]
    arms += [x for x in extra if x not in arms]
    rr = {x: rr_of(x) for x in arms}
    # D を 1 本も付けられない分子は Dalone の logits が全行 0 → 候補が全部同点で、特徴の rank (method="min") が 1 位にする。
    # D 単独の数字ではその分子を 0 点に (悲観側)。融合の arm は F の行を使うので影響しない
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    row2idx = np.load(P / "row2idx.npy")
    has_d = qs.assign(h=row2idx[qs["row"].to_numpy()] >= 0).groupby("qid")["h"].any()
    for x in [x for x in arms if x.startswith("Dalone_")]:
        rr[x] = rr[x].where(has_d.reindex(rr[x].index).fillna(False).to_numpy(), 0.0)
    rr["RRF_Fs7_Fs17"] = rrf("Fs7", "Fs17")
    rr[f"RRF_Fs7_D_{a.d}"] = rrf("Fs7", f"Dalone_{a.d}")
    mol, res["mrr"], res["diff"] = [], {}, {}
    pairs = [(f"Fs7D_{a.d}", "F"), (f"FD_{a.d}", "F"), (f"Fs7Dp_{a.d}", "Fp"), (f"RRF_Fs7_D_{a.d}", "RRF_Fs7_Fs17"),
             (f"Dalone_{a.d}", "Fs7"), ("Fs7", "Fs17")] + [(x, "F") for x in extra if x.startswith("Fs7D_")]
    V = {}
    for s in SETS:
        ids = q.index[q["set"] == s]
        v = {k: x.reindex(ids).fillna(0.0) for k, x in rr.items()}
        V[s] = v
        res["mrr"][s] = {k: round(float(x.mean()), 4) for k, x in v.items()} | {"n_mol": int(len(ids))}
        for x, y in pairs:
            d = (v[x] - v[y]).to_numpy()
            res["diff"].setdefault(s, {})[f"{x}-{y}"] = {"d": round(float(d.mean()), 4), "ci95": [round(c, 4) for c in boot_ci(d, rng)]}
        mol.append(pd.DataFrame({"qid": ids, "set": s} | {k: x.to_numpy() for k, x in v.items()}))
    per = pd.concat(mol)

    # identity control 4: D 単独の下限
    d_alone, fs7_alone = res["mrr"]["J-alt"][f"Dalone_{a.d}"], res["mrr"]["J-alt"]["Fs7"]
    res["identity4"] = {"Dalone_jalt": d_alone, "Fs7_jalt": fs7_alone, "lower": round(0.5 * fs7_alone, 4),
                        "pass": bool(d_alone >= 0.5 * fs7_alone)}

    # 判定
    m = res["diff"]["J-alt"][f"Fs7D_{a.d}-F"]
    floor_terms = {"F_s7_vs_s17": abs(res["diff"]["J-alt"]["Fs7-Fs17"]["d"])}
    if f"Fs7D_{a.floor_d}" in rr and f"Fs7D_{a.d_ref}" in rr:
        floor_terms["D0_s0_vs_s1"] = abs(res["mrr"]["J-alt"][f"Fs7D_{a.d_ref}"] - res["mrr"]["J-alt"][f"Fs7D_{a.floor_d}"])
    floor = max(floor_terms.values())
    ga = m["d"] >= THR and m["ci95"][0] > 0
    gb = {s: res["diff"][s][f"Fs7D_{a.d}-F"]["ci95"][1] > 0 for s in ["J-np", "J-e180"]}
    gc = m["d"] >= 2 * floor
    res["gate"] = {"G-a": bool(ga), "G-b": gb, "G-c": bool(gc), "floor": round(floor, 4), "floor_terms": floor_terms,
                   "identity4": res["identity4"]["pass"],
                   "pass": bool(ga and all(gb.values()) and gc and res["identity4"]["pass"])}

    # D を付けられる分子だけでの D 単独 vs F_s7 (identity 4 の補足、Dalone の 0 点の分子を除いた比較)
    res["dalone_on_hasd"] = {}
    for s in SETS:
        ids = [i for i in q.index[q["set"] == s] if has_d.get(i, False)]
        dd = (V[s][f"Dalone_{a.d}"].reindex(ids) - V[s]["Fs7"].reindex(ids)).to_numpy()
        res["dalone_on_hasd"][s] = {"n": len(ids), "Dalone": round(float(V[s][f"Dalone_{a.d}"].reindex(ids).mean()), 4),
                                    "Fs7": round(float(V[s]["Fs7"].reindex(ids).mean()), 4), "d": round(float(dd.mean()), 4),
                                    "ci95": [round(c, 4) for c in boot_ci(dd, rng)]}
    # 副: 層
    sib = sibling_tc()
    lay = {}
    key = f"Fs7D_{a.d}"
    for s in SETS:
        ids = q.index[q["set"] == s]
        d = (V[s][key] - V[s]["F"])
        L = pd.DataFrame({"d": d.to_numpy(), "lib": q.loc[ids, "query_lib"].to_numpy(),
                          "nn": sib.reindex(ids).to_numpy(), "hasd": has_d.reindex(ids).fillna(False).to_numpy()}, index=ids)
        L["sib"] = pd.cut(L["nn"], [-1, 0.5, 0.7, 1.01], labels=["<0.5", "0.5-0.7", ">=0.7"])
        out = {}
        for col in ["sib", "hasd"] + (["lib"] if s == "J-alt" else []):
            grp = L["lib"].where(L["lib"] == "gnps", "non-gnps") if col == "lib" else L[col]
            out[col] = {str(k): {"n": int(len(g)), "d": round(float(g["d"].mean()), 4),
                                 "ci95": [round(c, 4) for c in boot_ci(g["d"].to_numpy(), rng)]}
                        for k, g in L.groupby(grp, observed=True)}
        lay[s] = out
        per.loc[per["set"] == s, "nn_tc"] = sib.reindex(per.loc[per["set"] == s, "qid"]).to_numpy()
    res["layers"] = lay
    # 副: 相関 (分子ごとの rr の Spearman、J-alt)
    v = V["J-alt"]
    res["spearman_jalt"] = {"Fs7_vs_Fs17": round(float(v["Fs7"].corr(v["Fs17"], method="spearman")), 4),
                            "Fs7_vs_D": round(float(v["Fs7"].corr(v[f"Dalone_{a.d}"], method="spearman")), 4)}
    # 副: Tc
    tc = tc_table([("F", P / "arms/F.npy", False), ("Fs7", ROOT / "data/processed/p020/f100/logits_all_s7.npy", False),
                   (f"Dalone_{a.d}", P / f"arms/Dalone_{a.d}.npy", True), (f"Fs7D_{a.d}", P / f"arms/Fs7D_{a.d}.npy", False)])
    now = set(pd.read_parquet(ROOT / "data/processed/p036/sets/jalt_nowhere.parquet")["molecule_id"])
    tc = tc.join(q[["set", "molecule_id"]], on="qid")
    tc["layer"] = tc["set"]
    tcn = tc[(tc["set"] == "J-alt") & tc["qid"].isin(now)].assign(layer="jalt_nowhere")  # p036 の集合の molecule_id は qid の形
    assert tcn["qid"].nunique() == len(now), (tcn["qid"].nunique(), len(now))
    tc = pd.concat([tc, tcn])
    res["tc"] = {lay_: {arm: {k: round(float(g[k].mean()), 4) for k in ["tc@0.2", "tc@0.4"]} | {"n": int(len(g))}
                        for arm, g in d_.groupby("arm")} for lay_, d_ in tc.groupby("layer")}
    tc.to_parquet(OUT / "tc_per_molecule.parquet", index=False)
    per.to_parquet(OUT / "per_molecule.parquet", index=False)
    json.dump(res, open(OUT / "gate.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ["mrr", "gate", "identity4", "dalone_on_hasd", "spearman_jalt", "tc"]}, indent=1, ensure_ascii=False))
    print(json.dumps(res["diff"]["J-alt"], indent=1))


if __name__ == "__main__":
    main()
