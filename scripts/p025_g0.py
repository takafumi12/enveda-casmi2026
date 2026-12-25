#!/usr/bin/env python3
"""PROP-025 gate 0 (2)(3): hard negative が救う対象の実在と天井 (F100+R1 の最終順位、J-alt / J-np / J-c1、自然被覆モード)。

被覆内で正解が 1 位でない分子について、正解より上の誤答 (上位 25 本の中) を
  同じ分子式 (RDKit CalcMolFormula、H 込み) か / ECFP4 2048 (pipeline の pool FP) の Tanimoto 帯 / 候補源 /
  FPNet (F100×2 の logits、特徴 fp_ll_mean と同じ: spectrum ごとの Bernoulli 対数尤度の平均) で正解より上か /
  FPNet では正解が上なら、逆転させた手がかり (lib_max・ana_p3_max・mf_mean が誤答 > 正解、PubChem 固定枠)
で分類し、分子数と MRR の損 (Σ(1 − rr) / n_mol) を出す。順位と被覆は scripts/eval_panels.py と同じ関数で作り、
J の値が experiments/evidence/p020-r1/vs_f100/eval_v2.json の arm と一致することを assert する。
FPNet の点数は A' 側の候補で特徴表の fp_ll_mean と、PubChem 側で r1data の s2 と突き合わせる (identity control)。

  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p025_g0.py
出力: experiments/evidence/p025-g0/{g0.json,per_molecule.parquet,above_pairs.parquet}
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.channels.pubfp import N_BITS_PUB  # noqa: E402
from casmi.evalv2 import Source, coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from casmi.fp import loglik, tanimoto  # noqa: E402
from casmi.pool import truth_keyset  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402

P = ROOT / "data/processed"
F = P / "p020"
OUT = ROOT / "experiments/evidence/p025-g0"
EXS = {"t0": ("f100", ["J-alt", "J-np", "J-c1"]), "t101": ("f100_rs101", ["J-alt"]), "t102": ("f100_rs102", ["J-alt"])}
REF = {"J-alt": 0.3497815494807744, "J-np": 0.7154508154384315, "J-c1": 0.8346735978009886}  # p020-r1 vs_f100 の arm
SLOTS = {4, 6, 8, 10, 12}  # R1 の固定枠 (K=3・間隔 2・5 本)
CUES = ["lib_max", "ana_p3_max", "mf_mean"]


def formula_of(smi: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(P / "p002/queries.parquet").set_index("qid")
    srcs, j_keys = baseline_sources()
    extra = Source("pubchem", "structure_db", frozenset(pd.read_parquet(F / "judge_f100r1/pubchem_keys_union.parquet")["key"]))
    declared = {s.name for s in srcs} | {"pubchem"}
    pool = pd.read_parquet(F / "pool_m1c/pool.parquet", columns=["key", "smiles"])
    k2i = pd.Series(np.arange(len(pool)), index=pool["key"])
    assert k2i.index.is_unique
    psmi = pool["smiles"].to_numpy()
    fp = np.load(F / "pool_m1c/fp.npy", mmap_mode="r")
    fp6 = np.load(F / "pool_m1c/fp6930.npy", mmap_mode="r")
    n_v1 = json.load(open(F / "pool_m1c/meta.json"))["n_v1"]
    fcache: dict[str, str | None] = {}

    def form(smi):
        if smi not in fcache:
            fcache[smi] = formula_of(smi)
        return fcache[smi]

    pairs, mols, checks = [], [], {}
    for ex, (fdir, panels) in EXS.items():
        cands = pd.read_parquet(F / f"judge_f100r1/s_all/{ex}/cands_s0.parquet")
        qs = pd.read_parquet(F / fdir / "query_spectra.parquet").reset_index(drop=True)
        L = np.load(F / fdir / "logits_all_avg.npy", mmap_mode="r")
        assert len(L) == len(qs)
        qpos = qs.groupby("qid").indices
        feat = pd.read_parquet(F / fdir / "features_molecule.parquet", columns=["qid", "pidx", "fp_ll_mean"] + CUES)
        feat = feat[feat["qid"].str.startswith("J-")].set_index(["qid", "pidx"])
        pc = pd.read_parquet(F / f"r1data/j{ex}_pc.parquet", columns=["qid", "key", "s2"]).drop_duplicates(["qid", "key"]) \
            .set_index(["qid", "key"])["s2"]
        ck_a, ck_p = [], []
        for panel in panels:
            cover = coverage_keys(srcs + [extra], j_keys, panel)[0]
            ranks = ranks_from_candidates(cands, q, panel, cover, declared)
            t = natural_table(q, ranks, cover, panel)
            mrr = float(t["rr"].mean())
            assert panel == "J-alt" or abs(mrr - REF[panel]) < 1e-9, (panel, ex, mrr, REF[panel])
            checks[f"{panel}:{ex}"] = mrr
            cp = cands[cands["qid"].isin(t.index)].sort_values(["qid", "pos"])
            cp = {u: d for u, d in cp.groupby("qid")}
            for u, row in t.iterrows():
                if not row["covered"] or row["rank"] == 1:
                    continue
                tks = truth_keyset(q.at[u, "truth_smiles"])
                d = cp[u]
                d = d[d["pos"] > 0]
                rk = int(row["rank"])
                lim = rk if 1 <= rk <= 25 else 26
                above = d[(d["pos"] < lim)]
                assert not above["key"].isin(tks).any()
                if len(above) == 0:  # 窓内候補 0 (key = NaN・pos = 0 の行だけ) でも被覆は key の和集合で決まる → 別枠
                    assert len(d) == 0, f"{u}: 候補があるのに正解より上が 0 件"
                    mols.append({"ex": ex, "panel": panel, "qid": u, "truth_rank": rk, "rr": float(row["rr"]),
                                 "loss": 1.0 - float(row["rr"]), "truth_source": "empty_list", "n_above": 0})
                    continue
                # 正解: 被覆に入る key のうち pool にあるもの
                tk = [k for k in sorted(tks & cover) if k in k2i.index]
                assert tk, f"{u}: 被覆内の正解 key が pool_m1c に無い"
                ti = int(k2i[tk[0]])
                tsrc_row = d[d["key"].isin(tks)]
                tsrc = tsrc_row["source"].iloc[0] if len(tsrc_row) else "not_in_list"
                tform = form(psmi[ti])
                assert tform is not None
                Lq = np.asarray(L[qpos[u]], np.float32)
                ii = np.array([int(k2i[k]) for k in above["key"]] + [ti])
                bits = np.unpackbits(np.asarray(fp6[ii]), axis=1)[:, :N_BITS_PUB].astype(bool)
                sc = np.stack([loglik(Lq[j], bits) for j in range(len(Lq))], 1).mean(1)
                tc = tanimoto(np.asarray(fp[ti]), np.asarray(fp[ii[:-1]]))
                ts = sc[-1]
                # identity control: A' 側は特徴表の fp_ll_mean、PubChem 側は r1data の s2
                for j, (k, src) in enumerate(list(zip(above["key"], above["source"])) + [(tk[0], tsrc)]):
                    i = ii[j]
                    if i < n_v1 and (u, i) in feat.index and len(ck_a) < 3000:
                        ck_a.append((sc[j], feat.at[(u, i), "fp_ll_mean"]))
                    elif src == "pubchem" and (u, k) in pc.index and len(ck_p) < 3000:
                        ck_p.append((sc[j], pc.at[(u, k)]))
                tcue = {c: (feat.at[(u, ti), c] if (u, ti) in feat.index else np.nan) for c in CUES}
                for j, (_, a) in enumerate(above.iterrows()):
                    i = ii[j]
                    wcue = {c: (feat.at[(u, i), c] if (u, i) in feat.index else np.nan) for c in CUES}
                    pairs.append({"ex": ex, "panel": panel, "qid": u, "pos": int(a["pos"]), "truth_rank": rk,
                                  "w_key": a["key"], "w_source": a["source"], "truth_source": tsrc,
                                  "same_formula": form(psmi[i]) == tform, "tc": float(tc[j]),
                                  "fp_w": float(sc[j]), "fp_t": float(ts), "fp_above": bool(sc[j] > ts),
                                  **{f"{c}_w_gt_t": bool(wcue[c] > tcue[c]) if np.isfinite(wcue[c]) and np.isfinite(tcue[c])
                                     else None for c in CUES}})
                mols.append({"ex": ex, "panel": panel, "qid": u, "truth_rank": rk, "rr": float(row["rr"]),
                             "loss": 1.0 - float(row["rr"]), "truth_source": tsrc, "n_above": len(above)})
        ck_a, ck_p = np.array(ck_a), np.array(ck_p)
        da = float(np.abs(ck_a[:, 0] - ck_a[:, 1]).max())
        dp = np.abs(ck_p[:, 0] - ck_p[:, 1])
        checks[f"fp_identity_aprime:{ex}"] = {"n": len(ck_a), "max_abs_diff": da}
        checks[f"fp_identity_pubchem:{ex}"] = {"n": len(ck_p), "max_abs_diff": float(dp.max()),
                                               "frac_lt_1e-2": float((dp < 1e-2).mean())}
        assert da < 0.05, f"A' 側の FPNet 点数が特徴表と合わない ({da})"
        print(ex, "checks", {k: v for k, v in checks.items() if ex in k}, flush=True)
    jalt = np.mean([checks[f"J-alt:{e}"] for e in EXS])
    assert abs(jalt - REF["J-alt"]) < 1e-9, f"J-alt の再現 {jalt} ≠ {REF['J-alt']}"
    pr = pd.DataFrame(pairs)
    mo = pd.DataFrame(mols)
    pr["near"] = pr["same_formula"] | (pr["tc"] >= 0.7)
    pr["tc_bin"] = pd.cut(pr["tc"], [-0.01, 0.5, 0.7, 1.01], labels=["<0.5", "0.5-0.7", ">=0.7"], right=False).astype(str)
    pr.to_parquet(OUT / "above_pairs.parquet", index=False)
    top = pr[pr["pos"] == pr.groupby(["ex", "panel", "qid"])["pos"].transform("min")]
    top = top.set_index(["ex", "panel", "qid"])
    mo = mo.set_index(["ex", "panel", "qid"])
    for c in ["w_source", "same_formula", "tc", "tc_bin", "fp_above", "near"] + [f"{c}_w_gt_t" for c in CUES]:
        mo[f"top1_{c}"] = top[c]
    g = pr.groupby(["ex", "panel", "qid"])
    for c in ["same_formula", "fp_above", "near"] + [f"{c}_w_gt_t" for c in CUES]:
        mo[f"top1_{c}"] = mo[f"top1_{c}"].astype("boolean").fillna(False).astype(bool)
    mo["top1_w_source"] = mo["top1_w_source"].fillna("empty_list")
    mo["top1_tc_bin"] = mo["top1_tc_bin"].fillna("empty_list")
    mo["n_above_near"] = g["near"].sum()
    mo["n_above_near_fp"] = g.apply(lambda d: int((d["near"] & d["fp_above"]).sum()))
    mo["n_above_fp"] = g["fp_above"].sum()
    mo["frac_above_same_formula"] = g["same_formula"].mean()
    mo["frac_above_tc07"] = g["tc"].apply(lambda x: float((x >= 0.7).mean()))
    mo["n_above_tc07_fp"] = g.apply(lambda d: int(((d["tc"] >= 0.7) & d["fp_above"]).sum()))
    for c in ["n_above_near", "n_above_near_fp", "n_above_fp", "n_above_tc07_fp"]:
        mo[c] = mo[c].fillna(0).astype(int)
    # 「主因」: FPNet が誤答を上にしているか、FPNet では正解が上なのに他の手がかりで逆転したか
    def cause(r):
        if r["n_above"] == 0:
            return "empty_list"
        if r["top1_fp_above"]:
            return "fpnet_prefers_wrong"
        if r["truth_source"] in ("pubchem", "not_in_list") and r["top1_w_source"] != "pubchem":
            return "slot_truth_in_pubchem_or_absent"
        if r["top1_w_source"] == "pubchem":
            return "slot_pubchem_inserted"
        ks = [c for c in CUES if r[f"top1_{c}_w_gt_t"]]
        return "other:" + ("+".join(ks) if ks else "none")
    mo["cause"] = mo.apply(cause, axis=1)
    # 層 H (最重要): 最上位の誤答が同式異性体 or Tc ≥ 0.7 で、FPNet の点数でも誤答が上
    mo["layer_H"] = mo["top1_near"] & mo["top1_fp_above"]
    # 層 H_all (保守): 正解より上の誤答がすべて同式 or Tc ≥ 0.7 で、そのすべてで FPNet も誤答が上
    mo["layer_H_all"] = (mo["n_above_near_fp"] == mo["n_above"]) & (mo["n_above"] > 0)
    # 部分天井: 「近い & FPNet が誤答を上」の誤答を正解より下へ移したときの順位 (固定枠は無視)
    new_rank = np.where((mo["truth_rank"] >= 1) & (mo["truth_rank"] <= 25), mo["truth_rank"] - mo["n_above_near_fp"], 0)
    mo["rr_partial"] = np.where(new_rank >= 1, 1.0 / np.maximum(new_rank, 1), 0.0)
    new_rank7 = np.where((mo["truth_rank"] >= 1) & (mo["truth_rank"] <= 25), mo["truth_rank"] - mo["n_above_tc07_fp"], 0)
    mo["rr_partial_tc07"] = np.where(new_rank7 >= 1, 1.0 / np.maximum(new_rank7, 1), 0.0)
    mo.reset_index().to_parquet(OUT / "per_molecule.parquet", index=False)

    nmol = {p: int((q["set"] == p).sum()) for p in REF}

    def summarize(panel):
        exs = [e for e, (_, ps) in EXS.items() if panel in ps]
        out = {"n_mol": nmol[panel], "extractions": exs, "mrr25_check": {e: checks[f"{panel}:{e}"] for e in exs}}

        def per_ex(fn):
            v = [fn(mo.loc[(e, panel)]) for e in exs]
            return float(np.mean(v))

        def block(mask_fn):
            return {"n": per_ex(lambda d: float(mask_fn(d).sum())),
                    "loss": per_ex(lambda d: float(d.loc[mask_fn(d), "loss"].sum()) / nmol[panel])}
        out["covered_not_top1"] = block(lambda d: d["loss"] >= 0)
        out["by_truth_rank"] = {"2-25": block(lambda d: (d["truth_rank"] >= 2) & (d["truth_rank"] <= 25)),
                                "gt25_or_absent": block(lambda d: (d["truth_rank"] > 25) | (d["truth_rank"] == 0))}
        out["top1_same_formula"] = block(lambda d: d["top1_same_formula"])
        out["top1_tc"] = {b: block(lambda d, b=b: d["top1_tc_bin"] == b) for b in [">=0.7", "0.5-0.7", "<0.5"]}
        out["top1_near(iso_or_tc07)"] = block(lambda d: d["top1_near"])
        out["top1_source"] = {s: block(lambda d, s=s: d["top1_w_source"] == s)
                              for s in ["coconut_2026-10", "train_folds", "pubchem", "jc1_reference"]}
        out["truth_source"] = {s: block(lambda d, s=s: d["truth_source"] == s)
                               for s in ["coconut_2026-10", "train_folds", "pubchem", "jc1_reference", "not_in_list", "empty_list"]}
        out["top1_fp_above"] = block(lambda d: d["top1_fp_above"])
        out["cause"] = {c: block(lambda d, c=c: d["cause"] == c) for c in sorted(mo.loc[(slice(None), panel), "cause"].unique())}
        out["cross_near_x_fp"] = {f"near={a},fp_above={b}": block(lambda d, a=a, b=b: (d["top1_near"] == a) & (d["top1_fp_above"] == b))
                                  for a in (True, False) for b in (True, False)}
        out["above_all_pairs"] = {
            "mean_n_above": per_ex(lambda d: float(d["n_above"].mean())),
            "frac_same_formula": float(pr.loc[pr["panel"] == panel, "same_formula"].mean()),
            "frac_tc_ge07": float((pr.loc[pr["panel"] == panel, "tc"] >= 0.7).mean()),
            "frac_fp_above": float(pr.loc[pr["panel"] == panel, "fp_above"].mean()),
            "frac_near_and_fp_above": float((pr.loc[pr["panel"] == panel, "near"] & pr.loc[pr["panel"] == panel, "fp_above"]).mean()),
            "mol_any_near": block(lambda d: d["n_above_near"] > 0)}
        H = block(lambda d: d["layer_H"])
        Hs = block(lambda d: d["layer_H"] & ~d["truth_source"].isin(["pubchem", "not_in_list"]))
        Hall = block(lambda d: d["layer_H_all"])
        part = per_ex(lambda d: float((d["rr_partial"] - d["rr"]).clip(lower=0).sum()) / nmol[panel])
        out["layer_H"] = {**H, "ceiling_dJ": H["loss"], "band_x0.1_x0.6": [0.1 * H["loss"], 0.6 * H["loss"]],
                          "of_which_truth_in_aprime_list": Hs}
        out["layer_H_all"] = {**Hall, "ceiling_dJ": Hall["loss"]}
        out["partial_ceiling_remove_near_fp_above"] = {"ceiling_dJ": part, "band_x0.1_x0.6": [0.1 * part, 0.6 * part]}
        # 近傍 (Tc) だけに絞った層: 現行 decoy は同式が 5 割だが Tc ≥ 0.7 は 2.4% (decoy_inventory.json) → 足せる余地はこちら
        for b, lo in (("tc07", 0.7), ("tc05", 0.5)):
            Hb = block(lambda d, lo=lo: (d["top1_tc"] >= lo) & d["top1_fp_above"])
            out[f"layer_H_{b}_only"] = {**Hb, "band_x0.1_x0.6": [0.1 * Hb["loss"], 0.6 * Hb["loss"]]}
        Hiso = block(lambda d: d["top1_same_formula"] & (d["top1_tc"] < 0.7) & d["top1_fp_above"])
        out["layer_H_iso_tc_lt07"] = Hiso
        p7 = per_ex(lambda d: float((d["rr_partial_tc07"] - d["rr"]).clip(lower=0).sum()) / nmol[panel])
        out["partial_ceiling_remove_tc07_fp_above"] = {"ceiling_dJ": p7, "band_x0.1_x0.6": [0.1 * p7, 0.6 * p7]}
        return out

    res = {"checks": checks, "panels": {p: summarize(p) for p in REF}}
    H = res["panels"]["J-alt"]["layer_H"]["ceiling_dJ"]
    res["preregistered_reading"] = {
        "rule": "天井 ΔJ-alt ≥ 0.03 かつ 換算下端 (×0.1) ≥ tie 0.0036 → 起案に値する / 天井 < 0.03 → 閉じる / 間は司令判断",
        "ceiling_dJalt": H, "low_end": 0.1 * H,
        "reading": ("起案に値する" if H >= 0.03 and 0.1 * H >= 0.0036 else "閉じる" if H < 0.03 else "司令判断 (数字のみ)")}
    json.dump(res, open(OUT / "g0.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
