#!/usr/bin/env python3
"""PROP-013 gate 0 (§2.2): G0-A 競合率の層別 / G0-0 代理性 / G0-1・G0-2 同一構造の対 / 期待 Δ の出し直し。

基準線 = A'₃ (scripts/p013_ranker.py、fold 0-2 学習・fold 3 早期停止) の 5 本平均。fold 4 は評価専用。
library 単独 = lib_max 降順、同点と lib_max = 0 は A'₃ の score 順 (PROP-012 と同じ)。各チャネル単独も同じ作法 (主スコア降順、同点は A'₃)。
c2 版 (library 再計算なし) は `p012-g0-r2` で J の実出力と 24,534 行一致 → 学習側で J 型の行を作る根拠。
J は G0-3 で `p012-g0-r2` の値を並べるだけ (記録)。

  .venv/bin/python scripts/p013_gate0.py --out experiments/evidence/p013-g0/
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p012_common import aprime_score, c2_version, truth_rank  # noqa: E402

from casmi.evalv2 import rr_from_rank  # noqa: E402
from casmi.pool import neutral_mass  # noqa: E402
from casmi.spectra import Store  # noqa: E402

FEAT = ROOT / "data/processed/p008/own/features_molecule.parquet"
A3 = ROOT / "data/processed/p013/ranker_a3"
PAIRS = ROOT / "data/processed/p013/pairs"
CHANNELS = {"library": "lib_max", "fpnet": "fp_ll_mean", "analog": "ana_p3_max", "metfrag": "mf_mean"}
MDE_JNP = 0.047          # eval-protocol §2.3 (250 分子)
NEAR_MIN = 300           # §2.2 G0-0 の下限 (要確認の目安)
B = 2000


def a3(f):
    return aprime_score(f, models=A3, pattern="model_s{s}.txt")


def channel_score(f, col, sa):
    a = np.asarray(sa, float)
    z = (a - a.min()) / max(a.max() - a.min(), 1e-12)
    v = f[col].fillna(f[col].min() if f[col].notna().any() else 0).to_numpy(float)
    return v + 1e-9 * z


def rr_of(f, score, ids):
    return pd.Series(rr_from_rank(truth_rank(f, score, ids).to_numpy()), index=ids)


def boot(x, rng, n=B):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def g0a(f, q, rng):
    """fold 4 の c1 分子 (と c2 版) を競合率 × 正解参照 cos で層別し、A'₃ − library 単独。"""
    f4 = f[(f["set"] == "train") & (f["fold"] == "4")].copy()
    f4 = f4[f4.groupby("qid")["is_truth"].transform("any")]
    c1 = f4[f4["mode"] == "c1"].drop(columns=["set", "fold", "mode"])
    c2v = c2_version(c1, q)
    out = {}
    for name, ff in (("c1", c1), ("c2v", c2v)):
        ids = np.array(sorted(ff["qid"].unique()))
        sa = a3(ff)
        ra, rl = rr_of(ff, sa, ids), rr_of(ff, channel_score(ff, "lib_max", sa), ids)
        t = ff[ff["is_truth"]].groupby("qid")["lib_max"].max().reindex(ids).fillna(0)
        other = ff[~ff["is_truth"]].groupby("qid")["lib_max"].max().reindex(ids).fillna(0)
        comp = (other >= t) & (other > 0)
        layers = {}
        for cn, cm in (("低競合", ~comp), ("競合あり", comp)):
            for lo, hi in ((0, 0.76), (0.76, 0.907), (0.907, 0.99), (0.99, 2)):
                m = cm & (t > lo) & (t <= hi)
                u = ids[m.to_numpy()]
                if len(u) < 10:
                    layers[f"{cn}|({lo},{min(hi, 1)}]"] = {"n": int(len(u))}
                    continue
                d = (ra[u] - rl[u]).to_numpy()
                layers[f"{cn}|({lo},{min(hi, 1)}]"] = {"n": int(len(u)), "aprime3": float(ra[u].mean()), "library": float(rl[u].mean()),
                                                     "diff": float(d.mean()), "diff_ci": boot(d, rng)}
        # 判定の層: 低競合 × 正解参照 cos (0, 0.99) (複製でない — J-c1 は cos 中央 0.89・競合率 0.06-0.10)
        m = (~comp) & (t > 0) & (t < 0.99)
        u = ids[m.to_numpy()]
        d = (ra[u] - rl[u]).to_numpy()
        out[name] = {"n": int(len(ids)), "aprime3": float(ra.mean()), "library": float(rl.mean()),
                     "competition_rate": float(comp.mean()), "layers": layers,
                     "decision_layer": {"def": "低競合 (正解以上の lib_max を持つ他の候補が無い) かつ 正解参照 cos ∈ (0, 0.99)",
                                        "n": int(len(u)), "diff": float(d.mean()) if len(u) else None,
                                        "diff_ci": boot(d, rng) if len(u) else None}}
    # 低競合の層では library 単独が定義により 1 位正解 (MRR 1.0) なので、層内の A'₃ − library ≤ 0 は構成上決まる。
    # 情報になるのは層ごとの差の大きさと、J-c1 の層の構成 (入力だけから決まる cos × 競合) で重み付けし直した値 (記録)
    fj = f[f["set"] == "J-c1"]
    jt = fj[fj["is_truth"]].groupby("qid")["lib_max"].max()
    jo = fj[~fj["is_truth"]].groupby("qid")["lib_max"].max().reindex(jt.index).fillna(0)
    jcomp = (jo >= jt) & (jo > 0)
    wsum, pred, wtr, predtr = 0, 0.0, 0, 0.0
    lay = out["c1"]["layers"]
    for cn, cm in (("低競合", ~jcomp), ("競合あり", jcomp)):
        for lo, hi in ((0, 0.76), (0.76, 0.907), (0.907, 0.99), (0.99, 2)):
            key = f"{cn}|({lo},{min(hi, 1)}]"
            nj = int((cm & (jt > lo) & (jt <= hi)).sum())
            if "diff" in lay.get(key, {}):
                pred += nj * lay[key]["diff"]
                wsum += nj
                predtr += lay[key]["n"] * lay[key]["diff"]
                wtr += lay[key]["n"]
            lay.setdefault(key, {})["n_J-c1"] = nj
    out["c1"]["reweight"] = {"note": "fold 4 の層ごとの A'₃ − library を、J-c1 の層の構成 (cos × 競合、入力だけから決まる) で重み付けした予測 (記録)",
                             "pred_at_fold4_mix": predtr / max(wtr, 1), "pred_at_J-c1_mix": pred / max(wsum, 1),
                             "n_J-c1_in_layers": wsum, "J-c1_competition_rate": float(jcomp.mean()),
                             "J-c1_observed_aprime_minus_library": -0.0674}
    dl = out["c1"]["decision_layer"]
    out["verdict"] = ("事前登録の規則では「学習側で直せる損がある」(CI 上端 < 0)。ただし低競合の層では library 単独が構成上 1 位正解なので、"
                      "この規則は層の定義でほぼ自動的に満たされる (要確認 — reweight の値で読む)" if dl["diff_ci"] and dl["diff_ci"][1] < 0
                      else "損なし (H-ii は学習側で再現しない)")
    return out


def mol_spectrum_stats(qs, meta, store):
    """query ごと: 主 adduct・ppm 誤差の中央・ピーク数 (1% 以上) の中央・base peak 強度の中央・中性質量。"""
    d = qs.merge(meta, on="row", how="left")
    d["npk"] = [int((lambda it: (it >= 0.01 * it.max()).sum() if len(it) else 0)(store.get(r)[1])) for r in d["row"]]
    d["nm"] = neutral_mass(d["precursor_mz"].to_numpy(), d["adduct"])
    g = d.groupby("qid")
    return pd.DataFrame({"adduct": g["adduct"].agg(lambda x: x.value_counts().index[0]), "ppm": g["precursor_error_ppm"].median().abs(),
                         "npk": g["npk"].median(), "bpi": g["base_peak_intensity"].median(), "mass": g["nm"].median()})


def g0_0(q, rng):
    """enveda-180 の学習 query と J-np の分布、J-np の 5-95% 分位に全軸で入る学習 query の数 (n_near)。"""
    qs = pd.read_parquet(ROOT / "data/processed/p002/query_spectra.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "adduct", "precursor_mz", "precursor_error_ppm", "base_peak_intensity"])
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet", columns=["group_id", "np_score"])
    nps = g.groupby("group_id")["np_score"].max()
    tq = q[(q["set"] == "train") & q.index.str.startswith("train:t")]
    jq = q[q["set"] == "J-np"]
    store = Store()
    st = mol_spectrum_stats(qs[qs["qid"].isin(tq.index.union(jq.index))], meta, store)
    st["np_score"] = nps.reindex(q.loc[st.index, "group_id"]).to_numpy()
    J, T = st.loc[jq.index], st.loc[tq.index]
    rng_ = {c: (float(J[c].quantile(.05)), float(J[c].quantile(.95))) for c in ["np_score", "ppm", "npk", "bpi", "mass"]}
    j_add = set(J["adduct"].value_counts()[lambda s: s.cumsum() / s.sum() <= 0.95].index) | {J["adduct"].value_counts().index[0]}
    near = np.ones(len(T), bool)
    for c, (lo, hi) in rng_.items():
        near &= T[c].between(lo, hi).to_numpy()
    near &= T["adduct"].isin(j_add).to_numpy()
    folds = q.loc[T.index, "fold"].astype(str).to_numpy()
    comp = {c: {"J-np_q50": float(J[c].median()), "train_tims_q50": float(T[c].median()),
                "J-np_q05_q95": list(rng_[c])} for c in rng_}
    comp["adduct_top3"] = {"J-np": J["adduct"].value_counts(normalize=True).head(3).round(3).to_dict(),
                           "train_tims": T["adduct"].value_counts(normalize=True).head(3).round(3).to_dict()}
    n03 = int((near & np.isin(folds, list("0123"))).sum())
    return {"n_train_tims": int(len(T)), "n_jnp": int(len(J)), "axes": comp,
            "n_near_fold0123": n03, "n_near_fold4": int((near & (folds == "4")).sum()),
            "near_qids_fold4": sorted(T.index[near & (folds == "4")].tolist()),
            "pass": n03 >= NEAR_MIN, "rule": f"n_near (fold 0-3) ≥ {NEAR_MIN}"}


def g0_12(rng, near_fold4: set):
    """同一構造の対 (timsTOF / 非 timsTOF、どちらも c2) で A'₃ と各チャネル単独の MRR、装置の差と交互作用。"""
    pq = pd.read_parquet(PAIRS / "queries.parquet").set_index("qid")
    f = pd.read_parquet(PAIRS / "features_molecule.parquet")
    f = f[f.groupby("qid")["is_truth"].transform("any")]
    ids = np.array(sorted(f["qid"].unique()))
    sa = a3(f)
    rr = {"A'3": rr_of(f, sa, ids)}
    for ch, col in CHANNELS.items():
        rr[ch] = rr_of(f, channel_score(f, col, sa), ids)
    gid = pq["group_id"]
    side = pq["side"]
    both = sorted(set(gid[ids][side[ids] == "tims"]) & set(gid[ids][side[ids] == "oth"]))
    tid = {g: f"T-pair:tims_{g:06d}" for g in both}
    oid = {g: f"T-pair:oth_{g:06d}" for g in both}
    res = {"n_pairs": len(both), "n_pairs_built": int((pq["side"] == "tims").sum())}
    gaps = {}
    for k, s in rr.items():
        a = np.array([s[oid[g]] for g in both])
        b = np.array([s[tid[g]] for g in both])
        gaps[k] = a - b
        res[k] = {"oth": float(a.mean()), "tims": float(b.mean()), "gap_oth_minus_tims": float((a - b).mean()), "gap_ci": boot(a - b, rng)}
    inter = np.mean([gaps["fpnet"], gaps["analog"], gaps["metfrag"]], axis=0) - gaps["library"]
    res["interaction_nonlib_minus_lib"] = {"mean": float(inter.mean()), "ci": boot(inter, rng),
                                           "note": "c2 モードなので正解に library 参照は無く、library 単独の MRR は両側とも小さい — 交互作用は実質「非 library チャネルが装置で落ちるか」"}
    res["H_supported"] = bool(res["interaction_nonlib_minus_lib"]["ci"][0] > 0)
    # 近傍層 (G0-0): timsTOF 側の query が J-np の分位範囲に入る対 — 対の query は新しく作ったものなので、ここでは同じ規則を対の timsTOF 側に当てる
    res["near_rule_note"] = "近傍層の判定は G0-0 の規則を対の timsTOF 側の spectrum に当てて別に出す (§6)"
    gap = res["A'3"]["gap_oth_minus_tims"]
    res["expected_delta_upper_jnp"] = gap
    res["expected_delta_rule"] = (f"装置分の gap (A'₃、他装置 − timsTOF) = {gap:+.4f}。全部取り返しても J-np の MDE {MDE_JNP} "
                                  + ("以上" if gap >= MDE_JNP else "に届かない"))
    res["expected_delta_pass"] = bool(gap >= MDE_JNP)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-pairs", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    q = pd.read_parquet(ROOT / "data/processed/p002/queries.parquet").set_index("qid")
    f = pd.read_parquet(FEAT)
    f["set"] = q["set"].reindex(f["qid"]).to_numpy()
    f["fold"] = q["fold"].reindex(f["qid"]).astype(str).to_numpy()
    f["mode"] = q["mode"].reindex(f["qid"]).to_numpy()
    res = {"baseline": "A'₃ (fold 0-2 学習・fold 3 早期停止) の 5 本平均", "models": str(A3.relative_to(ROOT))}
    res["G0-A"] = g0a(f, q, rng)
    print("G0-A", json.dumps({k: v for k, v in res["G0-A"].items() if k != "layers"}, ensure_ascii=False, default=float)[:1500], flush=True)
    res["G0-0"] = g0_0(q, rng)
    near4 = set(res["G0-0"].pop("near_qids_fold4"))
    print("G0-0", json.dumps(res["G0-0"], ensure_ascii=False, default=float)[:1500], flush=True)
    res["G0-3_J_record"] = {"source": "p012-g0-r2 (cos 層: J-c1 の library は学習側より +0.05〜+0.11、競合率 0.10 / 0.06)"}
    if not a.skip_pairs:
        res["G0-12"] = g0_12(rng, near4)
        print("G0-1/2", json.dumps(res["G0-12"], ensure_ascii=False, default=float)[:2000], flush=True)
    json.dump(res, open(out / "gate0.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
