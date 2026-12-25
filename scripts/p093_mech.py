"""PROP-093 閉じた後の検査 (ユーザー指示 10-22): class 1 の模擬 (jnp_c1) で、engine 2 の類縁の近傍を本線 (cosine) と 093 (MS2DS + mixer + g)
の両方で記録して比べ、「似た構造を見分ける力が落ちた」仕組みを 2 つの説明で見分ける。
  説明 A (似た構造の区別が潰れた): 異性体 (新しい 1 位) に効く参照の重みが、正解の参照の重みに近づく / 追い越す
  説明 B (装置の違い): 正解と同じ構造の参照 (他の装置) の重みが、093 で特に下がる
対象: 1 位を落とした分子 (base の RR 1 → live < 1) と、対照 = 1 位を保った分子 (20、seed 93) と上がった分子 (live > base)。
各分子・各腕で ana (全極性の index、base ブロックが使う) の上位 200 の近傍 (構造・重み w・順位) を記録し、
  正解の構造 / 競合 (live の list の正解でない最上位 = 1 位を落とした分子では新しい 1 位の異性体) との Tc (engine 2 の 6,930 bit) で
  (1) 正解と同じ構造の参照 (Tc = 1) の重み・順位・本数 (2) 競合と Tc = 1 の参照の同じ量 (3) 参照の装置
  (4) ap (= max Tc·w³、engine 2 の特徴) の正解 − 競合 の差 を数える。
engine の関数は本線と同じ (scripts/p093_pairs.load_engine = 本線 + p093 のパッチ)。library = jnp_c1 の comp の train、
093 の資産 = data/processed/p093/diag/jnp_c1/assets (参照の埋め込みはこの library で作り直したもの)。
出力: data/processed/p093/diag/jnp_c1/mech_neighbors.parquet・experiments/evidence/p093-diag/mech.json
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p093_mech.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
DG = os.path.join(DATA, "processed/p093/diag/jnp_c1")
EV = os.path.join(ROOT, "experiments/evidence/p093-diag")
TC1 = 0.999


def main():
    t0 = time.time()
    import p093_pairs as PP
    E, X = PP.load_engine()
    import pv
    comp = os.path.join(DG, "comp")
    train = os.path.join(comp, "train.parquet")
    pm = pd.read_parquet(os.path.join(DG, "per_molecule.parquet"))
    lost = pm[(pm.base == 1.0) & (pm.live < 1.0)].mid.tolist()
    kept = pm[(pm.base == 1.0) & (pm.live == 1.0)].sample(n=20, random_state=93).mid.tolist()
    up = pm[pm.live > pm.base].mid.tolist()
    grp = {**{m: "kept" for m in kept}, **{m: "up" for m in up}, **{m: "lost" for m in lost}}
    assert len(lost) == 20 and len(up) == 11, (len(lost), len(up))
    tru = pd.read_parquet(os.path.join(comp, "truth.parquet")).set_index("molecule_id")
    live_l = json.load(open(os.path.join(DG, "live", "eng_lists.json")))
    base_l = json.load(open(os.path.join(DG, "base", "eng_lists.json")))
    # 競合 = live の list で正解でない最上位 (key は engine の canon_key、正解の key と比べるため正解の canon_key を作る)
    comp_smi = {}
    for m in grp:
        tk = E.canon_key(tru.at[m, "smiles"])
        comp_smi[m] = next(s for s, k in zip(live_l[m]["smiles"], live_l[m]["keys"]) if k != tk)
    L = E.load_library(train)
    ik = pd.Series(L["ik"]); codes, uniq = pd.factorize(ik)
    L["row_p"] = np.where(ik.isna().to_numpy(), -1, codes).astype(np.int64)
    smi_p = {}
    for r, p in zip(range(len(L["row_p"])), L["row_p"]):
        if p >= 0 and p not in smi_p:
            smi_p[int(p)] = L["smi"][r]
    I = E.build_index(L)
    inst = np.array(pq.read_table(train, columns=["instrument_type"]).column(0).to_pylist(), dtype=object)
    lib = np.array(pq.read_table(train, columns=["ingest_lib"]).column(0).to_pylist(), dtype=object)
    rep_of = {int(p): int(r) for p, r in zip(I["all"]["rep_p"], I["all"]["rep"])}
    te = pd.read_parquet(os.path.join(comp, "test.parquet"))
    te = te[te.molecule_id.isin(grp)]
    fpc = {}

    def fp(s):
        if s not in fpc:
            r = E.fp_and_mass(s)
            fpc[s] = None if r is None else np.unpackbits(r[0])[:6930].astype(np.float32)
        return fpc[s]

    def tc(a, b):
        if a is None or b is None:
            return np.nan
        i = float(a @ b)
        return i / (a.sum() + b.sum() - i + 1e-9)

    def neighbors(arm):
        out = {}
        for mid, sub in te.groupby("molecule_id"):
            specs = []
            for r in sub.itertuples():
                a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
                k_ = a_ <= float(r.precursor_mz) + 2.0
                a_, b_ = a_[k_], b_[k_]
                specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
            nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values)
            target = float(np.median(nms[np.isfinite(nms)]))
            modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
            _, ana, _ = E.molecule_channels(L, I, specs, sub.precursor_mz.values.astype(np.float64), modes, target)
            out[mid] = ana
        return out
    E.CFG.N_ANALOG = 200   # 本線の runner と同じ
    X.ST.clear(); X.ST.update(active=False)
    nb = {"base": neighbors("base")}
    os.environ["P093_DIR"] = os.path.join(DG, "assets")
    for k in ("P093_STUB", "P093_FORCE_G0"):
        os.environ.pop(k, None)
    X.attach(L, I, train)
    assert X.ST.get("active"), "p093 が有効にならない"
    nb["live"] = neighbors("live")
    print(f"[mech] 近傍 {time.time()-t0:.0f}s", X.summary(), flush=True)
    rows = []
    for arm, D in nb.items():
        for mid, ana in D.items():
            ft, fc = fp(tru.at[mid, "smiles"]), fp(comp_smi[mid])
            for rank, (p, w) in enumerate(ana, 1):
                s = smi_p.get(int(p)); fr = fp(s) if s else None
                r = rep_of.get(int(p), -1)
                rows.append(dict(arm=arm, mid=mid, group=grp[mid], rank=rank, w=float(w), smiles=s, truth_smiles=tru.at[mid, "smiles"],
                                 comp_smiles=comp_smi[mid], tc_truth=tc(ft, fr), tc_comp=tc(fc, fr),
                                 instrument=str(inst[r]) if r >= 0 else None, lib=str(lib[r]) if r >= 0 else None))
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(DG, "mech_neighbors_raw.parquet"), index=False)
    json.dump(X.summary(), open(os.path.join(DG, "mech_p093_summary.json"), "w"))
    summarize(df, X.summary())


def add_tc(df):
    """Tc を作り直す (FP は engine 2 の fp_and_mass、6,930 bit)。first run で fp が None になった場合の修復も兼ねる"""
    import p093_pairs as PP
    E, _ = PP.load_engine()
    if "m2" not in E._g:   # canon_key が _g に "te" だけ入れると fp_and_mass が _fp_init を飛ばして黙って None を返す
        E._fp_init()
    cache = {}

    def fp(s):
        if s not in cache:
            r = E.fp_and_mass(s) if isinstance(s, str) else None
            cache[s] = None if r is None else np.unpackbits(r[0])[:6930].astype(np.float32)
        return cache[s]

    def tc(a, b):
        if a is None or b is None:
            return np.nan
        i = float(a @ b)
        return i / (a.sum() + b.sum() - i + 1e-9)
    df = df.copy()
    df["tc_truth"] = [tc(fp(t), fp(x)) for t, x in zip(df.truth_smiles, df.smiles)]
    df["tc_comp"] = [tc(fp(c), fp(x)) for c, x in zip(df.comp_smiles, df.smiles)]
    bad = df[df.tc_truth.isna() | df.tc_comp.isna()]
    assert df.tc_truth.notna().mean() > 0.99 and df.tc_comp.notna().mean() > 0.99, ("Tc が作れない", len(bad), bad[["smiles", "truth_smiles", "comp_smiles"]].head(3).to_dict("records"))
    return df


def summarize(df, p93sum=None):
    df = add_tc(df)
    df.to_parquet(os.path.join(DG, "mech_neighbors.parquet"), index=False)
    # 分子ごとの要約
    def summ(g):
        t1 = g[g.tc_truth >= TC1]; c1 = g[g.tc_comp >= TC1]
        ap_t = float((g.tc_truth * g.w ** 3).max()); ap_c = float((g.tc_comp * g.w ** 3).max())
        return pd.Series(dict(n_truth_ref=len(t1), w_truth_max=float(t1.w.max()) if len(t1) else 0.0,
                              rank_truth_best=int(t1["rank"].min()) if len(t1) else 0,
                              n_comp_ref=len(c1), w_comp_max=float(c1.w.max()) if len(c1) else 0.0,
                              rank_comp_best=int(c1["rank"].min()) if len(c1) else 0,
                              truth_ref_timstof=bool((t1.instrument.astype(str).str.lower().str.replace("-", "").str.contains("timstof")).any()) if len(t1) else False,
                              ap_truth=ap_t, ap_comp=ap_c, ap_gap=ap_t - ap_c,
                              n_favor_comp=int((g.tc_comp > g.tc_truth).sum()), w3_favor_comp=float((g.w ** 3 * (g.tc_comp > g.tc_truth)).sum()),
                              w3_favor_truth=float((g.w ** 3 * (g.tc_truth > g.tc_comp)).sum())))
    per = df.groupby(["arm", "mid", "group"]).apply(summ).reset_index()
    for c in per.columns:
        if c not in ("arm", "mid", "group"):
            per[c] = per[c].astype(float)
    per.to_parquet(os.path.join(DG, "mech_per_molecule.parquet"), index=False)
    out = {}
    piv = per.pivot_table(index=["mid", "group"], columns="arm",
                          values=["w_truth_max", "w_comp_max", "ap_truth", "ap_comp", "ap_gap", "n_truth_ref", "rank_truth_best", "w3_favor_comp", "w3_favor_truth"])
    for gname in ("lost", "kept", "up"):
        s = piv.xs(gname, level="group")
        o = {}
        for v in ("w_truth_max", "w_comp_max", "ap_truth", "ap_comp", "ap_gap", "n_truth_ref", "rank_truth_best", "w3_favor_comp", "w3_favor_truth"):
            o[v] = dict(base=round(float(s[(v, "base")].median()), 4), live=round(float(s[(v, "live")].median()), 4),
                        d_median=round(float((s[(v, "live")] - s[(v, "base")]).median()), 4))
        o["n"] = int(len(s))
        o["frac_ap_comp_ge_truth"] = dict(base=round(float((s[("ap_gap", "base")] <= 0).mean()), 3), live=round(float((s[("ap_gap", "live")] <= 0).mean()), 3))
        o["frac_truth_w_down"] = round(float((s[("w_truth_max", "live")] < s[("w_truth_max", "base")] - 1e-6).mean()), 3)
        o["frac_comp_w_up"] = round(float((s[("w_comp_max", "live")] > s[("w_comp_max", "base")] + 1e-6).mean()), 3)
        out[gname] = o
    t1 = df[df.tc_truth >= TC1]
    out["truth_ref_instrument"] = {a: t1[t1.arm == a].instrument.astype(str).value_counts().head(8).to_dict() for a in ("base", "live")}
    out["truth_ref_lib"] = {a: t1[t1.arm == a].lib.astype(str).value_counts().head(8).to_dict() for a in ("base", "live")}
    out["p093_summary"] = p93sum
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, "mech.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    if "--summ" in sys.argv:   # 近傍の記録 (mech_neighbors.parquet) から要約だけ作り直す
        summarize(pd.read_parquet(os.path.join(DG, "mech_neighbors_raw.parquet")), json.load(open(os.path.join(DG, "mech_p093_summary.json"))))
    else:
        main()
