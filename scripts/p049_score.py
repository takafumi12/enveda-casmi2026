#!/usr/bin/env python3
"""PROP-049 gate 0: 選んだ spectrum だけの z (apos / amh) を、自前 J の 2 経路で基準と paired に比べ、§3 の規則で読む。

経路:
  R-a FPNet 単独 (強制挿入): 特徴表の正解行の fp_ll_mean_rk の最小 → 25 位以内で 1/rank、分母 = set の全分子 (p008_fpnet_alone.py と同じ)。t0 の J 4 panel
  R-b 自前 engine: A'v3 の決定的 ranker 5 本の score 平均 (ranker_det_v1/run1、学習し直さない) → CandExporter → 自然被覆の rr
      (scripts/eval_panels.py と同じ関数)。J-alt は 3 抽出の分子ごとの平均、J-np・J-c1 は t0
比較: 主は arm − ctl (ctl = 同じ計算経路で全 spectrum の z を作り直した基準。露出していない分子は既存の logits のまま = d 0)。
R0 identity: (a) base (既存の特徴表) の R-b の候補表が data/processed/p020/cands/F100/<抽出>/cands_bag.parquet と完全一致
  (b) base の R-a の分子ごとの rr が experiments/evidence/p038-g0/per_molecule.parquet の F と完全一致
  (c) 経路の対照: ctl と base で R-a・R-b の rr が違う分子が各 panel の 2% 以下
規則 (p049-prereg で固定、CI = 分子の復元抽出 2,000 回 seed 49 の 2.5-97.5%):
  段 1: MH+neg だけの層 (t0 の layer = neg_only) の amh − ctl が R-a J-e180 の CI 下端 > 0 かつ R-a J-np の平均 ≥ 0 かつ R-b J-np の平均 ≥ 0
        → X = amh、それ以外 X = apos
  H2: X が変える層 (apos: posnon・posnon+neg / amh: + neg_only) の R-a J-e180 の平均 < 0 → 閉じる。
      正解の順位が動いた分子 < 8 なら測定不能 → R-a J-np の同じ層の平均 > 0 なら通過、そうでなければ閉じる
  H1: X の R-b の J-np か J-c1 (panel 全体) の CI 上端 < 0 → 閉じる
  H3: X の R-b の J-alt (3 抽出平均) の平均 < −0.0036 かつ CI 上端 < 0 → 記録。加えて R-b の J-np の平均 ≤ 0 なら閉じる
  R-c: X の R-b の J-np か J-c1 の平均 < 0 なら R-c (F100+R1) を回す (H1 を R-c にも当てるまで判定を保留)
出力: experiments/evidence/p049-g0/{gate.json, per_molecule.parquet}、候補表 data/processed/p049/cands/<variant>/<抽出>/cands_bag.parquet
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p049_score.py
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates  # noqa: E402
from eval_panels import baseline_sources  # noqa: E402
from p011_common import CandExporter  # noqa: E402

P = os.path.join(ROOT, "data/processed")
EV = os.path.join(ROOT, "experiments/evidence/p049-g0")
TAGS = {"t0": ("p020/f100", ["J-np", "J-alt", "J-c1", "J-e180"]), "t101": ("p020/f100_rs101", ["J-alt"]),
        "t102": ("p020/f100_rs102", ["J-alt"])}
NAT = ["J-alt", "J-np", "J-c1"]
VARS = ["base", "ctl", "apos", "amh"]
SEED, NB, TIE = 49, 2000, 0.0036
X_LAYERS = {"apos": ["posnon", "posnon+neg"], "amh": ["posnon", "posnon+neg", "neg_only"]}


def ci(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(d, changed=None):
    d = np.asarray(d, float)
    out = {"n": int(len(d)), "mean": float(d.mean()) if len(d) else float("nan"), "ci": ci(d),
           "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum())}
    if changed is not None:
        out["n_rank_changed"] = int(np.asarray(changed).sum())
    return out


def feat(var, tag):
    if var == "base":
        d = os.path.join(P, TAGS[tag][0])
        q = pd.read_parquet(os.path.join(d, "queries.parquet")).set_index("qid")
        f = pd.read_parquet(os.path.join(d, "features_molecule.parquet"))
        return f[f["qid"].map(q["set"]).str.startswith("J-")].reset_index(drop=True)
    return pd.read_parquet(os.path.join(P, f"p049/feat/{var}/{tag}.parquet"))


def fp_alone(f, q):
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    js = q.index[q["set"].isin(["J-alt", "J-np", "J-c1", "J-e180"])]
    t = t.reindex(js)
    rr = pd.Series(np.where(t <= 25, 1 / t, 0.0), index=js).fillna(0.0)
    return rr, t.fillna(0)


def main():
    os.makedirs(EV, exist_ok=True)
    q = pd.read_parquet(os.path.join(P, "p002/queries.parquet")).set_index("qid")
    models = [lgb.Booster(model_file=os.path.join(P, f"ranker_det_v1/run1/models/A_s{s}.txt")) for s in range(5)]
    cols = models[0].feature_name()
    ex = CandExporter()
    srcs, j_keys = baseline_sources()
    cover = {p: coverage_keys(srcs, j_keys, p)[0] for p in NAT}
    declared = {s.name for s in srcs}
    sel0 = pd.read_parquet(os.path.join(P, "p049/sel_t0.parquet"))
    layer = sel0.groupby("qid")["layer"].first()
    ptype = sel0[sel0["cls"] == "posnon"].groupby("qid")["adduct"].agg(lambda x: "+".join(sorted(set(x))))
    rep = {"R0": {}}
    ra, rk, rb = {}, {}, {}           # R-a rr / R-a 正解順位 (t0) / R-b rr [panel][tag]
    for var in VARS:
        for tag, (_, panels) in TAGS.items():
            f = feat(var, tag)
            s = np.mean([m.predict(f[cols], num_iteration=m.best_iteration) for m in models], axis=0)
            c = ex.export(f, s, panels)
            if var == "base":
                ref = pd.read_parquet(os.path.join(P, f"p020/cands/F100/{tag}/cands_bag.parquet"))
                # 保存済みの key 列は読み戻すと str 型 (空 list の行は None → 欠測) になるので、値で比べる
                same = len(ref) == len(c) and all(
                    (ref[k].astype(object).fillna("").to_numpy() == c[k].astype(object).fillna("").to_numpy()).all()
                    for k in ("qid", "key", "pos", "source"))
                rep["R0"][f"cands_identity_{tag}"] = bool(same)
                assert same, f"R0 (a) 不通過: {tag} の base の候補表が p020/cands/F100 と違う"
            else:
                od = os.path.join(P, f"p049/cands/{var}/{tag}")
                os.makedirs(od, exist_ok=True)
                c.to_parquet(os.path.join(od, "cands_bag.parquet"), index=False)
            for p in NAT:
                if p not in panels:
                    continue
                r = ranks_from_candidates(c, q, p, cover[p], declared)
                rb.setdefault(var, {}).setdefault(p, {})[tag] = natural_table(q, r, cover[p], p)["rr"]
            if tag == "t0":
                ra[var], rk[var] = fp_alone(f, q)
            print(var, tag, "done", flush=True)
    # R0 (b): FP 単独の base が p038 の F と一致
    p38 = pd.read_parquet(os.path.join(ROOT, "experiments/evidence/p038-g0/per_molecule.parquet")).set_index("qid")["F"]
    dif = (ra["base"].reindex(p38.index) - p38).abs()
    rep["R0"]["fp_alone_vs_p038_F_max_abs"] = float(dif.max())
    assert dif.max() < 1e-9, f"R0 (b) 不通過: FP 単独の base が p038 の F と違う (max {dif.max()})"
    # 分子ごとの表
    sets = q["set"]
    mol = pd.DataFrame({"set": sets[ra["base"].index], "layer": layer.reindex(ra["base"].index).fillna("noMH"),
                        "posnon_types": ptype.reindex(ra["base"].index)})
    for v in VARS:
        mol[f"ra_{v}"] = ra[v]
        mol[f"rk_{v}"] = rk[v]
    rbm = {}
    for v in VARS:
        for p in NAT:
            tabs = rb[v][p]
            rbm[(v, p)] = pd.concat(tabs.values(), axis=1).mean(1) if p == "J-alt" else tabs["t0"]
            for tag, s_ in tabs.items():
                mol.loc[s_.index, f"rb_{v}_{tag}"] = s_
            mol.loc[rbm[(v, p)].index, f"rb_{v}_mean"] = rbm[(v, p)]
    # R0 (c): 経路の対照 ctl vs base
    ctlc = {}
    for p in ["J-alt", "J-np", "J-c1", "J-e180"]:
        m = mol["set"] == p
        ctlc[f"ra_{p}"] = float((mol.loc[m, "ra_ctl"] != mol.loc[m, "ra_base"]).mean())
        if p in NAT:
            ctlc[f"rb_{p}"] = float((rbm[("ctl", p)] != rbm[("base", p)]).mean())
    rep["R0"]["ctl_vs_base_changed_frac"] = ctlc
    rep["R0"]["path_control_ok"] = bool(max(ctlc.values()) <= 0.02)
    if not rep["R0"]["path_control_ok"]:
        rep["verdict"] = "invalid (R0 (c): ctl と base の差が 2% 超)"
        json.dump(rep, open(os.path.join(EV, "gate.json"), "w"), ensure_ascii=False, indent=1)
        mol.to_parquet(os.path.join(EV, "per_molecule.parquet"))
        raise SystemExit(rep["verdict"])

    def da(arm, p, layers=None):
        m = mol["set"] == p
        if layers is not None:
            m &= mol["layer"].isin(layers)
        x = mol[m]
        return x[f"ra_{arm}"] - x["ra_ctl"], x[f"rk_{arm}"] != x["rk_ctl"]

    def db(arm, p, layers=None):
        d = rbm[(arm, p)] - rbm[("ctl", p)]
        if layers is not None:
            d = d[mol.loc[d.index, "layer"].isin(layers)]
        return d

    # 段 1
    s1 = {"ra_Je180_negonly": summ(*da("amh", "J-e180", ["neg_only"])),
          "ra_Jnp_negonly": summ(*da("amh", "J-np", ["neg_only"])),
          "rb_Jnp_negonly": summ(db("amh", "J-np", ["neg_only"]))}
    c1 = s1["ra_Je180_negonly"]["ci"][0] > 0
    c2 = s1["ra_Jnp_negonly"]["mean"] >= 0
    c3 = s1["rb_Jnp_negonly"]["mean"] >= 0
    X = "amh" if (c1 and c2 and c3) else "apos"
    s1.update(cond=[bool(c1), bool(c2), bool(c3)], X=X)
    rep["stage1"] = s1
    # H2
    d, ch = da(X, "J-e180", X_LAYERS[X])
    h2 = {"ra_Je180_X": summ(d, ch)}
    if int(ch.sum()) < 8:
        d2, ch2 = da(X, "J-np", X_LAYERS[X])
        h2["unmeasurable"] = True
        h2["ra_Jnp_X"] = summ(d2, ch2)
        h2["close"] = bool(not (h2["ra_Jnp_X"]["mean"] > 0))
    else:
        h2["unmeasurable"] = False
        h2["close"] = bool(h2["ra_Je180_X"]["mean"] < 0)
    rep["H2"] = h2
    # H1・H3・R-c
    h1 = {p: summ(db(X, p)) for p in ["J-np", "J-c1"]}
    h1["close"] = bool(any(h1[p]["ci"][1] < 0 for p in ["J-np", "J-c1"]))
    rep["H1"] = h1
    h3 = {"J-alt": summ(db(X, "J-alt"))}
    h3["flag"] = bool(h3["J-alt"]["mean"] < -TIE and h3["J-alt"]["ci"][1] < 0)
    h3["close"] = bool(h3["flag"] and h1["J-np"]["mean"] <= 0)
    rep["H3"] = h3
    rep["Rc_needed"] = bool(h1["J-np"]["mean"] < 0 or h1["J-c1"]["mean"] < 0)
    if h2["close"] or h1["close"] or h3["close"]:
        rep["verdict"] = "closed-at-gate0 (" + ",".join(k for k, v in (("H2", h2["close"]), ("H1", h1["close"]),
                                                                       ("H3", h3["close"])) if v) + ")"
    elif rep["Rc_needed"]:
        rep["verdict"] = "pending-Rc (R-b の J-np か J-c1 が負 → F100+R1 で H1 を確かめる)"
    else:
        rep["verdict"] = "pass → LB"
    # 記述
    desc = {}
    for arm in ("apos", "amh"):
        for p in ["J-e180", "J-np", "J-c1", "J-alt"]:
            desc[f"ra_{arm}_{p}_all"] = summ(*da(arm, p))
            for lay in ["posnon", "posnon+neg", "neg_only"]:
                desc[f"ra_{arm}_{p}_{lay}"] = summ(*da(arm, p, [lay]))
        for p in NAT:
            desc[f"rb_{arm}_{p}_all"] = summ(db(arm, p))
            for lay in ["posnon", "posnon+neg", "neg_only"]:
                desc[f"rb_{arm}_{p}_{lay}"] = summ(db(arm, p, [lay]))
        for tag in ("t0", "t101", "t102"):
            dd = mol[f"rb_{arm}_{tag}"] - mol[f"rb_ctl_{tag}"]
            desc[f"rb_{arm}_J-alt_{tag}"] = summ(dd[mol["set"] == "J-alt"].dropna())
    # posnon の型の層 (X、R-a)
    for p in ["J-e180", "J-np"]:
        m = (mol["set"] == p) & mol["posnon_types"].notna()
        for tname, pat in (("Na", r"\[M\+Na\]"), ("NH4", r"NH4"), ("K", r"\[M\+K\]"), ("H2O", r"H2O")):
            mm = m & mol["posnon_types"].str.contains(pat, regex=True, na=False)
            x = mol[mm]
            desc[f"ra_{X}_{p}_has_{tname}"] = summ(x[f"ra_{X}"] - x["ra_ctl"], x[f"rk_{X}"] != x["rk_ctl"])
    # PROP-048 で見た J-e180 の分子を除いた H2
    t48 = pd.read_parquet(os.path.join(P, "p048/tasks_meta.parquet"))
    seen = set("J-e180:" + t48.loc[(t48["panel"] == "J-e180") & t48["variants"].str.contains("mh"), "molecule_id"])
    m = (mol["set"] == "J-e180") & mol["layer"].isin(X_LAYERS[X]) & ~mol.index.isin(seen)
    desc[f"ra_{X}_J-e180_X_excl_p048"] = summ(mol.loc[m, f"ra_{X}"] - mol.loc[m, "ra_ctl"])
    desc["p048_seen_in_Je180_X"] = int(((mol["set"] == "J-e180") & mol["layer"].isin(X_LAYERS[X]) & mol.index.isin(seen)).sum())
    # 水準
    lvl = {}
    for v in ("ctl", "apos", "amh"):
        for p in NAT:
            lvl[f"rb_{v}_{p}"] = float(rbm[(v, p)].mean())
        for p in ["J-alt", "J-np", "J-c1", "J-e180"]:
            lvl[f"ra_{v}_{p}"] = float(mol.loc[mol["set"] == p, f"ra_{v}"].mean())
    rep["levels"] = lvl
    rep["describe"] = desc
    mol.to_parquet(os.path.join(EV, "per_molecule.parquet"))
    json.dump(rep, open(os.path.join(EV, "gate.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("R0", "stage1", "H2", "H1", "H3", "Rc_needed", "verdict")}, ensure_ascii=False, indent=1))
    print("DONE p049_score", flush=True)


if __name__ == "__main__":
    main()
