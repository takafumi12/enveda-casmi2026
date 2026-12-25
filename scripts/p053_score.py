#!/usr/bin/env python3
"""PROP-053 gate 0: 重み付きの z (x = X、wa = A-pos を加重の経路で) を、自前 J の 2 経路で対照と paired に比べ、p053-prereg の線で読む。

経路 (p049_score.py と同じ関数):
  R-a FPNet 単独 (強制挿入): 特徴表の正解行の fp_ll_mean_rk の最小 → 25 位以内で 1/rank、分母 = set の全分子。t0 の J 4 panel
  R-b 自前 engine: ranker_det_v1/run1 の 5 本の score 平均 → CandExporter → 自然被覆の rr。J-alt は 3 抽出の分子ごとの平均、J-np・J-c1 は t0
変種: stored = 既存の特徴表 / base = 既存の logits に一様の重み (加重の経路) / ctl = 対照の行に一様の重み / wa / x
R0: (a) stored の R-b の候補表が p020/cands/F100 と完全一致、stored の R-a が p038-g0 の F と一致
    (a') base・ctl と stored で R-a・R-b の rr が違う分子が各 panel 2% 以下
    (b) wa と p049-g0 の apos で R-a・R-b の rr が違う分子が各 panel 2% 以下
    (c) x で 1 本の分子の rr が stored と完全一致
規則 (p053-prereg): H1 = x − ctl の R-b の J-np か J-c1 の CI 上端 < 0 → 閉じる / H3 = R-b の J-alt の点 < −0.0036 かつ CI 上端 < 0 → 閉じる /
  H2 = R-a の J-alt の点 <= 0 → 閉じる / R-c = R-b の J-np か J-c1 の点 < 0 → 保留 / V = x − wa の R-b J-alt と R-a J-alt (全体・L1・L2-L4) を記録
出力: experiments/evidence/p053-g0/{gate.json, per_molecule.parquet}、候補表 data/processed/p053/cands/<variant>/<抽出>/cands_bag.parquet
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p053_score.py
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
EV = os.path.join(ROOT, "experiments/evidence/p053-g0")
TAGS = {"t0": ("p020/f100", ["J-np", "J-alt", "J-c1", "J-e180"]), "t101": ("p020/f100_rs101", ["J-alt"]),
        "t102": ("p020/f100_rs102", ["J-alt"])}
NAT = ["J-alt", "J-np", "J-c1"]
PANELS = ["J-alt", "J-np", "J-c1", "J-e180"]
VARS = ["stored", "base", "ctl", "wa", "x"]
SEED, NB, TIE = 53, 2000, 0.0036
LAYS = ["L1", "L2", "L3", "L4"]


def ci(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(d):
    d = np.asarray(d, float)
    return {"n": int(len(d)), "mean": float(d.mean()) if len(d) else float("nan"), "ci": ci(d),
            "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum())}


def feat(var, tag):
    if var == "stored":
        d = os.path.join(P, TAGS[tag][0])
        q = pd.read_parquet(os.path.join(d, "queries.parquet")).set_index("qid")
        f = pd.read_parquet(os.path.join(d, "features_molecule.parquet"))
        return f[f["qid"].map(q["set"]).str.startswith("J-")].reset_index(drop=True)
    return pd.read_parquet(os.path.join(P, f"p053/feat/{var}/{tag}.parquet"))


def fp_alone(f, q):
    t = f[f["is_truth"]].groupby("qid")["fp_ll_mean_rk"].min()
    js = q.index[q["set"].isin(PANELS)]
    t = t.reindex(js)
    return pd.Series(np.where(t <= 25, 1 / t, 0.0), index=js).fillna(0.0)


def main():
    os.makedirs(EV, exist_ok=True)
    q = pd.read_parquet(os.path.join(P, "p002/queries.parquet")).set_index("qid")
    models = [lgb.Booster(model_file=os.path.join(P, f"ranker_det_v1/run1/models/A_s{s}.txt")) for s in range(5)]
    cols = models[0].feature_name()
    ex = CandExporter()
    srcs, j_keys = baseline_sources()
    cover = {p: coverage_keys(srcs, j_keys, p)[0] for p in NAT}
    declared = {s.name for s in srcs}
    jw0 = pd.read_parquet(os.path.join(P, "p053/jw_t0.parquet"))
    lay0 = jw0.groupby("qid")["layer"].first()
    ptype = jw0[jw0["layer"] == "L1"].groupby("qid")["adduct"].agg(lambda x: "+".join(sorted(set(x) - {"[M+H]+"})))
    rep = {"R0": {}}
    ra, rb = {}, {}
    for var in VARS:
        for tag, (_, panels) in TAGS.items():
            f = feat(var, tag)
            s = np.mean([m.predict(f[cols], num_iteration=m.best_iteration) for m in models], axis=0)
            c = ex.export(f, s, panels)
            if var == "stored":
                ref = pd.read_parquet(os.path.join(P, f"p020/cands/F100/{tag}/cands_bag.parquet"))
                same = len(ref) == len(c) and all(
                    (ref[k].astype(object).fillna("").to_numpy() == c[k].astype(object).fillna("").to_numpy()).all()
                    for k in ("qid", "key", "pos", "source"))
                rep["R0"][f"cands_identity_{tag}"] = bool(same)
                assert same, f"R0 (a) 不通過: {tag} の stored の候補表が p020/cands/F100 と違う"
            else:
                od = os.path.join(P, f"p053/cands/{var}/{tag}")
                os.makedirs(od, exist_ok=True)
                c.to_parquet(os.path.join(od, "cands_bag.parquet"), index=False)
            for p in NAT:
                if p in panels:
                    r = ranks_from_candidates(c, q, p, cover[p], declared)
                    rb.setdefault(var, {}).setdefault(p, {})[tag] = natural_table(q, r, cover[p], p)["rr"]
            if tag == "t0":
                ra[var] = fp_alone(f, q)
            print(var, tag, "done", flush=True)
    p38 = pd.read_parquet(os.path.join(ROOT, "experiments/evidence/p038-g0/per_molecule.parquet")).set_index("qid")["F"]
    dif = (ra["stored"].reindex(p38.index) - p38).abs()
    rep["R0"]["fp_alone_vs_p038_F_max_abs"] = float(dif.max())
    assert dif.max() < 1e-9, "R0 (a) 不通過: FP 単独の stored が p038 の F と違う"
    mol = pd.DataFrame({"set": q["set"].reindex(ra["stored"].index), "layer": lay0.reindex(ra["stored"].index).fillna("L5"),
                        "posnon_types": ptype.reindex(ra["stored"].index)})
    for v in VARS:
        mol[f"ra_{v}"] = ra[v]
    rbm = {}
    for v in VARS:
        for p in NAT:
            tabs = rb[v][p]
            rbm[(v, p)] = pd.concat(tabs.values(), axis=1).mean(axis=1) if p == "J-alt" else tabs["t0"]
            for tag, s_ in tabs.items():
                mol.loc[s_.index, f"rb_{v}_{tag}"] = s_
            mol.loc[rbm[(v, p)].index, f"rb_{v}_mean"] = rbm[(v, p)]
    # R0 (a')・(b)・(c)
    p49 = pd.read_parquet(os.path.join(ROOT, "experiments/evidence/p049-g0/per_molecule.parquet"))
    chk = {}
    for p in PANELS:
        m = mol["set"] == p
        for v in ("base", "ctl"):
            chk[f"ra_{v}_vs_stored_{p}"] = float((mol.loc[m, f"ra_{v}"] != mol.loc[m, "ra_stored"]).mean())
            if p in NAT:
                chk[f"rb_{v}_vs_stored_{p}"] = float((rbm[(v, p)] != rbm[("stored", p)]).mean())
        a = p49.loc[p49["set"] == p, "ra_apos"]
        chk[f"ra_wa_vs_p049apos_{p}"] = float((mol.loc[a.index, "ra_wa"] != a).mean())
        if p in NAT:
            b = p49.loc[p49["set"] == p, "rb_apos_mean"].dropna()
            chk[f"rb_wa_vs_p049apos_{p}"] = float((mol.loc[b.index, "rb_wa_mean"] - b).abs().gt(1e-12).mean())
    single = mol["layer"] == "L5"
    chk["x_single_ra_diff"] = int((mol.loc[single, "ra_x"] != mol.loc[single, "ra_stored"]).sum())
    # 1 本の分子は抽出ごとに違う (J-alt の t101・t102 は t0 と本数が違う) → 抽出ごとの本数で、その抽出の rr を比べる
    nb = 0
    for tag in TAGS:
        nq = pd.read_parquet(os.path.join(P, f"p053/jw_{tag}.parquet")).groupby("qid").size()
        one = nq.index[nq == 1].intersection(mol.index)
        d = (mol.loc[one, f"rb_x_{tag}"] - mol.loc[one, f"rb_stored_{tag}"]).dropna()
        nb += int((d.abs() > 1e-12).sum())
    chk["x_single_rb_diff"] = nb
    rep["R0"]["checks"] = chk
    ok = max(v for k, v in chk.items() if k.endswith(tuple(PANELS))) <= 0.02 and chk["x_single_ra_diff"] == 0 and chk["x_single_rb_diff"] == 0
    rep["R0"]["ok"] = bool(ok)
    if not ok:
        rep["verdict"] = "invalid (R0)"
        json.dump(rep, open(os.path.join(EV, "gate.json"), "w"), ensure_ascii=False, indent=1)
        mol.to_parquet(os.path.join(EV, "per_molecule.parquet"))
        raise SystemExit(rep["verdict"] + " " + json.dumps(chk))

    def da(a, b, p, lays=None):
        m = mol["set"] == p
        if lays is not None:
            m &= mol["layer"].isin(lays)
        return mol.loc[m, f"ra_{a}"] - mol.loc[m, f"ra_{b}"]

    def db(a, b, p, lays=None):
        d = rbm[(a, p)] - rbm[(b, p)]
        if lays is not None:
            d = d[mol.loc[d.index, "layer"].isin(lays)]
        return d

    h1 = {p: summ(db("x", "ctl", p)) for p in ["J-np", "J-c1"]}
    h1["close"] = bool(any(h1[p]["ci"][1] < 0 for p in ["J-np", "J-c1"]))
    h3 = {"J-alt": summ(db("x", "ctl", "J-alt"))}
    h3["close"] = bool(h3["J-alt"]["mean"] < -TIE and h3["J-alt"]["ci"][1] < 0)
    h2 = {"J-alt": summ(da("x", "ctl", "J-alt"))}
    h2["close"] = bool(h2["J-alt"]["mean"] <= 0)
    rc = bool(h1["J-np"]["mean"] < 0 or h1["J-c1"]["mean"] < 0)
    V = {"rb_Jalt_x_vs_wa": summ(db("x", "wa", "J-alt")), "ra_Jalt_x_vs_wa": summ(da("x", "wa", "J-alt")),
         "ra_Jalt_x_vs_wa_L1": summ(da("x", "wa", "J-alt", ["L1"])),
         "ra_Jalt_x_vs_wa_L2-L4": summ(da("x", "wa", "J-alt", ["L2", "L3", "L4"])),
         "rb_Jalt_x_vs_wa_L2-L4": summ(db("x", "wa", "J-alt", ["L2", "L3", "L4"]))}
    rep.update(H1=h1, H3=h3, H2=h2, Rc_needed=rc, V=V)
    closes = [k for k, v in (("H1", h1["close"]), ("H3", h3["close"]), ("H2", h2["close"])) if v]
    if closes:
        rep["verdict"] = "closed-at-gate0 (" + ",".join(closes) + ")"
    elif rc:
        rep["verdict"] = "pending-Rc (R-b の J-np か J-c1 が負 → F100+R1 で H1 を確かめる)"
    else:
        rep["verdict"] = "pass → LB"
    desc = {}
    for a, b in (("x", "ctl"), ("wa", "ctl"), ("x", "wa")):
        for p in PANELS:
            desc[f"ra_{a}-{b}_{p}"] = summ(da(a, b, p))
            for L in LAYS:
                desc[f"ra_{a}-{b}_{p}_{L}"] = summ(da(a, b, p, [L]))
        for p in NAT:
            desc[f"rb_{a}-{b}_{p}"] = summ(db(a, b, p))
            for L in LAYS:
                desc[f"rb_{a}-{b}_{p}_{L}"] = summ(db(a, b, p, [L]))
        for tag in ("t0", "t101", "t102"):
            dd = (mol[f"rb_{a}_{tag}"] - mol[f"rb_{b}_{tag}"])[mol["set"] == "J-alt"].dropna()
            desc[f"rb_{a}-{b}_J-alt_{tag}"] = summ(dd)
    for p in ["J-alt", "J-np", "J-e180"]:
        m = (mol["set"] == p) & mol["posnon_types"].notna()
        for tname, pat in (("Na", r"\[M\+Na\]"), ("NH4", r"NH4"), ("K", r"\[M\+K\]"), ("H2O", r"H2O")):
            x = mol[m & mol["posnon_types"].str.contains(pat, regex=True, na=False)]
            desc[f"ra_x-ctl_{p}_L1_has_{tname}"] = summ(x["ra_x"] - x["ra_ctl"])
            desc[f"ra_x-wa_{p}_L1_has_{tname}"] = summ(x["ra_x"] - x["ra_wa"])
    rep["claim_part2_Jalt_Ra_L2L4_x_vs_wa_sign"] = float(np.sign(V["ra_Jalt_x_vs_wa_L2-L4"]["mean"]))
    rep["levels"] = {**{f"rb_{v}_{p}": float(rbm[(v, p)].mean()) for v in VARS for p in NAT},
                     **{f"ra_{v}_{p}": float(mol.loc[mol["set"] == p, f"ra_{v}"].mean()) for v in VARS for p in PANELS}}
    rep["describe"] = desc
    mol.to_parquet(os.path.join(EV, "per_molecule.parquet"))
    json.dump(rep, open(os.path.join(EV, "gate.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("R0", "H1", "H3", "H2", "Rc_needed", "V", "verdict")}, ensure_ascii=False, indent=1))
    print("DONE p053_score", flush=True)


if __name__ == "__main__":
    main()
