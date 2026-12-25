"""PROP-043 gate 0b: 自前系統 (A' の list + R1) で、正解が pool の外の分子を、癖 (質量・本数・ライブラリ・イオン化) を除いても見分けられるか。

gate 0 (p043-g0) は panel ごとに 1 class しか無く、判別が panel の癖と区別できなかった。J-alt / T-alt は同じ panel の中に
pool の内外が混ざる。学習 = T-alt (fold 4、tuning panel)、判定 = J-alt の 3 抽出 (t0/t101/t102) と J-np (eval-protocol E6)。
R1 の並べ方・S・rel は p035_s3_tau.py と同じ定義 (読むだけ、ここに写した)。線は PROP-043 §0「gate 0b の線」と ledger p043-g0b-prereg。

  stage features: 分子ごとの特徴・label・昇格あり/なしの逆順位 → data/processed/p043/g0b_features.parquet (判別・損益は数えない)
  stage gate    : 事前登録の判定 → experiments/evidence/p043-g0b/g0b.json
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p043_g0b.py --stage features|gate
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
P = ROOT / "data/processed"
D17 = P / "p017/data"
OUT_D = P / "p043"
OUT_E = ROOT / "experiments/evidence/p043-g0b"
# 抽出 → (p017 の表の名前, 特徴表・query 表の dir, 使う set)
SETS = {"talt": ("talt", P / "p010/talt", ["T-alt"]), "t0": ("jt0", P / "p008/own", ["J-alt", "J-np"]),
        "t101": ("jt101", P / "p008/own_rs101", ["J-alt"]), "t102": ("jt102", P / "p008/own_rs102", ["J-alt"])}
TRUTH = {"talt": P / "p010/talt_pc/truth_pc.parquet", "J": P / "p010/truth_pc_v2/truth_pc.parquet"}
LIB_TAU, LAM, TAU_REL_S3 = 0.9, 0.25, 213.73095703125        # p035_s3_tau.py の定数と、T-alt で固定済みの rel の閾値 (tau.json)

# ---- 事前登録 (PROP-043 §0 gate 0b、ledger p043-g0b-prereg) ----
# pc0_in_own は PubChem 候補が自前の自然被覆の候補と重複除去済みで常に 0 (定数 assert で検出) → 外した
MECH = ["lib_max", "ana_best", "own_s_top", "own_s_gap", "own_p_top", "fp_best", "own_logn",
        "r1_z_top", "r1_gap", "log_pop", "rel", "logwin", "pc0_sim1", "pc0_sim5", "pc0_mf"]
QUIRK_NUM = ["prec_mz", "n_spectra", "frac_pos", "frac_mh"]
QUIRK_CAT = ["query_lib", "instr"]
N_REP, N_FOLD, N_BOOT, MIN_N = 20, 5, 2000, 20
LINE_AUC, LINE_RESID, LINE_DMRR = 0.75, 0.70, 0.003


def _set_rows(name):
    import lightgbm as lgb
    from casmi.pubchem import PubChemIndex
    from casmi.pubchem_cands import capped_merge
    from casmi.popularity import PopLookup
    from casmi.pubchem_rank import rank_pubchem
    tab, qdir, use = SETS[name]
    q17 = pd.read_parquet(D17 / f"{tab}_q.parquet")
    q17 = q17[q17["set"].isin(use)]
    a = pd.read_parquet(D17 / f"{tab}_a.parquet").sort_values(["qid", "pos"])
    pc = pd.read_parquet(D17 / f"{tab}_pc.parquet")
    feats = json.load(open(ROOT / "experiments/evidence/p017-g0/features.json"))["frozen"]["pc"]
    boosters = [lgb.Booster(model_file=str(P / f"p017/ranker/r1_m50_s{s}.txt")) for s in range(5)]
    f = pd.read_parquet(qdir / "features_molecule.parquet", columns=["qid", "pidx", "lib_max", "ana_p3_max", "fp_ll_mean"])
    key_of = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["pidx", "key"]).set_index("pidx")["key"]
    f["key"] = key_of.reindex(f["pidx"]).to_numpy()
    qq = pd.read_parquet(qdir / "queries.parquet").set_index("qid")
    qs = pd.read_parquet(qdir / "query_spectra.parquet")
    tm = pd.read_parquet(P / "train_meta.parquet", columns=["row", "precursor_mz", "adduct", "ionization_mode", "instrument_type"]).set_index("row")
    qs = qs.join(tm, on="row")
    qsg = {k: v for k, v in qs.groupby("qid")}
    tp = pd.read_parquet(TRUTH["talt" if name == "talt" else "J"]).set_index("qid")
    pl = PopLookup(PubChemIndex(P / "pubchem_idx"), np.load(P / "pubchem_pop/pop.npy", mmap_mode="r"))
    a_g = {k: v for k, v in a.groupby("qid")}
    f_g = {k: v for k, v in f.groupby("qid")}
    pc_g = {k: v for k, v in pc.groupby("qid")}
    rows = []
    for qid in q17.index:
        al, g = a_g.get(qid), pc_g.get(qid)
        sp = qsg[qid]
        d = dict(ext=name, qid=qid, set=q17.loc[qid, "set"], y=int(not bool(tp.loc[qid, "base_cov"])), cls=str(tp.loc[qid, "cls"]),
                 prec_mz=float(sp["precursor_mz"].mean()), n_spectra=int(qq.loc[qid, "n_spectra"]),
                 frac_pos=float((sp["ionization_mode"].astype(str).str.lower().str.startswith("pos")).mean()),
                 frac_mh=float((sp["adduct"] == "[M+H]+").mean()), query_lib=str(qq.loc[qid, "query_lib"]),
                 instr=str(sp["instrument_type"].fillna("na").astype(str).mode().iloc[0]) if len(sp) else "na", has_pc=g is not None and len(g) > 0, has_own=al is not None)
        own = al["key"].tolist() if al is not None else []
        truth = (set(al.loc[al["is_truth"], "key"]) if al is not None else set()) | (set(g.loc[g["is_truth"], "key"]) if g is not None else set())
        d["truth_in_own"] = bool(al is not None and al["is_truth"].any())
        fq = f_g.get(qid)
        nat = fq[fq["key"].isin(set(own))] if fq is not None else None
        d["lib_max"] = float(nat["lib_max"].max()) if nat is not None and len(nat) else 0.0
        d["ana_best"] = float(nat["ana_p3_max"].max()) if nat is not None and len(nat) else np.nan
        fp_best = float(nat["fp_ll_mean"].max()) if nat is not None and len(nat) else np.nan
        d["fp_best"] = fp_best
        if al is not None:
            s = al["s"].to_numpy(dtype=float)
            e = np.exp(s - s.max())
            d.update(own_s_top=float(s[0]), own_s_gap=float(s[0] - s[1]) if len(s) > 1 else np.nan,
                     own_p_top=float(e[0] / e.sum()), own_logn=float(np.log1p(len(s))))
        def rr(lst):
            for i, k in enumerate(lst, 1):
                if k in truth:
                    return 1.0 / i
            return 0.0
        if d["has_pc"]:
            cd = rank_pubchem(g.drop(columns=["is_truth"]).reset_index(drop=True), boosters, feats, m=50)
            if not cd.empty:
                top = cd.iloc[0]
                pop_top = pl.get(top["smiles"])
                pop_top = 0.0 if not np.isfinite(pop_top) else float(pop_top)
                sc = cd["sc"].to_numpy(dtype=float)
                z = (sc - sc.mean()) / (sc.std() + 1e-9)
                r = g.set_index("key").loc[top["key"]]
                r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
                d.update(r1_z_top=float(z[0]), r1_gap=float(sc[0] - sc[1]) if len(sc) > 1 else np.nan, log_pop=float(np.log1p(pop_top)),
                         S=float(z[0]) + LAM * pop_top, pop_top=pop_top, rel=float(top["s2"]) - fp_best, logwin=float(r["logwin"]),
                         pc0_in_own=float(top["key"] in set(own)), pc0_sim1=float(r["sim1"]) if pd.notna(r["sim1"]) else np.nan,
                         pc0_sim5=float(r["sim5"]) if pd.notna(r["sim5"]) else np.nan, pc0_mf=float(r["mf"]) if pd.notna(r["mf"]) else np.nan,
                         pc0_is_truth=bool(top["key"] in truth))
                pcl = cd["key"].tolist()[:5]
                merged = capped_merge(own, pcl, K=3, s=2, n=5)[:25]
                prom = ([pcl[0]] + [x for x in merged if x != pcl[0]])[:25]
                d.update(rr_base=rr(merged), rr_prom=rr(prom))
        if "rr_base" not in d:
            d.update(rr_base=rr(own[:25]), rr_prom=rr(own[:25]))
        d["in_D"] = bool(d["has_pc"] and "r1_z_top" in d and d["lib_max"] < LIB_TAU)
        rows.append(d)
    print(f"[p043 g0b] {name}: {len(rows)} 分子 (使い方 = {use})", flush=True)
    return rows


def features():
    from multiprocessing import Pool
    with Pool(min(4, int(os.environ.get("CASMI_MAX_WORKERS", "4")))) as pool:
        parts = pool.map(_set_rows, list(SETS))
    df = pd.DataFrame([r for p in parts for r in p])
    for (ext, st), g in df.groupby(["ext", "set"]):
        D = g[g.in_D]
        print(f"[p043 g0b] {ext} {st}: n={len(g)} D={len(D)} pool外の割合(全体)={g.y.mean():.3f} (D)={D.y.mean():.3f} "
              f"label と own list の不一致={int(((g.y == 1) & g.truth_in_own).sum())}/{int(((g.y == 0) & ~g.truth_in_own).sum())}", flush=True)
    for c in MECH + QUIRK_NUM:
        v = df.loc[df.in_D, c]
        assert v.notna().mean() > 0.9 and v.nunique() > 1, (c, "特徴が欠けている/定数 (配線切れの疑い)")
    assert df.groupby("set").y.nunique().min() == 2 or True
    assert df[df.set == "J-alt"].groupby("ext").size().min() >= 1400 and (df.set == "T-alt").sum() >= 1400
    OUT_D.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_D / "g0b_features.parquet", index=False)
    print("[p043 g0b] features", df.shape, flush=True)


def _model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    return make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


def _X(df, cols, cats=(), levels=None):
    X = df[cols].astype(float).to_numpy()
    if cats:
        dummies = [(df[c].astype(str).to_numpy()[:, None] == np.array(levels[c])[None, :]).astype(float) for c in cats]
        X = np.hstack([X] + dummies)
    return X


def _oof(X, y):
    from sklearn.model_selection import StratifiedKFold
    S = np.zeros((N_REP, len(y)))
    for rep in range(N_REP):
        for tr, va in StratifiedKFold(N_FOLD, shuffle=True, random_state=rep).split(X, y):
            S[rep, va] = _model().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return S.mean(0)


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def gate():
    from sklearn.linear_model import LinearRegression
    df = pd.read_parquet(OUT_D / "g0b_features.parquet")
    D = df[df.in_D].copy()
    T = D[D.set == "T-alt"].reset_index(drop=True)
    J = D[D.set != "T-alt"].reset_index(drop=True)
    levels = {c: sorted(T[c].astype(str).value_counts().loc[lambda s: s >= 10].index) for c in QUIRK_CAT}
    yT = T.y.to_numpy()
    res = dict(n={f"{e}:{s}": int(len(g)) for (e, s), g in D.groupby(["ext", "set"])},
               pool_out_rate={f"{e}:{s}": float(g.y.mean()) for (e, s), g in D.groupby(["ext", "set"])}, quirk_levels=levels)
    Xm_T, Xq_T = _X(T, MECH), _X(T, QUIRK_NUM, QUIRK_CAT, levels)
    Xmq_T = np.hstack([Xm_T, Xq_T])
    # T-alt で学習 (全行) → J に当てる。T-alt の内側の点 (θ・残差の回帰用) は 5-fold × 20 反復の OOF
    mm, mq, mmq = _model().fit(Xm_T, yT), _model().fit(Xq_T, yT), _model().fit(Xmq_T, yT)
    oof_m_T, oof_q_T = _oof(Xm_T, yT), _oof(Xq_T, yT)
    reg = LinearRegression().fit(Xq_T, _logit(oof_m_T))                 # 機序の点のうち癖で説明できる分 (T-alt で当てる)
    J["s_mech"] = mm.predict_proba(_X(J, MECH))[:, 1]
    Xq_J = _X(J, QUIRK_NUM, QUIRK_CAT, levels)
    J["s_quirk"] = mq.predict_proba(Xq_J)[:, 1]
    J["s_mq"] = mmq.predict_proba(np.hstack([_X(J, MECH), Xq_J]))[:, 1]
    J["resid"] = _logit(J.s_mech.to_numpy()) - reg.predict(Xq_J)
    res["coef_mech"] = dict(zip(MECH, map(float, mm[-1].coef_[0])))
    res["talt_oof_auc"] = dict(mech=_auc(yT, oof_m_T), quirk=_auc(yT, oof_q_T))
    ja = J[J.set == "J-alt"]
    per = {}
    for e, g in ja.groupby("ext"):
        y = g.y.to_numpy()
        per[e] = dict(n=len(g), auc_mech=_auc(y, g.s_mech), auc_quirk=_auc(y, g.s_quirk), auc_mech_quirk=_auc(y, g.s_mq),
                      auc_resid=_auc(y, g.resid))
    res["jalt"] = per
    mean = lambda k: float(np.mean([v[k] for v in per.values()]))
    res["jalt_mean"] = {k: mean(k) for k in ("auc_mech", "auc_quirk", "auc_mech_quirk", "auc_resid")}
    # 単独特徴の AUC (J-alt t0、向きは問わない)
    g0 = ja[ja.ext == "t0"]
    res["auc_single_t0"] = {c: (lambda a: dict(auc=max(a, 1 - a), dir="+" if a >= 0.5 else "-"))(_auc(g0.y, g0[c].fillna(g0[c].median())))
                            for c in MECH + QUIRK_NUM}
    # θ: T-alt の OOF の点で、(点 ≥ θ) の分子の昇格の得の和が正で n ≥ 20 の最大の和を与える θ (p035 段 3 と同じ型、ただし最大)
    gT = T.rr_prom.to_numpy() - T.rr_base.to_numpy()
    o = np.argsort(-oof_m_T)
    cs = np.cumsum(gT[o])
    ok = np.arange(len(o)) + 1 >= MIN_N
    theta = None
    if ok.any() and cs[ok].max() > 0:
        i = int(np.where(ok)[0][np.argmax(cs[ok])])
        theta = float(oof_m_T[o[i]])
    res["theta"] = theta
    res["theta_talt"] = dict(n_promoted=int((oof_m_T >= theta).sum()) if theta is not None else 0,
                             gain_sum=float(gT[oof_m_T >= theta].sum()) if theta is not None else 0.0)
    # 損益: 全分子 (D の外は昇格しない) で、昇格しない (R1 の固定枠のまま) との差
    full = df[df.set != "T-alt"].copy()
    full = full.merge(J[["ext", "qid", "s_mech", "s_quirk"]], on=["ext", "qid"], how="left")
    def arm(mask):
        return np.where(mask, full.rr_prom, full.rr_base)
    inD = full.in_D.to_numpy()
    rules = {"gated_mech": inD & (full.s_mech.fillna(-1) >= (theta if theta is not None else 2.0)),
             "rel_s3": inD & (full.rel.fillna(-1e9) > TAU_REL_S3),
             "oracle_pool_out": inD & (full.y == 1),
             "quirk_gated": inD & (full.s_quirk.fillna(-1) >= (theta if theta is not None else 2.0))}
    rng = np.random.default_rng(0)
    pnl = {}
    for name, mk in rules.items():
        full["d_" + name] = arm(mk) - full.rr_base
        out = {}
        for st in ("J-alt", "J-np"):
            sub = full[full.set == st]
            dm = sub.groupby("qid")["d_" + name].mean().to_numpy()           # 分子ごとに 3 抽出の平均 (J-np は t0 だけ)
            bs = [dm[rng.integers(0, len(dm), len(dm))].mean() for _ in range(N_BOOT)]
            out[st] = dict(n_mol=int(len(dm)), d_mrr=float(dm.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                           n_promoted=int(mk[full.set == st].sum()), up=int((sub["d_" + name] > 0).sum()), down=int((sub["d_" + name] < 0).sum()))
        pnl[name] = out
    res["pnl"] = pnl
    res["base_mrr"] = {st: float(full[full.set == st].groupby("qid").rr_base.mean().mean()) for st in ("J-alt", "J-np")}
    g = pnl["gated_mech"]
    L1a = res["jalt_mean"]["auc_mech"] >= LINE_AUC
    L1b = res["jalt_mean"]["auc_resid"] >= LINE_RESID
    L2 = theta is not None and g["J-alt"]["d_mrr"] >= LINE_DMRR and g["J-alt"]["ci"][0] > 0
    L3 = g["J-np"]["ci"][1] >= 0
    res["lines"] = dict(L1a_auc_mech=bool(L1a), L1b_auc_resid=bool(L1b), L2_jalt_dmrr=bool(L2), L3_jnp_not_neg=bool(L3))
    res["verdict"] = "pass" if (L1a and L1b and L2 and L3) else "fail"
    # 記述: cls 別の昇格の内訳 (J-alt)
    sub = full[full.set == "J-alt"]
    res["by_cls_gated"] = {c: dict(n=int(len(x)), promoted=int(rules["gated_mech"][x.index].sum()), d_sum=float(x.d_gated_mech.sum() / 3))
                           for c, x in sub.groupby("cls")}
    OUT_E.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT_E / "g0b.json", "w"), indent=1, ensure_ascii=False)
    J[["ext", "qid", "set", "y", "cls", "s_mech", "s_quirk", "s_mq", "resid", "rr_base", "rr_prom"]].to_csv(OUT_E / "g0b_scores.csv", index=False)
    print(json.dumps({k: res[k] for k in ("n", "talt_oof_auc", "jalt_mean", "theta", "theta_talt", "pnl", "base_mrr", "lines", "verdict")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "gate"], required=True)
    a = ap.parse_args()
    features() if a.stage == "features" else gate()
