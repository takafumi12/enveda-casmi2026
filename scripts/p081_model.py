"""PROP-081 学習した対の判別器 (規則 = experiments/evidence/p081-prereg/rules.json、ledger p081-prereg)。.venv で動かす。

  --stage train  data/processed/p081/feat/train.parquet (scripts/p081_feat.py --set train) で判別器を学習し、内部の検証
                 (学習の分子の 20%、md5('p081v:'+group_id)) で帯 [0.80, 0.90) の対の正答率を B0 と比べて、候補 3 つ
                 (LR・GBM・GBMw) から 1 つを選ぶ。J は見ない
                 出力: data/processed/p081/models.pkl・experiments/evidence/p081-gate/internal.json
  --stage read   J (scripts/p081_feat.py --set J) で読む。主の層 = J-alt の MSG 外 (p075 と同じ分子・対・md5('p075:'+mid) の分け方)
                 出力: experiments/evidence/p081-gate/{read.json,per_molecule.parquet}
判別器の出力は反対称: L(a, b) = (f(a, b) − f(b, a)) / 2 (f = 対 (a, b) の logit、反対称の特徴は入れ替えで符号を反転)。
L > 0 なら a が上。B0 の勝ち負けは候補の点 (B0a > B0b、同点は a の負け) で p075 の pair_table と同じ。
実行: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p081_model.py --stage train|read
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p075_read import Scores, half, rr_of, rr_scores  # noqa: E402  (half = md5('p075:'+mid))
from casmi.metric import bootstrap_ci, paired_delta_ci  # noqa: E402  (p075_read が src を path に入れる)

P81 = ROOT / "data/processed/p081"
EV = ROOT / "experiments/evidence/p081-gate"
BAND = (0.80, 0.90)
REGIONS = {"none": None, "band": (0.80, 0.90), "ge80": (0.80, 9.0), "all": (-9.0, 9.0)}
MAIN = "J-alt_msg_out"
SEED = 81


def md5f(x) -> float:
    return int(hashlib.md5(str(x).encode()).hexdigest()[:12], 16) / 16 ** 12


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def ci_mean(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    lo, hi = bootstrap_ci(x)
    return {"n": int(len(x)), "mean": r4(x.mean()), "ci": [r4(lo), r4(hi)]}


def ci_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return {"n": 0}
    m, (lo, hi) = paired_delta_ci(a, b)
    return {"n": int(len(a)), "base": r4(a.mean()), "var": r4(b.mean()), "d": r4(m), "ci": [r4(lo), r4(hi)],
            "n_up": int((b > a).sum()), "n_down": int((b < a).sum())}


def cols(df):
    anti = sorted(c for c in df.columns if c.startswith("d_"))
    sym = sorted(c for c in df.columns if c.startswith("s_")) + ["n_spec"]
    return anti, sym


class Disc:
    """反対称の判別器。kind = lr (反対称の特徴だけ・切片なし) / gbm / gbmw (pp ≥ 0.7 の対に重み 5)。"""

    def __init__(self, kind, anti, sym):
        self.kind, self.anti, self.sym = kind, anti, sym

    def _x(self, df, flip):
        a = df[self.anti].to_numpy(float) * (-1.0 if flip else 1.0)
        if self.kind == "lr":
            return a
        return np.hstack([a, df[self.sym].to_numpy(float)])

    def fit(self, df):
        """df = (正解, decoy) の対。鏡像 (decoy, 正解) を label 0 で足して学習する。"""
        X = np.vstack([self._x(df, False), self._x(df, True)])
        y = np.r_[np.ones(len(df)), np.zeros(len(df))]
        if self.kind == "lr":
            from sklearn.linear_model import LogisticRegression
            X = np.nan_to_num(X)
            self.sd = X.std(0) + 1e-12
            self.m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(X / self.sd, y)
            return self
        import lightgbm as lgb
        w = np.ones(len(X))
        if self.kind == "gbmw":
            hi = (df.s_pp.to_numpy() >= 0.7)
            w = np.where(np.r_[hi, hi], 5.0, 1.0)
        es = np.array([md5f(f"p081es:{m}") < 0.1 for m in df.mid])
        es2 = np.r_[es, es]
        prm = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True,
                   force_row_wise=True, num_threads=int(os.environ.get("CASMI_MAX_WORKERS", "8")))
        dtr = lgb.Dataset(X[~es2], y[~es2], weight=w[~es2])
        dva = lgb.Dataset(X[es2], y[es2], weight=w[es2])
        self.m = lgb.train(prm, dtr, num_boost_round=3000, valid_sets=[dva],
                           callbacks=[lgb.early_stopping(100, verbose=False)])
        self.best_iter = int(self.m.best_iteration)
        return self

    def raw(self, X):
        if self.kind == "lr":
            return self.m.decision_function(np.nan_to_num(X) / self.sd)
        return self.m.predict(X, num_iteration=self.best_iter, raw_score=True)

    def logit(self, df):
        return 0.5 * (self.raw(self._x(df, False)) - self.raw(self._x(df, True)))


def in_reg(pp, reg):
    if reg is None:
        return np.zeros(len(pp), bool)
    return (pp >= reg[0]) & (pp < reg[1])


def pair_eval(df, L, reg_apply):
    """対ごとの勝ち (a が正解の向き)。B0 と、区間 reg_apply で判別器に置き換えた腕。"""
    b0 = (df.B0a.to_numpy() > df.B0b.to_numpy()).astype(float)
    d = np.where(in_reg(df.s_pp.to_numpy(), reg_apply), (L > 0).astype(float), b0)
    return b0, d


def mol_table(df, b0, d):
    pp = df.s_pp.to_numpy()
    band = in_reg(pp, BAND)
    t = pd.DataFrame({"mid": df.mid.to_numpy(), "b0": b0, "d": d, "band": band})
    out = {}
    for name, m in (("band", band), ("out", ~band), ("all", np.ones(len(t), bool))):
        g = t[m].groupby("mid")[["b0", "d"]].mean()
        out[name] = g
    return out


def summarize(mt, mids=None):
    res = {}
    for k, g in mt.items():
        if mids is not None:
            g = g[g.index.isin(mids)]
        res[k] = {"B0": ci_mean(g.b0), "D": ci_mean(g.d), "delta": ci_delta(g.b0.to_numpy(), g.d.to_numpy())}
    return res


def by_pp_bins(df, b0, L):
    bins = [-1, 0.5, 0.7, 0.8, 0.9, 2]
    t = pd.DataFrame({"mid": df.mid, "bin": pd.cut(df.s_pp, bins, right=False).astype(str), "b0": b0, "d": (L > 0).astype(float)})
    o = {}
    for b, g in t.groupby("bin"):
        m = g.groupby("mid")[["b0", "d"]].mean()
        o[b] = {"n_pair": int(len(g)), "n_mol": int(len(m)), "B0": r4(m.b0.mean()), "D": r4(m.d.mean()),
                "delta": ci_delta(m.b0.to_numpy(), m.d.to_numpy())["ci"]}
    return o


# ---------------------------------------------------------------------------------------------------------- train
def stage_train():
    tr = pd.read_parquet(P81 / "feat/train.parquet")
    mols = pd.read_parquet(P81 / "mols.parquet").set_index("mid")
    tr["val"] = tr.mid.map(mols.val).astype(bool)
    tr["layer"] = tr.mid.map(mols.layer)
    assert tr.layer.notna().all()
    anti, sym = cols(tr)
    fit_main = tr[(tr.layer == "main") & ~tr.val]
    val_main = tr[(tr.layer == "main") & tr.val]
    res = {"n": {"fit_main_pairs": len(fit_main), "fit_main_mol": int(fit_main.mid.nunique()),
                 "val_main_pairs": len(val_main), "val_main_mol": int(val_main.mid.nunique()),
                 "val_main_band_pairs": int(in_reg(val_main.s_pp.to_numpy(), BAND).sum()),
                 "fit_main_band_pairs": int(in_reg(fit_main.s_pp.to_numpy(), BAND).sum())},
           "features": {"anti": anti, "sym": sym}}
    # B0 の logit の傾き k (rr で判別器を使わない対の logit = k · (B0a − B0b))
    from sklearn.linear_model import LogisticRegression
    db = (fit_main.B0a - fit_main.B0b).to_numpy()[:, None]
    kfit = LogisticRegression(C=1e6, fit_intercept=False, max_iter=1000).fit(np.vstack([db, -db]),
                                                                            np.r_[np.ones(len(db)), np.zeros(len(db))])
    k_b0 = float(kfit.coef_[0, 0])
    assert k_b0 > 0
    res["k_b0"] = k_b0
    models, ev = {}, {}
    for kind in ("lr", "gbm", "gbmw"):
        m = Disc(kind, anti, sym).fit(fit_main)
        models[kind] = m
        L = m.logit(val_main)
        b0, d = pair_eval(val_main, L, REGIONS["all"])
        ev[kind] = {"summary": summarize(mol_table(val_main, b0, d)), "pp_bins": by_pp_bins(val_main, b0, L),
                    "best_iter": getattr(m, "best_iter", None)}
        print(kind, json.dumps({k: v["delta"] for k, v in ev[kind]["summary"].items()}, ensure_ascii=False), flush=True)
    order = ["lr", "gbm", "gbmw"]
    chosen = max(order, key=lambda k: (ev[k]["summary"]["band"]["D"]["mean"], -order.index(k)))
    res["internal_val_main"] = ev
    res["chosen"] = chosen
    # 感度: MSG 内も入れて学習した同じ型
    fit_all = tr[~tr.val]
    ms = Disc(chosen, anti, sym).fit(fit_all)
    sens = {}
    for name, v in (("val_main", val_main), ("val_sens", tr[(tr.layer == "sens") & tr.val])):
        L = ms.logit(v)
        b0, d = pair_eval(v, L, REGIONS["all"])
        sens[name] = summarize(mol_table(v, b0, d))
        L2 = models[chosen].logit(v)
        sens[name + "_by_main_model"] = summarize(mol_table(v, *pair_eval(v, L2, REGIONS["all"])))
    res["sens_model_main_plus_msg_in"] = sens
    if chosen != "lr":
        imp = models[chosen].m.feature_importance("gain")
        names = anti + sym
        res["gain_top15"] = {names[i]: r4(imp[i] / imp.sum()) for i in np.argsort(-imp)[:15]}
    pickle.dump({"models": models, "sens": ms, "chosen": chosen, "k_b0": k_b0}, open(P81 / "models.pkl", "wb"))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "internal.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("chosen", chosen, json.dumps(ev[chosen]["summary"]["band"], ensure_ascii=False))


# ----------------------------------------------------------------------------------------------------------- read
def rr_scores_d(lst, b0, Lpair, k_b0, reg):
    """式の群ごとの点 = 群の中の他の各候補との対の logit の平均 (L = 判別器 (対の pp が reg の中) か k·(B0a − B0b))。
    同じ z になる正の 1 次変換 score_a = B0a + (n−1)/(k n) · mean_b (L(a,b) − k·(B0a − B0b)) で書く: 判別器を使う対が
    無ければ B0 そのものになり、2 候補の群で z が ±0.7071 で打ち消す同点 (gl_fuse の stable on ties) が浮動小数で崩れない。
    B0 が無い候補は除く。"""
    out = {}
    smis, forms = lst["smis"], lst["forms"]
    for f in dict.fromkeys(forms):
        grp = [s for s, ff in zip(smis, forms) if ff == f and np.isfinite(b0.get(s, np.nan))]
        n = len(grp)
        dev = {s: 0.0 for s in grp}
        if reg is not None and n >= 2:
            for i, a in enumerate(grp):
                for b in grp[i + 1:]:
                    if (a, b) in Lpair:
                        L, pp = Lpair[(a, b)]
                    elif (b, a) in Lpair:
                        L, pp = Lpair[(b, a)]
                        L = -L
                    else:
                        continue
                    if reg[0] <= pp < reg[1]:
                        dlt = L - k_b0 * (b0[a] - b0[b])
                        dev[a] += dlt; dev[b] -= dlt
        for s in grp:
            out[s] = float(b0[s] + (dev[s] / (n - 1) * (n - 1) / (k_b0 * n) if n >= 2 else 0.0))
    return out


def stage_read():
    pk = pickle.load(open(P81 / "models.pkl", "rb"))
    D, k_b0 = pk["models"][pk["chosen"]], pk["k_b0"]
    J = pd.read_parquet(P81 / "feat/J.parquet")
    J["L"] = D.logit(J)
    J["L_sens"] = pk["sens"].logit(J)
    res = {"rules": "experiments/evidence/p081-prereg/rules.json", "chosen_model": pk["chosen"], "k_b0": k_b0}

    # ---- 照合: B0 の対の勝ちと pp が p075 と一致
    p75 = pd.read_parquet(ROOT / "experiments/evidence/p075-diag/per_molecule.parquet")
    pr75 = pd.read_parquet(ROOT / "data/processed/p075/diag/pairs.parquet")
    P = J[J.ctx == "pair"].copy()
    P["half"] = P.mid.map(half)
    pm = P[P.layer == MAIN]
    b0m = pm.assign(w=(pm.B0a > pm.B0b).astype(float)).groupby("mid").w.mean()
    ref = p75.loc[b0m.index, "B0"]
    assert len(b0m) == 378 and np.allclose(b0m.to_numpy(), ref.to_numpy(), atol=1e-12), "B0 の対の勝ちが p075 とずれる"
    q = pr75[pr75.ctx == "pair"].set_index(["mid", "a", "b"]).pp_sim
    qq = q.reindex(list(zip(pm.mid, pm.a, pm.b)))
    assert qq.notna().all() and np.allclose(qq.to_numpy(), pm.s_pp.to_numpy(), atol=1e-9, equal_nan=True), "pp が p075 とずれる"
    res["check"] = {"pair_main_mol": int(len(b0m)), "b0_pair_matches_p075": True, "pp_matches_p075": True}

    # ---- 機序の線: 帯の対の正答率 (主の層、選ぶ側 / 読む側 / 合算)
    def pair_block(x, Lcol="L"):
        o = {}
        for rname, reg in REGIONS.items():
            if rname == "none":
                continue
            b0, d = pair_eval(x, x[Lcol].to_numpy(), reg)
            mt = mol_table(x, b0, d)
            o[rname] = {h: summarize(mt, set(x[x.half == h].mid) if h != "comb" else None) for h in ("select", "read", "comb")}
        return o

    res["pair_main"] = pair_block(pm)
    sel_all = {r: res["pair_main"][r]["select"]["all"]["D"]["mean"] for r in ("band", "ge80", "all")}
    RM = max(("band", "ge80", "all"), key=lambda r: (sel_all[r], -["band", "ge80", "all"].index(r)))
    res["R_M"] = RM
    res["pair_main_pp_bins_read"] = by_pp_bins(pm[pm.half == "read"], (pm[pm.half == "read"].B0a > pm[pm.half == "read"].B0b).astype(float).to_numpy(), pm[pm.half == "read"].L.to_numpy())
    res["pair_main_sens_model"] = {r: {h: v[h]["band"] for h in v} for r, v in pair_block(pm, "L_sens").items() if r == "band"}

    # ---- 提出の線: rr (A v2 の上位 25 の並べ替え、主の層)
    cs = pd.read_parquet(ROOT / "data/processed/p075/diag/cand_spec.parquet")
    sc = Scores(cs)
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {}
    for qid, g in c.groupby("qid"):
        mid = qid.split(":", 1)[1]
        lists[mid] = {"smis": g.smiles.tolist(), "base": g.a_score.astype(float).tolist(), "forms": g.formula.tolist(),
                      "truth": g.is_truth.tolist()}
    layer = cs.groupby("mid").layer.first()
    rrm = [m for m in lists if m in sc.spec and layer.get(m) == MAIN]
    R_ = J[(J.ctx == "rr") & (J.layer == MAIN)]
    Lp = {m: {(a, b): (L, pp) for a, b, L, pp in zip(g.a, g.b, g.L, g.s_pp)} for m, g in R_.groupby("mid")}
    rr = {}
    for rname, reg in REGIONS.items():
        vals = {}
        for m in rrm:
            lst = lists[m]
            b0 = dict(zip(lst["smis"], sc.get("B0", m, lst["smis"])))
            gl = rr_scores_d(lst, b0, Lp.get(m, {}), k_b0, reg)
            vals[m] = rr_of(lst, {k: v for k, v in gl.items() if np.isfinite(v)}, 1.0)
        rr[rname] = pd.Series(vals)
    ref_rr = pd.Series({m: rr_of(lists[m], rr_scores(sc, {m: None}, lists[m], m, "B0"), 1.0) for m in rrm})
    assert len(rrm) == 540 and np.allclose(rr["none"].loc[rrm].to_numpy(), ref_rr.loc[rrm].to_numpy(), atol=1e-12), \
        "判別器なしの rr が p075 の B0 とずれる"
    ok = p75.rr_B0.reindex(rrm).dropna()
    assert np.allclose(ok.to_numpy(), ref_rr.loc[ok.index].to_numpy(), atol=1e-12), "p075 の per_molecule の rr_B0 とずれる"
    res["check"]["rr_none_matches_p075_B0"] = len(rrm)
    hh = pd.Series({m: half(m) for m in rrm})
    res["rr_main"] = {r: {h: ci_delta(rr["none"][hh.index[hh == h] if h != "comb" else hh.index].to_numpy(),
                                      rr[r][hh.index[hh == h] if h != "comb" else hh.index].to_numpy())
                          for h in ("select", "read", "comb")} for r in REGIONS if r != "none"}
    sel_rr = {r: (rr[r][hh.index[hh == "select"]].mean() if r != "none" else rr["none"][hh.index[hh == "select"]].mean())
              for r in REGIONS}
    order = list(REGIONS)
    best = max(sel_rr.values())
    RS = next(r for r in order if np.isclose(sel_rr[r], best, atol=1e-12))
    res["R_S"] = RS
    res["select_rr_by_region"] = {r: r4(v) for r, v in sel_rr.items()}

    # ---- 記述: list の文脈 (正解 vs A v2 上位 25 の同じ式の候補)、J-np
    def list_ctx(layer_name):
        x = J[(J.ctx == "rr") & (J.layer == layer_name)].copy()
        tr = {m: set(s for s, t in zip(l["smis"], l["truth"]) if t) for m, l in lists.items()}
        isa = np.array([a in tr.get(m, ()) for m, a in zip(x.mid, x.a)])
        isb = np.array([b in tr.get(m, ()) for m, b in zip(x.mid, x.b)])
        x = x[isa ^ isb].copy()
        flip = isb[isa ^ isb]
        b0a = np.where(flip, x.B0b, x.B0a); b0b = np.where(flip, x.B0a, x.B0b)
        x["B0a"], x["B0b"] = b0a, b0b
        x["L"] = np.where(flip, -x.L, x.L)
        x["half"] = x.mid.map(half)
        return x

    out = {}
    lm = list_ctx(MAIN)
    out["list_main"] = {h: summarize(mol_table(lm, *pair_eval(lm, lm.L.to_numpy(), REGIONS["band"])),
                                     set(lm[lm.half == h].mid) if h != "comb" else None)["band"] for h in ("select", "read", "comb")}
    for lay in ("J-np_msg_out", "J-np_msg_in"):
        x = P[P.layer == lay]
        out[f"pair_{lay}"] = summarize(mol_table(x, *pair_eval(x, x.L.to_numpy(), REGIONS["band"])))["band"]
        out[f"pair_{lay}_all_region_all"] = summarize(mol_table(x, *pair_eval(x, x.L.to_numpy(), REGIONS["all"])))["all"]
        lx = list_ctx(lay)
        out[f"list_{lay}"] = summarize(mol_table(lx, *pair_eval(lx, lx.L.to_numpy(), REGIONS["band"])))["band"]
    res["descriptive"] = out

    # ---- 判定 (rules の verdict_rule)
    rules = json.load(open(ROOT / "experiments/evidence/p081-prereg/rules.json"))
    pb = res["pair_main"][RM]
    sgn_s, sgn_r = np.sign(pb["select"]["band"]["delta"]["d"] or 0), np.sign(pb["read"]["band"]["delta"]["d"] or 0)
    use = "comb" if sgn_s * sgn_r < 0 else "read"
    band = pb[use]["band"]
    outb = pb[use]["out"]["delta"]["d"]
    internal = json.load(open(EV / "internal.json"))
    iv = internal["internal_val_main"][internal["chosen"]]["summary"]["band"]["delta"]
    exceed = (band["D"]["ci"][0] > 0.5) and (band["delta"]["ci"][0] > 0) and (outb >= -0.01)
    dmin = rules["verdict_rule"]["delta_min"]
    not_exceed = (iv["ci"][1] < dmin) or (band["delta"]["ci"][1] < dmin)
    verdict = "超える" if exceed else ("超えない" if not_exceed else "判別できない")
    rs = res["rr_main"].get(RS, {}) if RS != "none" else None
    sgn_rs = (np.sign(rs["select"]["d"] or 0), np.sign(rs["read"]["d"] or 0)) if rs else (0, 0)
    use_rr = "comb" if sgn_rs[0] * sgn_rs[1] < 0 else "read"
    res["verdict"] = {"mechanism": verdict, "read_used": use, "R_M": RM, "band": band, "out_delta": outb,
                      "internal_val_band_delta": iv, "R_S": RS,
                      "submission_line": ("判別器を使わない腕が選ばれた (rr の得なし)" if RS == "none" else
                                          {"read_used": use_rr, "rr": rs[use_rr],
                                           "pass": bool(rs[use_rr]["ci"][0] > 0)})}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "read.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    per = pm.assign(b0=(pm.B0a > pm.B0b).astype(float), d=(pm.L > 0).astype(float),
                    band=in_reg(pm.s_pp.to_numpy(), BAND)).groupby(["mid", "band"])[["b0", "d"]].mean().unstack()
    per.columns = [f"{a}_{'band' if b else 'out'}" for a, b in per.columns]
    per = per.join(pd.DataFrame({f"rr_{r}": s for r, s in rr.items()}))
    per["half"] = per.index.map(half)
    per.to_parquet(EV / "per_molecule.parquet")
    print(json.dumps({"check": res["check"], "verdict": res["verdict"]}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "read"], required=True)
    a = ap.parse_args()
    stage_train() if a.stage == "train" else stage_read()
