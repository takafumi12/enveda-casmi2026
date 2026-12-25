"""PROP-082 作り直し b: 判別器 M82b を学習し、内部の検証と J で M81 (今の model) と並べる。.venv。規則 experiments/evidence/p082-prereg-b/rules.json。

学習 = PROP-081 の main (data/processed/p081/feat/train.parquet の layer main、E180 の兄弟の印 = 0 分子) ∪ 足した timsTOF
       (data/processed/p082b/feat/tims.parquet)、どちらも内部の検証 (md5('p081v:'+group_id) < 0.2) を除く。型・param は PROP-081 の GBM (p081_model.Disc)。
読み: (1) 内部の検証の全対・帯の Δ (対 B0) を non-enveda / timsTOF で M81・M82b
      (2) J-alt MSG 外の対 (PROP-081 と同じ: 区間 band / all、選ぶ側 / 読む側 / 合算)
      (3) A v2 の list の rr (J-alt MSG 外・J-np MSG 外・内、門なし / 群の門)
出力: data/processed/p082b/{models.pkl,p082b_disc.txt}・experiments/evidence/p082b-eval/{internal.json,J.json}
実行: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p082b_model.py
"""
from __future__ import annotations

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
import __main__  # noqa: E402
import p081_model as M  # noqa: E402
from p081_model import Disc, REGIONS, mol_table, pair_eval, summarize, rr_scores_d  # noqa: E402

__main__.Disc = Disc
P = ROOT / "data/processed/p082b"
EV = ROOT / "experiments/evidence/p082b-eval"
ASSET = ROOT / "data/processed/p082/assets"


def kfit(df):
    from sklearn.linear_model import LogisticRegression
    db = (df.B0a - df.B0b).to_numpy()[:, None]
    k = LogisticRegression(C=1e6, fit_intercept=False, max_iter=1000).fit(np.vstack([db, -db]), np.r_[np.ones(len(db)), np.zeros(len(db))])
    return float(k.coef_[0, 0])


def main():
    import lightgbm as lgb
    from casmi.metric import metric_key, paired_delta_ci
    from concurrent.futures import ProcessPoolExecutor
    from p075_read import Scores, half, rr_of
    EV.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(ROOT / "data/processed/p081/feat/train.parquet")
    m81 = pd.read_parquet(ROOT / "data/processed/p081/mols.parquet").set_index("mid")
    sib = pd.read_parquet(P / "main_e180sib.parquet").set_index("mid")
    tr["val"] = tr.mid.map(m81.val).astype(bool)
    tr["layer"] = tr.mid.map(m81.layer)
    tr = tr[(tr.layer == "main") & ~tr.mid.map(sib.e180_sib).fillna(False).astype(bool)]
    ti = pd.read_parquet(P / "feat/tims.parquet")
    mt = pd.read_parquet(P / "mols.parquet").set_index("mid")
    ti["val"] = ti.mid.map(mt.val).astype(bool)
    pk = pickle.load(open(ROOT / "data/processed/p081/models.pkl", "rb"))
    D81, k81 = pk["models"]["gbm"], pk["k_b0"]
    anti, sym = D81.anti, D81.sym
    fit = pd.concat([tr[~tr.val], ti[~ti.val]], ignore_index=True)
    D82 = Disc("gbm", anti, sym).fit(fit)
    k82 = kfit(fit)
    txt = D82.m.model_to_string(num_iteration=D82.best_iter)
    (P / "p082b_disc.txt").write_text(txt)
    B82 = lgb.Booster(model_str=txt)
    pickle.dump({"model": D82, "k_b0": k82, "anti": anti, "sym": sym}, open(P / "models.pkl", "wb"))
    sha = hashlib.sha256(txt.encode()).hexdigest()
    res = {"n": {"fit_main_pairs": int((~tr.val).sum()), "fit_tims_pairs": int((~ti.val).sum()), "fit_main_mol": int(tr[~tr.val].mid.nunique()),
                 "fit_tims_mol": int(ti[~ti.val].mid.nunique()), "val_main_mol": int(tr[tr.val].mid.nunique()), "val_tims_mol": int(ti[ti.val].mid.nunique())},
           "M82b": {"best_iter": D82.best_iter, "k_b0": k82, "sha256": sha}, "M81": {"best_iter": D81.best_iter, "k_b0": k81}}
    imp = D82.m.feature_importance("gain", iteration=D82.best_iter)
    names = anti + sym
    res["M82b"]["gain_top10"] = {names[i]: round(float(imp[i] / imp.sum()), 4) for i in np.argsort(-imp)[:10]}
    # (1) 内部の検証
    internal = {}
    for vname, v in (("val_main_nonenveda", tr[tr.val]), ("val_tims", ti[ti.val])):
        internal[vname] = {}
        for mname, D in (("M81", D81), ("M82b", D82)):
            L = D.logit(v)
            b0, d = pair_eval(v, L, REGIONS["all"])
            s = summarize(mol_table(v, b0, d))
            internal[vname][mname] = {k: s[k]["delta"] for k in ("all", "band")} | {"B0_all": s["all"]["B0"]["mean"]}
    res["internal"] = internal
    (EV / "internal.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, default=float), flush=True)

    # (2) J-alt MSG 外の対 (PROP-081 と同じ)
    J = pd.read_parquet(ROOT / "data/processed/p081/feat/J.parquet")
    J["L81"] = D81.logit(J)
    J["L82"] = D82.logit(J)
    out = {}
    Pm = J[(J.ctx == "pair") & (J.layer == "J-alt_msg_out")].copy()
    Pm["half"] = Pm.mid.map(half)
    for mname in ("L81", "L82"):
        o = {}
        for rname in ("band", "all"):
            b0, d = pair_eval(Pm, Pm[mname].to_numpy(), REGIONS[rname])
            mtb = mol_table(Pm, b0, d)
            o[rname] = {h: {k: summarize(mtb, set(Pm[Pm.half == h].mid) if h != "comb" else None)[k]["delta"] for k in ("band", "all")}
                        for h in ("select", "read", "comb")}
        out[f"pair_Jalt_{mname}"] = o
    # (3) rr (A v2 の list)
    msg = set(open(ASSET / "msg_keys.txt").read().split())
    R_ = J[J.ctx == "rr"]
    smis = sorted(set(R_.a) | set(R_.b))
    with ProcessPoolExecutor(int(os.environ.get("CASMI_MAX_WORKERS", "8"))) as ex:
        km = dict(zip(smis, ex.map(metric_key, smis, chunksize=16)))
    inm = {s: (k in msg) if k else True for s, k in km.items()}
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {q: {"smis": g.smiles.tolist(), "base": g.a_score.astype(float).tolist(), "forms": g.formula.tolist(), "truth": g.is_truth.tolist()}
             for q, g in c.groupby("qid")}
    cs = pd.read_parquet(ROOT / "data/processed/p075/diag/cand_spec.parquet")
    sc = Scores(cs)
    layer = cs.groupby("mid").layer.first()
    p81 = pd.read_parquet(ROOT / "experiments/evidence/p081-gate/per_molecule.parquet")
    for lay in ("J-alt_msg_out", "J-np_msg_out", "J-np_msg_in"):
        X = R_[R_.layer == lay]
        pre = "J-alt" if lay.startswith("J-alt") else "J-np"
        if lay == "J-alt_msg_out":
            mids = [q.split(":", 1)[1] for q in lists if q.startswith("J-alt:") and q.split(":", 1)[1] in sc.spec and layer.get(q.split(":", 1)[1]) == lay]
            b0of = lambda m, lst: dict(zip(lst["smis"], sc.get("B0", m, lst["smis"])))
        else:
            mids = sorted(set(X.mid))
            bm = {}
            for m, a, b, x, y in zip(X.mid, X.a, X.b, X.B0a, X.B0b):
                bm.setdefault(m, {})[a] = x; bm[m][b] = y
            b0of = lambda m, lst: {s: bm[m].get(s, np.nan) for s in lst["smis"]}
        blk = {"n_mol": len(mids)}
        for mname, k in (("L81", k81), ("L82", k82)):
            Lp = {m: {(a, b): (L, pp) for a, b, L, pp in zip(g.a, g.b, g[mname], g.s_pp)} for m, g in X.groupby("mid")}
            vals = {"none": [], "ng": [], "gateg": []}
            for m in mids:
                lst = lists[f"{pre}:{m}"]
                f_of = dict(zip(lst["smis"], lst["forms"]))
                bad = {f_of[s] for s in f_of if s in inm and inm[s]}
                LG = {kk: vv for kk, vv in Lp.get(m, {}).items() if f_of.get(kk[0]) not in bad}
                b0 = b0of(m, lst)
                for arm, L in (("none", None), ("ng", Lp.get(m, {})), ("gateg", LG)):
                    g = rr_scores_d(lst, b0, L or {}, k, None if arm == "none" else (-9.0, 9.0))
                    vals[arm].append(rr_of(lst, {kk: vv for kk, vv in g.items() if np.isfinite(vv)}, 1.0))
            base = np.array(vals["none"])
            if lay == "J-alt_msg_out" and mname == "L81":
                ref = p81.rr_all.reindex(mids)
                ok = ref.notna().to_numpy()
                assert ok.sum() > 300 and np.allclose(ref.to_numpy()[ok], np.array(vals["ng"])[ok], atol=1e-12), "M81 の門なしが p081 とずれる"
            for arm in ("ng", "gateg"):
                v = np.array(vals[arm])
                dm, ci = paired_delta_ci(base, v)
                e = {"d": dm, "ci": list(ci), "up": int((v > base).sum()), "down": int((v < base).sum())}
                if lay == "J-alt_msg_out":
                    for h in ("select", "read"):
                        idx = [i for i, m in enumerate(mids) if half(m) == h]
                        dm2, ci2 = paired_delta_ci(base[idx], v[idx])
                        e[h] = {"d": dm2, "ci": list(ci2)}
                blk[f"{mname}_{arm}"] = e
        out[f"rr_{lay}"] = blk
        print(lay, json.dumps({k: (round(v["d"], 4), [round(x, 4) for x in v["ci"]]) for k, v in blk.items() if k != "n_mol"}), flush=True)
    (EV / "J.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out["pair_Jalt_L82"]["all"]["comb"], default=float))


if __name__ == "__main__":
    main()
