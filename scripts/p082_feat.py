"""PROP-082 対の判別器の特徴 (提出 NB に入れる版の唯一の場所)。**.venv_fwd** (gl_runner の numba の kernel)。

scripts/p081_feat.py の pair_feats と**同じ値**を、pandas を使わずに速く出す (提出 NB の CPU 4 コアで回すため)。
p081 の学習・判定に使った特徴と一致することを --check で assert する (J の保存物から作り直して feat/J.parquet と比べる)。
  - spectrum ごとの量 (query の前処理・上位ピークの順・区間) は 1 回だけ作る
  - 候補 × spectrum の量 (予測の前処理・類似度 5 種・当たりの mask・区間) は 1 回だけ作る
  - 対 × spectrum は mask の論理演算と entropy_sim (予測どうし) だけ。spectrum の平均は NaN を飛ばす (= pandas の mean)
提出 NB での使い方は `pair_logits` (同じ式の群の候補の対の判別器の logit。予測が無い対は返さない)。
実行 (検査): CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082_feat.py --check
"""
from __future__ import annotations

import numpy as np

REG = (0.3, 0.6, 0.9)
SIMV_NAMES = ("B0", "V2a", "V2b", "V3a", "V3b")
ANTI = (["d_" + v for v in SIMV_NAMES] + ["d_expl", "d_uniq"] + [f"d_expl_r{k}" for k in range(4)]
        + [f"d_uniq_r{k}" for k in range(4)] + ["d_top1", "d_top3", "d_top5", "d_prec"] + [f"d_prec_r{k}" for k in range(4)]
        + ["d_upconf", "d_upunconf", "d_dot", "d_npk"])
SYM = ["s_B0", "s_pp", "s_both", "s_neither", "s_prec", "s_nq", "s_ceb", "s_instr", "s_qent"]
COLS = ANTI + SYM                    # spectrum ごとの列の順 (平均を取る列)。s_pp_min・n_spec は平均の後で足す


class Kernels:
    """gl_runner の定数と numba の kernel を束ねる (提出 NB では GL_PKG の gl_runner を import して渡す)。"""

    def __init__(self, R):
        self.R = R
        self.TOL, self.PPM = R.TOL, R.PPM
        self.SIMV = {"B0": (1.0, True, R.TOL, R.PPM), "V2a": (0.5, False, R.TOL, R.PPM), "V2b": (0.0, False, R.TOL, R.PPM),
                     "V3a": (1.0, True, 0.005, 10.0), "V3b": (1.0, True, 0.02, 40.0)}

    def prep(self, m, i, power, entw):
        return self.R.prep_query(m, i, self.R.FLOOR, self.R.TOPK, power, entw)

    def clean_query(self, sp):
        R = self.R
        mz = np.asarray(sp["mz"], np.float64); it = np.asarray(sp["it"], np.float64); prec = float(sp["prec"])
        m1, i1 = R.clean_peaks(mz, it, prec, 0.001, 512, 2.0)
        return R.clean_peaks(m1.astype(np.float64), i1.astype(np.float64), prec, 0.001, 512, 2.0)

    def pred_of(self, cache, c, ad, ins, ceb, mcache):
        R = self.R
        if np.isfinite(ceb):
            return cache.get((c, ad, ins, ceb))
        k = (c, ad, ins)
        if k not in mcache:
            parts = [cache.get((c, ad, ins, ce)) for ce in R.SUM_CE]
            parts = [p for p in parts if p is not None]
            mcache[k] = R.merge(parts) if len(parts) == len(R.SUM_CE) else None
        return mcache[k]


def matched_mask(xm, ym, tol, ppm):
    """= p075_diag.matched_mask"""
    if len(ym) == 0:
        return np.zeros(len(xm), bool)
    k = np.searchsorted(ym, xm)
    t = np.maximum(tol, xm * ppm * 1e-6)
    lo = np.abs(xm - ym[np.clip(k - 1, 0, len(ym) - 1)]) <= t
    hi = np.abs(xm - ym[np.clip(k, 0, len(ym) - 1)]) <= t
    return lo | hi


def dot_matched(qm, qp, pm, pp, tol, ppm):
    """= p075_diag.dot_matched"""
    if len(pm) == 0 or len(qm) == 0:
        return 0.0
    t = np.maximum(tol, qm * ppm * 1e-6)
    lo = np.searchsorted(pm, qm - t, "left"); hi = np.searchsorted(pm, qm + t, "right")
    cs = np.concatenate([[0.0], np.cumsum(pp)])
    return float(np.sum(qp * (cs[hi] - cs[lo])))


def covered(K, item):
    """[M+H]+ の covered spectrum ごとの query の量 (= p081_feat.covered + 上位ピークの順・区間・entropy)。"""
    R = K.R
    out = []
    for sp in item.get("spectra") or []:
        if R.is_covered(sp) and sp["adduct"] == "[M+H]+":
            cm, ci = K.clean_query(sp)
            cm, ci = cm.astype(np.float64), ci.astype(np.float64)
            qm, qp = K.prep(cm, ci, 1.0, True)
            qv = {v: K.prep(cm, ci, p, e) for v, (p, e, _, _) in K.SIMV.items()}
            prec = float(sp["prec"])
            ceb = R.ce_bucket(R.spectrum_ce(sp))
            ins = R.instr_token(sp)
            pos = qp[qp > 0]
            out.append({"qm": qm, "qp": qp, "qv": qv, "ad": sp["adduct"], "ins": ins, "ceb": ceb, "prec": prec,
                        "o": np.argsort(-qp, kind="stable"), "rq": np.digitize(qm / prec, REG),
                        "sym": (prec, float(len(qm)), ceb if np.isfinite(ceb) else -1.0, 1.0 if ins == "Orbitrap" else 0.0,
                                float(-(pos * np.log(pos)).sum()))})
    return out


def cand_spec(K, cov, cache, c, mc):
    """候補 c の spectrum ごとの量 (予測が無い spectrum は None)。= p081_feat.cand_spec + 区間。"""
    R = K.R
    out = []
    for q in cov:
        pr = K.pred_of(cache, c, q["ad"], q["ins"], q["ceb"], mc)
        if pr is None:
            out.append(None)
            continue
        pm, pp = K.prep(pr[0], pr[1], 1.0, True)
        sims = []
        for v, (p, e, tl, pm_) in K.SIMV.items():
            a, b = K.prep(pr[0], pr[1], p, e)
            s = R.entropy_sim(q["qv"][v][0], q["qv"][v][1], a, b, tl, pm_)
            sims.append(float(s) if np.isfinite(s) else np.nan)
        out.append({"pm": pm, "pp": pp, "mq": matched_mask(q["qm"], pm, K.TOL, K.PPM), "mp": matched_mask(pm, q["qm"], K.TOL, K.PPM),
                    "sims": np.array(sims), "dot": dot_matched(q["qm"], q["qp"], pm, pp, K.TOL, K.PPM),
                    "r": np.digitize(pm / q["prec"], REG)})
    return out


def b0_of(cs):
    v = [x["sims"][0] for x in cs if x is not None and np.isfinite(x["sims"][0])]
    return float(np.mean(v)) if v else np.nan


def pair_vec(K, cov, A, B):
    """対 (a, b) の特徴 (dict: COLS + s_pp_min + n_spec)。両方の予測がある spectrum が無ければ None。= p081_feat.pair_feats"""
    R, TOL, PPM = K.R, K.TOL, K.PPM
    rows = []
    for q, x, y in zip(cov, A, B):
        if x is None or y is None:
            continue
        qm, qp = q["qm"], q["qp"]
        v = np.empty(len(COLS))
        v[0:5] = x["sims"] - y["sims"]
        ua = ~matched_mask(x["pm"], y["pm"], TOL, PPM)
        ub = ~matched_mask(y["pm"], x["pm"], TOL, PPM)
        qa_u = matched_mask(qm, x["pm"][ua], TOL, PPM)
        qb_u = matched_mask(qm, y["pm"][ub], TOL, PPM)
        xmq, ymq, xmp, ymp = x["mq"], y["mq"], x["mp"], y["mp"]
        v[5] = float(qp[xmq].sum() - qp[ymq].sum())
        v[6] = float(qp[qa_u].sum() - qp[qb_u].sum())
        rq = q["rq"]
        for k in range(4):
            m = rq == k
            v[7 + k] = float(qp[xmq & m].sum() - qp[ymq & m].sum())
            v[11 + k] = float(qp[qa_u & m].sum() - qp[qb_u & m].sum())
        o = q["o"]
        for j, k in enumerate((1, 3, 5)):
            t = o[:k]
            v[15 + j] = float(xmq[t].sum() - ymq[t].sum()) / k
        v[18] = float(x["pp"][xmp].sum() - y["pp"][ymp].sum())
        ra, rb = x["r"], y["r"]
        for k in range(4):
            v[19 + k] = float(x["pp"][xmp & (ra == k)].sum() - y["pp"][ymp & (rb == k)].sum())
        v[23] = float(x["pp"][ua & xmp].sum() - y["pp"][ub & ymp].sum())
        v[24] = float(x["pp"][ua & ~xmp].sum() - y["pp"][ub & ~ymp].sum())
        v[25] = x["dot"] - y["dot"]
        v[26] = float(len(x["pm"]) - len(y["pm"]))
        v[27] = 0.5 * (x["sims"][0] + y["sims"][0])
        s = R.entropy_sim(x["pm"], x["pp"], y["pm"], y["pp"], TOL, PPM)
        v[28] = float(s) if np.isfinite(s) else np.nan
        v[29] = float(qp[xmq & ymq].sum())
        v[30] = float(qp[~xmq & ~ymq].sum())
        v[31:36] = q["sym"]
        rows.append(v)
    if not rows:
        return None
    M = np.vstack(rows)
    with np.errstate(all="ignore"):
        mean = np.array([np.nan if np.isnan(M[:, j]).all() else np.nanmean(M[:, j]) for j in range(M.shape[1])])
    out = dict(zip(COLS, mean.tolist()))
    pp = M[:, COLS.index("s_pp")]
    out["s_pp_min"] = float(np.nan if np.isnan(pp).all() else np.nanmin(pp))
    out["n_spec"] = len(rows)
    return out


def feature_matrix(rows, anti, sym):
    """model の入力の順 (p081_model.Disc._x: anti (sorted) + sym (sorted + n_spec)) の行列と鏡像。"""
    a = np.array([[r[c] for c in anti] for r in rows], float)
    s = np.array([[r[c] for c in sym] for r in rows], float)
    return np.hstack([a, s]), np.hstack([-a, s])


def logits(booster, rows, anti, sym):
    """反対称の logit L(a, b) = (f(a, b) − f(b, a)) / 2 (= p081_model.Disc.logit、raw score)。"""
    X, Xf = feature_matrix(rows, anti, sym)
    return 0.5 * (booster.predict(X, raw_score=True) - booster.predict(Xf, raw_score=True))


# ------------------------------------------------------------------------------------------------ 検査 (手元)
def _check():
    import json
    import os
    import sys
    import time
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    import pandas as pd
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "scripts"))
    import p081_feat as F81
    J = pd.read_parquet(ROOT / "data/processed/p081/feat/J.parquet")
    jobs, _ = F81.jobs_J()
    rng = np.random.default_rng(82)
    pick = set(rng.choice(sorted({j[0] for j in jobs}), size=120, replace=False))
    sub = [j for j in jobs if j[0] in pick]
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    t0 = time.time()
    with ProcessPoolExecutor(nw, initializer=_init_check, initargs=(str(ROOT / "data/processed/p075/pred/J"),)) as ex:
        res = [r for rr in ex.map(_work_check, sub, chunksize=4) for r in rr]
    sec = time.time() - t0
    new = pd.DataFrame(res)
    key = ["mid", "ctx", "a", "b"]
    m = new.merge(J, on=key, suffixes=("", "_81"), how="left", indicator=True)
    assert (m._merge == "both").all() and len(m) == len(new), "対の集合が p081 と違う"
    n81 = J[J.mid.isin(pick)]
    assert len(n81) == len(new), f"対の数が違う {len(n81)} vs {len(new)}"
    mx = {}
    for c in COLS + ["s_pp_min", "n_spec", "B0a", "B0b"]:
        a, b = m[c].to_numpy(float), m[c + "_81"].to_numpy(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{c}: NaN の位置が違う"
        ok = ~np.isnan(a)
        mx[c] = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
    worst = max(mx.values())
    assert worst <= 1e-12, f"p081 の特徴とずれる: {sorted(mx.items(), key=lambda t: -t[1])[:5]}"
    rep = {"n_mol": len(pick), "n_pair": len(new), "max_abs_diff": worst, "sec": round(sec, 1), "workers": nw,
           "pairs_per_core_sec": round(len(new) / (sec * nw), 1)}
    ev = ROOT / "experiments/evidence/p082-g0"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "feat_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(rep)


_G = {}


def _init_check(store):
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "scripts"))
    import p081_feat as F81
    from p075_diag import R
    _G["K"] = Kernels(R)
    _G["cache"] = F81.load_pred(store)


def _work_check(job):
    mid, item, pairs, gl_ref, _ = job
    K, cache = _G["K"], _G["cache"]
    cov = covered(K, item)
    mc, cs = {}, {}
    for c in dict.fromkeys([a for _, a, _ in pairs] + [b for _, _, b in pairs]):
        cs[c] = cand_spec(K, cov, cache, c, mc)
    out = []
    for ctx, a, b in pairs:
        f = pair_vec(K, cov, cs[a], cs[b])
        if f is None:
            continue
        f.update({"ctx": ctx, "mid": mid, "a": a, "b": b, "B0a": b0_of(cs[a]), "B0b": b0_of(cs[b])})
        out.append(f)
    return out


if __name__ == "__main__":
    import sys
    assert "--check" in sys.argv
    _check()
