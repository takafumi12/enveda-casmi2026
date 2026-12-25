"""PROP-075 診断の素の表を作る (計算だけ、読みは scripts/p075_read.py)。**.venv_fwd 専用** (gl_runner の numba の kernel を使う)。CPU のみ。

入力: data/processed/p075/pred/{J,JNa}/ (scripts/p075_gl_dump.py の保存物 = 点付けに使った公式 GLACIER の予測スペクトル)、
      data/processed/p067/eval/{items_J.json,items_JNa.json,cand_meta.parquet}、p003 の cand_table (A v2 の上位 25)・mol_msg、
      p072 の panel (J-np の MSG 未見)
対象の分子: J-alt の MSG 外 (主、C3 の層) と J-np の MSG 未見 (副)。規則は experiments/evidence/p075-prereg/rules.json
出力: data/processed/p075/diag/
  cand_spec.parquet  分子 × 候補 × spectrum (j、[M+H]+ と [M+Na]+) の類似度: B0 (= gl_runner) / V2a / V2b / V3a / V3b
  pairs.parquet      対ごと (ctx = pair: 正解 × b1、rr: A v2 の list の同じ式の候補どうし): pp_sim (予測どうしの類似度の
                     spectrum 平均)・V1a / V1b の差 (a − b の spectrum 平均)
検査: B0 の spectrum 平均が gl_out.json の点と一致 (|差| ≤ 1e-9) を assert。予測の欠けで候補が 0 になる分子は assert で落とす
実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p075_diag.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GL_PKG = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier"
sys.path.insert(0, str(GL_PKG))
import gl_runner as R  # noqa: E402  (module 先頭は numpy/numba だけ。setup_env は呼ばない)

P75 = ROOT / "data/processed/p075"
EVD = ROOT / "data/processed/p067/eval"
OUT = P75 / "diag"
TOL, PPM = R.TOL, R.PPM
# 変種: (名前, power, entropy weighting, tol, ppm)。B0 は gl_runner の定義そのもの
SIMV = {"B0": (1.0, True, TOL, PPM), "V2a": (0.5, False, TOL, PPM), "V2b": (0.0, False, TOL, PPM),
        "V3a": (1.0, True, 0.005, 10.0), "V3b": (1.0, True, 0.02, 40.0)}


def load_pred(s):
    idx = pd.read_parquet(P75 / f"pred/{s}/pred_index.parquet")
    z = np.load(P75 / f"pred/{s}/pred_peaks.npz")
    mz, it = z["mz"], z["it"]
    c = {}
    for r in idx.itertuples():
        c[(r.smiles, r.adduct, r.instr, float(r.ce))] = None if r.n == 0 else (
            mz[r.off:r.off + r.n].astype(np.float64), it[r.off:r.off + r.n].astype(np.float64))
    return c


def clean_query(sp):
    """= gl_runner.prep_spectrum の prep_query の手前 (2 回の clean_peaks)。"""
    mz = np.asarray(sp["mz"], np.float64); it = np.asarray(sp["it"], np.float64); prec = float(sp["prec"])
    m1, i1 = R.clean_peaks(mz, it, prec, 0.001, 512, 2.0)
    return R.clean_peaks(m1.astype(np.float64), i1.astype(np.float64), prec, 0.001, 512, 2.0)


def covered(item):
    out = []
    for sp in item.get("spectra") or []:
        if R.is_covered(sp):
            cm, ci = clean_query(sp)
            out.append((cm.astype(np.float64), ci.astype(np.float64), sp["adduct"], R.instr_token(sp), R.ce_bucket(R.spectrum_ce(sp))))
    return out


def pred_of(cache, c, ad, ins, ceb, mcache):
    if np.isfinite(ceb):
        return cache.get((c, ad, ins, ceb))
    k = (c, ad, ins)
    if k not in mcache:
        parts = [cache.get((c, ad, ins, ce)) for ce in R.SUM_CE]
        parts = [p for p in parts if p is not None]
        mcache[k] = R.merge(parts) if len(parts) == len(R.SUM_CE) else None
    return mcache[k]


def prep(m, i, power, entw):
    return R.prep_query(m, i, R.FLOOR, R.TOPK, power, entw)


def matched_mask(xm, ym, tol, ppm):
    """xm の各ピークが ym のどれかに許容幅 (max(tol, x·ppm)) で当たるか。"""
    if len(ym) == 0:
        return np.zeros(len(xm), bool)
    k = np.searchsorted(ym, xm)
    t = np.maximum(tol, xm * ppm * 1e-6)
    lo = np.abs(xm - ym[np.clip(k - 1, 0, len(ym) - 1)]) <= t
    hi = np.abs(xm - ym[np.clip(k, 0, len(ym) - 1)]) <= t
    return lo | hi


def dot_matched(qm, qp, pm, pp, tol, ppm):
    """実測の各ピークの重み × 許容幅内の予測の重みの和 (V1b の線形の点)。"""
    if len(pm) == 0 or len(qm) == 0:
        return 0.0
    t = np.maximum(tol, qm * ppm * 1e-6)
    lo = np.searchsorted(pm, qm - t, "left"); hi = np.searchsorted(pm, qm + t, "right")
    cs = np.concatenate([[0.0], np.cumsum(pp)])
    return float(np.sum(qp * (cs[hi] - cs[lo])))


def work(args):
    mid, item, na_item, cands_meta, rr_groups, gl_ref = args
    cache, cache_na = G["H"], G["Na"]
    rows, prow = [], []
    for adset, it_, cch in (("H", item, cache), ("Na", na_item, cache_na)):
        if it_ is None:
            continue
        cov = covered(it_)
        cands = list(dict.fromkeys(it_["cands"]))
        mc = {}
        for j, (cm, ci, ad, ins, ceb) in enumerate(cov):
            qv = {v: prep(cm, ci, p, e) for v, (p, e, _, _) in SIMV.items()}
            for c in cands:
                pr = pred_of(cch, c, ad, ins, ceb, mc)
                if pr is None:
                    continue
                rec = {"mid": mid, "cand": c, "adset": adset, "j": j}
                for v, (p, e, tl, pm_) in SIMV.items():
                    pm, pp = prep(pr[0], pr[1], p, e)
                    s = R.entropy_sim(qv[v][0], qv[v][1], pm, pp, tl, pm_)
                    rec[v] = float(s) if np.isfinite(s) else np.nan
                rows.append(rec)
        if adset == "H":
            # B0 の平均 = gl_out の点 (配線の確認)
            d = pd.DataFrame([r for r in rows if r["adset"] == "H"])
            assert len(d), f"{mid}: 点の付く候補が 0"
            b0 = d.groupby("cand").B0.mean()
            for c, v in gl_ref.items():
                if v is None:
                    assert c not in b0.index, f"{mid}: gl_out が None の候補に点が付いた"
                else:
                    assert abs(b0[c] - v) <= 1e-9, f"{mid}: B0 {b0[c]} と gl_out {v} がずれる"
            # 対の量 (予測どうしの類似度・V1a・V1b) は [M+H]+ だけ
            preps = {}
            for c in cands:
                for j, (cm, ci, ad, ins, ceb) in enumerate(cov):
                    pr = pred_of(cch, c, ad, ins, ceb, mc)
                    preps[(c, j)] = None if pr is None else prep(pr[0], pr[1], 1.0, True)
            qs = [prep(cm, ci, 1.0, True) for cm, ci, *_ in cov]
            pairs = [("pair", cands_meta["truth"], b) for b in cands_meta["b1"]]
            for grp in rr_groups:
                pairs += [("rr", a, b) for k, a in enumerate(grp) for b in grp[k + 1:]]
            seen = set()
            for ctx, a, b in pairs:
                if (ctx, a, b) in seen or a == b:
                    continue
                seen.add((ctx, a, b))
                pp_s, d1a, d1b = [], [], []
                for j in range(len(cov)):
                    A, B = preps.get((a, j)), preps.get((b, j))
                    if A is None or B is None:
                        continue
                    s = R.entropy_sim(A[0], A[1], B[0], B[1], TOL, PPM)
                    if np.isfinite(s):
                        pp_s.append(s)
                    qm, qp = qs[j]
                    ua = A[0][~matched_mask(A[0], B[0], TOL, PPM)]
                    ub = B[0][~matched_mask(B[0], A[0], TOL, PPM)]
                    d1a.append(float(np.sum(qp[matched_mask(qm, ua, TOL, PPM)]) - np.sum(qp[matched_mask(qm, ub, TOL, PPM)])))
                    d1b.append(dot_matched(qm, qp, A[0], A[1], TOL, PPM) - dot_matched(qm, qp, B[0], B[1], TOL, PPM))
                prow.append({"ctx": ctx, "mid": mid, "a": a, "b": b, "n_spec": len(d1a),
                             "pp_sim": float(np.mean(pp_s)) if pp_s else np.nan,
                             "pp_sim_min": float(np.min(pp_s)) if pp_s else np.nan,
                             "v1a_d": float(np.mean(d1a)) if d1a else np.nan, "v1b_d": float(np.mean(d1b)) if d1b else np.nan})
    return rows, prow


G = {}


def init():
    G["H"] = load_pred("J")
    G["Na"] = load_pred("JNa")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = {it["mid"]: it for it in json.load(open(EVD / "items_J.json"))}
    items_na = {it["mid"][:-3]: it for it in json.load(open(EVD / "items_JNa.json"))}
    gl = json.load(open(P75 / "pred/J/gl_out.json"))
    meta = pd.read_parquet(EVD / "cand_meta.parquet")
    mm = pd.read_parquet(ROOT / "data/processed/p003/mol_msg.parquet").set_index("qid")
    p72 = pd.read_parquet(ROOT / "experiments/evidence/p072-panel/panel.parquet")
    jnp_unseen = set(p72[p72.panel == "J-np"].molecule_id)
    alt = meta[meta.panel.eq("J-alt")].mid.unique()
    io = {m: mm.in_msg.get(f"J-alt:{m}") for m in alt}
    alt_out = [m for m, v in io.items() if v is not None and pd.notna(v) and not bool(v)]
    targets = {**{m: "J-alt_msg_out" for m in alt_out}, **{m: "J-np_msg_unseen" for m in jnp_unseen}}
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {q: g for q, g in c.groupby("qid")}
    jobs = []
    for mid, layer in targets.items():
        if mid not in items:
            continue
        g = meta[meta.mid == mid]
        panel = g.panel.iloc[0]
        cm = {"truth": g[g.role == "truth"].smiles.iloc[0], "b1": g[g.role == "b1"].smiles.tolist()}
        lst = lists.get(f"{panel}:{mid}")
        groups = []
        if lst is not None:
            for _, gg in lst.groupby("formula", sort=False):
                if len(gg) >= 2:
                    groups.append(gg.smiles.tolist())
        jobs.append((mid, items[mid], items_na.get(mid), cm, groups, gl[mid]))
    print("分子", len(jobs), pd.Series(targets).value_counts().to_dict(), flush=True)
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    rows, prow = [], []
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for k, (r, p) in enumerate(ex.map(work, jobs, chunksize=4)):
            rows += r; prow += p
            if k % 100 == 0:
                print(k, len(rows), len(prow), flush=True)
    cs = pd.DataFrame(rows)
    cs["layer"] = cs.mid.map(targets)
    pr = pd.DataFrame(prow)
    pr["layer"] = pr.mid.map(targets)
    assert len(cs) and len(pr), "表が空"
    cs.to_parquet(OUT / "cand_spec.parquet", index=False)
    pr.to_parquet(OUT / "pairs.parquet", index=False)
    info = {"mol": len(jobs), "by_layer": pd.Series(targets).value_counts().to_dict(), "cand_spec_rows": len(cs),
            "pairs_rows": len(pr), "pairs_by_ctx": pr.ctx.value_counts().to_dict(),
            "na_mols": int(cs[cs.adset == "Na"].mid.nunique()), "b0_matches_gl_out": True}
    ev = ROOT / "experiments/evidence/p075-diag"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "diag_tables.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(info)


if __name__ == "__main__":
    main()
