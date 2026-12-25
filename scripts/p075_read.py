"""PROP-075 の読み (規則 = experiments/evidence/p075-prereg/rules.json、ledger p075-prereg)。.venv で動かす。

入力: data/processed/p075/diag/{cand_spec,pairs}.parquet (scripts/p075_diag.py)、p067 の cand_meta・gl_out (O)・per_molecule (照合)、
      p003 の cand_table (A v2 の上位 25)
出力: experiments/evidence/p075-diag/{read.json,per_molecule.parquet}
実行: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p075_read.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier"))
import gl_fuse  # noqa: E402
from casmi.metric import bootstrap_ci, paired_delta_ci  # noqa: E402

D = ROOT / "data/processed/p075/diag"
EV = ROOT / "experiments/evidence/p075-diag"
RULES = json.load(open(ROOT / "experiments/evidence/p075-prereg/rules.json"))
NEAR, NEAR_SENS = 0.90, (0.80, 0.95)
CANDV = ["B0", "V2a", "V2b", "V3a", "V3b"]
VARS = ["V1a", "V1b", "V2a", "V2b", "V3a", "V3b", "V4a", "V4b", "V4c"]
MAIN, SUB = "J-alt_msg_out", "J-np_msg_unseen"
GRID_Q = (25, 50, 75)
LAM_LO, LAM_HI = (0.0, 0.5, 1.0), (1.0, 2.0, 4.0, 1000.0)
CONST = (0.0, 0.5, 2.0, 4.0, 1000.0)


def half(mid):
    return "select" if int(hashlib.md5(f"p075:{mid}".encode()).hexdigest()[:12], 16) / 16 ** 12 < 0.5 else "read"


def zs(vals):
    """gl_fuse._z と同じ (欠けは 0)。"""
    return np.array(gl_fuse._z([None if (v is None or not np.isfinite(v)) else float(v) for v in vals]))


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def ci_mean(x):
    x = np.asarray(x, float)
    lo, hi = bootstrap_ci(x)
    return {"n": int(len(x)), "mean": r4(x.mean()), "ci": [r4(lo), r4(hi)]}


def ci_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m, (lo, hi) = paired_delta_ci(a, b)
    return {"n": int(len(a)), "base": r4(a.mean()), "var": r4(b.mean()), "d": r4(m), "ci": [r4(lo), r4(hi)],
            "n_up": int((b > a).sum()), "n_down": int((b < a).sum())}


class Scores:
    """分子ごとの候補の点 (変種別)。spectrum ごとの表から作る。"""

    def __init__(self, cs):
        self.h = cs[cs.adset == "H"]
        self.na = cs[cs.adset == "Na"]
        self.mean = {v: self.h.groupby(["mid", "cand"])[v].mean() for v in CANDV}
        self.mean["V4a"] = self.h.groupby(["mid", "cand"]).B0.max()
        both = pd.concat([self.h, self.na])
        self.hna = both.groupby(["mid", "cand"]).B0.mean()
        self.has_na = set(map(tuple, self.na[["mid", "cand"]].drop_duplicates().to_numpy()))
        self.spec = {m: g.pivot_table(index="cand", columns="j", values="B0") for m, g in self.h.groupby("mid")}

    def get(self, v, mid, cands):
        """候補の list に揃えた点 (V4b・V4c は群の文脈で決まるので、渡された cands を群として扱う)。"""
        if v in self.mean:
            s = self.mean[v]
            return np.array([s.get((mid, c), np.nan) for c in cands])
        if v == "V4b":
            p = self.spec[mid].reindex(cands)
            z = np.column_stack([zs(p[j].to_numpy()) if p[j].notna().sum() >= 2 else np.full(len(cands), np.nan)
                                 for j in p.columns])
            ok = p.notna().to_numpy()
            out = np.where(ok, z, np.nan)
            with np.errstate(all="ignore"):
                r = np.nanmean(out, axis=1)
            r[~ok.any(axis=1)] = np.nan
            return r
        if v == "V4c":
            b0 = self.get("B0", mid, cands)
            ok = [np.isfinite(x) for x in b0]
            if all((mid, c) in self.has_na for c, o in zip(cands, ok) if o):
                return np.array([self.hna.get((mid, c), np.nan) if o else np.nan for c, o in zip(cands, ok)])
            return b0
        raise KeyError(v)


def pair_table(sc, pairs, meta):
    """分子 × decoy の対ごとの勝ち (変種別)。正解 + b1 の点のある対だけ (p067 の pair_b1 の対と同じ)。"""
    pp = pairs[pairs.ctx == "pair"].set_index(["mid", "b"])
    out = []
    for mid, g in meta[meta.role.isin(["truth", "b1"])].groupby("mid"):
        if mid not in sc.spec:
            continue
        t = g[g.role == "truth"].smiles.iloc[0]
        b1 = list(dict.fromkeys(x for x in g[g.role == "b1"].smiles if x != t))
        grp = [t] + b1
        b0 = sc.get("B0", mid, grp)
        if not np.isfinite(b0[0]):
            continue
        keep = [k for k in range(1, len(grp)) if np.isfinite(b0[k])]
        if not keep:
            continue
        cols = {v: sc.get(v, mid, [grp[0]] + [grp[k] for k in keep]) for v in CANDV + ["V4a", "V4b", "V4c"]}
        for n, k in enumerate(keep, start=1):
            b = grp[k]
            pr = pp.loc[(mid, b)]
            rec = {"mid": mid, "b": b, "pp_sim": pr.pp_sim, "pp_sim_min": pr.pp_sim_min}
            for v, s in cols.items():
                rec[v] = float(s[0] > s[n]) if np.isfinite(s[0]) and np.isfinite(s[n]) else 0.0
            for v, col in (("V1a", "v1a_d"), ("V1b", "v1b_d")):
                d = pr[col]
                rec[v] = float(d > 0) if (np.isfinite(d) and d != 0) else rec["B0"]
            out.append(rec)
    return pd.DataFrame(out)


def mol_acc(pt, cols, mask=None):
    x = pt if mask is None else pt[mask]
    return x.groupby("mid")[cols].mean()


def rr_scores(sc, pairs, lst, mid, v):
    """A v2 の list の候補の点 (変種 v)。式の群ごとに作る (V4b・V4c・V1a・V1b は群の文脈)。
    V1a・V1b は群の中で他の各候補との勝ちの割合 (同点 0.5、差が 0 か欠けなら B0 で決める)。"""
    smis, forms = lst["smis"], lst["forms"]
    out = {}
    pr = pairs.get(mid)
    for f in dict.fromkeys(forms):
        grp = [s for s, ff in zip(smis, forms) if ff == f]
        if len(grp) < 2:
            if v not in ("V1a", "V1b"):
                for s, x in zip(grp, sc.get("B0" if v in ("V4b", "V4c") else v, mid, grp)):
                    out[s] = x
            continue
        if v in ("V1a", "V1b"):
            b0 = dict(zip(grp, sc.get("B0", mid, grp)))
            col = "v1a_d" if v == "V1a" else "v1b_d"
            w = {s: [] for s in grp if np.isfinite(b0[s])}
            for i, a in enumerate(grp):
                for b in grp[i + 1:]:
                    if a not in w or b not in w:
                        continue
                    if (a, b) in pr.index:
                        d = pr.loc[(a, b), col]
                    elif (b, a) in pr.index:
                        d = -pr.loc[(b, a), col]
                    else:
                        d = np.nan
                    if not np.isfinite(d) or d == 0:
                        d = b0[a] - b0[b]
                    w[a].append(1.0 if d > 0 else 0.5 if d == 0 else 0.0)
                    w[b].append(0.0 if d > 0 else 0.5 if d == 0 else 1.0)
            for s, l in w.items():
                out[s] = float(np.mean(l)) if l else np.nan
        else:
            for s, x in zip(grp, sc.get(v, mid, grp)):
                out[s] = x
    return {k: float(x) for k, x in out.items() if x is not None and np.isfinite(x)}


def rr_of(lst, gl, lam):
    if lam == 0:
        o = list(range(len(lst["smis"])))
    else:
        o = gl_fuse.rerank_multi(lst["smis"], lst["smis"], lst["base"], lst["forms"], [{}, gl], [1.0, float(lam)],
                                 top_n=len(lst["smis"]))
    pos = [i for i, j in enumerate(o) if lst["truth"][j]]
    return 1.0 / (pos[0] + 1) if pos and pos[0] < 25 else 0.0


def slot0_margin(lst, gl):
    f0 = lst["forms"][0]
    v = [gl.get(s) for s, f in zip(lst["smis"], lst["forms"]) if f == f0]
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return np.nan
    z = np.sort(zs(v))[::-1]
    return float(z[0] - z[1])


def main():
    cs = pd.read_parquet(D / "cand_spec.parquet")
    pairs = pd.read_parquet(D / "pairs.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/p067/eval/cand_meta.parquet")
    layer = cs.groupby("mid").layer.first()
    meta = meta[meta.mid.isin(layer.index)]
    sc = Scores(cs)
    res = {"rules": "experiments/evidence/p075-prereg/rules.json"}

    # ---- 照合: B0 の pair・rr が p067 の O と一致
    pt = pair_table(sc, pairs, meta)
    pt["layer"] = pt.mid.map(layer)
    pt["half"] = pt.mid.map(half)
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule.parquet")
    pm = pm[(pm.tag == "O") & (pm.set == "J")].set_index("mid")
    acc0 = pt.groupby("mid").B0.mean()
    ref = pm.pair_b1.reindex(acc0.index)
    assert ref.notna().all() and np.allclose(acc0, ref, atol=1e-12), "B0 の pair が p067 の O とずれる"
    n_main_ref = int(pm[(pm.panel == "J-alt") & (pm.in_msg == False) & pm.pair_b1.notna()].shape[0])  # noqa: E712
    n_main = int(pt[pt.layer == MAIN].mid.nunique())
    assert n_main == n_main_ref, f"主の層の分子数 {n_main} ≠ p067 の {n_main_ref}"
    res["check"] = {"pair_main_n": n_main, "pair_matches_p067_O": True}

    # ---- A v2 の list
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {}
    for q, g in c.groupby("qid"):
        mid = q.split(":", 1)[1]
        if mid in layer.index and mid in sc.spec:
            lists[mid] = {"smis": g.smiles.tolist(), "base": g.a_score.astype(float).tolist(), "forms": g.formula.tolist(),
                          "truth": g.is_truth.tolist()}
    prr = {m: g.set_index(["a", "b"]) for m, g in pairs[pairs.ctx == "rr"].groupby("mid")}
    empty = pd.DataFrame(columns=["v1a_d", "v1b_d"], index=pd.MultiIndex.from_tuples([], names=["a", "b"]))
    for m in lists:
        prr.setdefault(m, empty)
    gl_by = {v: {m: rr_scores(sc, prr, lists[m], m, v) for m in lists} for v in ["B0"] + VARS}
    rr0 = {m: rr_of(lists[m], gl_by["B0"][m], 1.0) for m in lists}
    ref_rr = pm.rr.reindex(list(rr0))
    ok = ref_rr.notna()
    assert ok.sum() > 0 and np.allclose(np.array([rr0[m] for m in ref_rr.index[ok]]), ref_rr[ok].to_numpy(), atol=1e-12), \
        "B0 の rr が p067 の O とずれる"
    res["check"]["rr_matches_p067_O"] = int(ok.sum())
    rrv = pd.DataFrame({v: {m: rr_of(lists[m], gl_by[v][m], 1.0) for m in lists} for v in ["B0"] + VARS})
    rrv["layer"] = rrv.index.map(layer)
    rrv["half"] = rrv.index.map(half)
    res["check"]["rr_main_n"] = int((rrv.layer == MAIN).sum())

    # ---- 診断 1
    def diag1(x):
        o = {"n_mol": int(x.mid.nunique()), "n_pair": int(len(x)),
             "pp_sim_deciles": [r4(q) for q in np.nanquantile(x.pp_sim, np.linspace(0, 1, 11))]}
        for th in (NEAR,) + NEAR_SENS:
            near = x.pp_sim >= th
            mol = x.assign(near=near, lost=1 - x.B0)
            g = mol.groupby("mid")
            frac = g.near.mean()
            loss = g.lost.mean()
            loss_near = g.apply(lambda d: ((d.lost * d.near).sum() / len(d)), include_groups=False)
            acc_near = mol[mol.near].groupby("mid").B0.mean()
            acc_diff = mol[~mol.near].groupby("mid").B0.mean()
            rng = np.random.default_rng(0)
            ids = loss.index.to_numpy()
            bs = []
            for _ in range(2000):
                s = rng.choice(len(ids), len(ids))
                bs.append(loss_near.iloc[s].sum() / max(loss.iloc[s].sum(), 1e-12))
            o[f"th{th}"] = {"pair_frac_near": r4(near.mean()), "mol_frac_near": ci_mean(frac),
                            "acc_near": ci_mean(acc_near) if len(acc_near) else None, "acc_diff": ci_mean(acc_diff),
                            "loss_total": r4(loss.mean()), "loss_on_near": r4(loss_near.mean()),
                            "share_loss_on_near": r4(loss_near.sum() / loss.sum()),
                            "share_ci": [r4(np.quantile(bs, 0.025)), r4(np.quantile(bs, 0.975))]}
        return o

    res["diag1"] = {"main_read": diag1(pt[(pt.layer == MAIN) & (pt.half == "read")]),
                    "main_all": diag1(pt[pt.layer == MAIN]), "sub_all": diag1(pt[pt.layer == SUB])}

    # ---- 診断 2
    diff = pt.pp_sim < NEAR

    def var_delta(x, xm, v):
        a = mol_acc(x, ["B0", v], xm)
        return ci_delta(a.B0.to_numpy(), a[v].to_numpy())

    sel = pt[(pt.layer == MAIN) & (pt.half == "select")]
    rd = pt[(pt.layer == MAIN) & (pt.half == "read")]
    sel_d = {v: var_delta(sel, sel.pp_sim < NEAR, v) for v in VARS}
    s2 = max(VARS, key=lambda v: (sel_d[v]["d"], -VARS.index(v)))
    rsel, rrd = rrv[(rrv.layer == MAIN) & (rrv.half == "select")], rrv[(rrv.layer == MAIN) & (rrv.half == "read")]
    res["diag2"] = {
        "select_diff_pairs": sel_d, "S2": s2,
        "read": {v: {"diff_pairs": var_delta(rd, rd.pp_sim < NEAR, v), "all_pairs": var_delta(rd, None, v),
                     "rr": ci_delta(rrd.B0.to_numpy(), rrd[v].to_numpy()), "is_S2": v == s2} for v in VARS},
        "select_rr": {v: ci_delta(rsel.B0.to_numpy(), rsel[v].to_numpy()) for v in VARS},
        "sub_all": {v: {"all_pairs": var_delta(pt[pt.layer == SUB], None, v),
                        "rr": ci_delta(rrv[rrv.layer == SUB].B0.to_numpy(), rrv[rrv.layer == SUB][v].to_numpy())} for v in VARS},
    }

    # ---- 診断 3: 対の panel の margin
    mrows = []
    for mid, g in pt.groupby("mid"):
        t = meta[(meta.mid == mid) & (meta.role == "truth")].smiles.iloc[0]
        grp = [t] + g.b.tolist()
        s = sc.get("B0", mid, grp)
        z = zs(s)
        o = np.argsort(-z, kind="stable")
        mrows.append({"mid": mid, "margin": float(z[o[0]] - z[o[1]]), "top1": float(z[0] > np.max(z[1:])),
                      "layer": layer[mid], "half": half(mid)})
    mt = pd.DataFrame(mrows)
    ms = mt[(mt.layer == MAIN) & (mt.half == "select")]
    edges = [float(np.quantile(ms.margin, q / 100)) for q in GRID_Q]
    mt["bin"] = np.digitize(mt.margin, edges)
    mr = mt[(mt.layer == MAIN) & (mt.half == "read")]
    res["diag3"] = {"pair_margin": {"edges_from_select": [r4(e) for e in edges],
                                    "read_by_bin": {int(b): ci_mean(g.top1) for b, g in mr.groupby("bin")},
                                    "read_all": ci_mean(mr.top1),
                                    "sub_by_bin": {int(b): ci_mean(g.top1) for b, g in mt[mt.layer == SUB].groupby("bin")}}}
    # 門 (λ を margin で切り替え)
    mg = pd.Series({m: slot0_margin(lists[m], gl_by["B0"][m]) for m in lists})
    lam_cache = {}

    def rr_lam(m, lam):
        k = (m, lam)
        if k not in lam_cache:
            lam_cache[k] = rr_of(lists[m], gl_by["B0"][m], lam)
        return lam_cache[k]

    def gate_rr(mids, tau, lo, hi):
        return np.array([rr_lam(m, hi if (np.isfinite(mg[m]) and mg[m] >= tau) else lo) for m in mids])

    sel_m = [m for m in lists if layer[m] == MAIN and half(m) == "select"]
    rd_m = [m for m in lists if layer[m] == MAIN and half(m) == "read"]
    sub_m = [m for m in lists if layer[m] == SUB]
    taus = [float(np.nanpercentile(mg[sel_m], q)) for q in GRID_Q]
    grid = [(t, lo, hi) for t in taus for lo in LAM_LO for hi in LAM_HI]
    base_sel = gate_rr(sel_m, taus[0], 1.0, 1.0).mean()
    sel_scores = {g: gate_rr(sel_m, *g).mean() for g in grid}
    best = max(sel_scores.values())
    s3 = (taus[0], 1.0, 1.0) if np.isclose(best, base_sel) else next(g for g in grid if sel_scores[g] == best)
    b_rd = gate_rr(rd_m, taus[0], 1.0, 1.0)
    rd_scores = {g: gate_rr(rd_m, *g) for g in grid}
    ceil = max(grid, key=lambda g: rd_scores[g].mean())
    orc = np.array([max(rr_lam(m, 0.0), rr_lam(m, 1.0), rr_lam(m, 1000.0)) for m in rd_m])
    res["diag3"]["gate"] = {
        "taus_from_select": [r4(t) for t in taus], "S3": {"tau": r4(s3[0]), "lam_lo": s3[1], "lam_hi": s3[2]},
        "select_best_rr": r4(best), "select_base_rr": r4(base_sel),
        "read_S3": ci_delta(b_rd, gate_rr(rd_m, *s3)),
        "ceiling_grid_on_read": {"cfg": [r4(ceil[0]), ceil[1], ceil[2]], **ci_delta(b_rd, rd_scores[ceil])},
        "ceiling_oracle_lam_0_1_1000": ci_delta(b_rd, orc),
        "read_const_lambda": {str(l): ci_delta(b_rd, np.array([rr_lam(m, l) for m in rd_m])) for l in CONST},
        "read_by_margin_bin_rr": {},
        "sub": {"S3": ci_delta(gate_rr(sub_m, taus[0], 1.0, 1.0), gate_rr(sub_m, *s3)),
                "const": {str(l): ci_delta(gate_rr(sub_m, taus[0], 1.0, 1.0), np.array([rr_lam(m, l) for m in sub_m]))
                          for l in CONST}},
    }
    # margin の bin ごとの rr (λ 0 と 1 と 1000)
    mb = np.digitize(mg[rd_m].fillna(-1).to_numpy(), taus)
    for b in sorted(set(mb)):
        ids = [m for m, x in zip(rd_m, mb) if x == b]
        res["diag3"]["gate"]["read_by_margin_bin_rr"][int(b)] = {
            str(l): ci_mean(np.array([rr_lam(m, l) for m in ids])) for l in (0.0, 1.0, 1000.0)}

    # ---- 判定 (rules の verdict_rule)
    r2 = res["diag2"]["read"][s2]
    b_ok = r2["rr"]["ci"][0] > 0 or r2["all_pairs"]["ci"][0] > 0
    c_ok = res["diag3"]["gate"]["read_S3"]["ci"][0] > 0
    cand = [(r2["rr"]["d"], "B")] if b_ok else []
    if c_ok:
        cand.append((res["diag3"]["gate"]["read_S3"]["d"], "C"))
    share = res["diag1"]["main_read"][f"th{NEAR}"]["share_loss_on_near"]
    main_type = max(cand)[1] if cand else ("A1" if share >= 0.5 else "A2")
    res["verdict"] = {"B_confirmed": bool(b_ok), "C_confirmed": bool(c_ok), "share_loss_on_near": share, "main_type": main_type}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "read.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    per = pt.groupby("mid")[["B0"] + VARS].mean().join(mt.set_index("mid")[["margin", "top1", "bin"]])
    per["layer"] = per.index.map(layer)
    per["half"] = per.index.map(half)
    per.join(rrv[["B0"] + VARS].add_prefix("rr_")).join(mg.rename("rr_margin")).to_parquet(EV / "per_molecule.parquet")
    print(json.dumps({"check": res["check"], "verdict": res["verdict"], "S2": s2, "S3": res["diag3"]["gate"]["S3"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
