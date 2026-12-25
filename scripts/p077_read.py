"""PROP-077 の読み (規則 = experiments/evidence/p077-prereg/rules.json、ledger p077-prereg)。.venv で動かす。

入力: data/processed/p077/J/{peaks,pen,mf}.parquet (scripts/p077_magma.py)、PROP-075 の cand_spec (B0)・per_molecule (照合)、
      p067 の cand_meta、p003 の cand_table (A v2 の上位 25)
出力: experiments/evidence/p077-magma/{read.json,per_molecule.parquet,rescued_pairs.csv}
実行: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p077_read.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p075_read as P5  # noqa: E402  (half・zs・ci・rr_of・Scores を PROP-075 と同じ定義で使う)

D77 = ROOT / "data/processed/p077/J"
EV = ROOT / "experiments/evidence/p077-magma"
RULES = json.load(open(ROOT / "experiments/evidence/p077-prereg/rules.json"))
GRID = [(pm, w) for pm in RULES["grid_magma"]["P_miss"] for w in RULES["grid_magma"]["weight"]]
GRID_W = RULES["stage4_combination"]["grid_w"]
MAIN, SUB = P5.MAIN, P5.SUB
r4, ci_mean, ci_delta, half, zs = P5.r4, P5.ci_mean, P5.ci_delta, P5.half, P5.zs


def cfg_name(c):
    return f"P{c[0]}_{c[1]}"


class Magma:
    """ピークごとの最小 penalty から候補の点を作る (P_miss・重みは格子の点ごと)。"""

    def __init__(self):
        pk = pd.read_parquet(D77 / "peaks.parquet")
        self.w = {(r.mid, r.j): np.asarray(r.it, float) for r in pk.itertuples()}
        pen = pd.read_parquet(D77 / "pen.parquet")
        self.ok = pen.drop_duplicates(["mid", "cand"]).set_index(["mid", "cand"]).ok
        self.pen = pen
        self._cache = {}

    def scores(self, cfg):
        """{(mid, cand): 点} (spectrum の平均、使えるピークの無い spectrum は飛ばす。生成失敗は NaN)。"""
        if cfg in self._cache:
            return self._cache[cfg]
        pm, wt = cfg
        out = {}
        acc = {}
        for r in self.pen.itertuples():
            w = self.w[(r.mid, r.j)]
            if len(w) == 0:
                continue
            k = (r.mid, r.cand)
            if not r.ok:
                out[k] = np.nan
                continue
            ww = np.sqrt(w) if wt == "sqrt" else w
            p = np.asarray(r.pen, float)
            s = -float(np.sum(ww * np.where(np.isfinite(p), p, pm)) / np.sum(ww))
            acc.setdefault(k, []).append(s)
        for k, v in acc.items():
            out[k] = float(np.mean(v))
        self._cache[cfg] = out
        return out


def cmp(a, b):
    """3 値の支持: +1 = a を上に、-1 = b を上に、0 = 同点・欠け。"""
    if not (np.isfinite(a) and np.isfinite(b)) or a == b:
        return 0
    return 1 if a > b else -1


def build_pairs(sc, meta, layer):
    """PROP-075 の pair_table と同じ対 (正解 + b1 で両方に B0)。群 = 正解 + B0 のある decoy。"""
    groups = {}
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
        if keep:
            groups[mid] = ([grp[0]] + [grp[k] for k in keep], np.array([b0[0]] + [b0[k] for k in keep]))
    return groups


def pair_rows(groups, mag, mf, layer, w_mag=None, w_mf=None):
    rows = []
    for mid, (grp, b0) in groups.items():
        m = np.array([mag.get((mid, c), np.nan) for c in grp])
        f = np.array([mf.get((mid, c), np.nan) for c in grp])
        zb = np.array(zs(b0))
        zm, zf = np.array(zs(m)), np.array(zs(f))
        for k in range(1, len(grp)):
            rec = {"mid": mid, "b": grp[k], "layer": layer[mid], "half": half(mid),
                   "B0": float(b0[0] > b0[k]), "mag": cmp(m[0], m[k]), "mf": cmp(f[0], f[k]),
                   "dS": m[0] - m[k]}
            for w in GRID_W:
                fz = zb + w * zm
                rec[f"comb_mag_{w}"] = float(fz[0] > fz[k])
                fz = zb + w * zf
                rec[f"comb_mf_{w}"] = float(fz[0] > fz[k])
            if w_mag is not None and w_mf is not None:
                fz = zb + w_mag * zm + w_mf * zf
                rec["comb_both"] = float(fz[0] > fz[k])
            rows.append(rec)
    return pd.DataFrame(rows)


def rr_arm(lists, gl, extra, lams):
    """A v2 の list の rr。extra = 追加の点 dict の list (GL のある候補だけに絞る)。"""
    out = {}
    for m, lst in lists.items():
        g = gl[m]
        ds, ls = ([g], [1.0]) if g else ([], [])
        for e, l in zip(extra, lams):
            ds.append({s: v for s, v in e[m].items() if s in g and np.isfinite(v)})
            ls.append(float(l))
        if not ds:
            o = list(range(len(lst["smis"])))
        else:
            import gl_fuse
            o = gl_fuse.rerank_multi(lst["smis"], lst["smis"], lst["base"], lst["forms"], ds, ls, top_n=len(lst["smis"]))
        pos = [i for i, j in enumerate(o) if lst["truth"][j]]
        out[m] = 1.0 / (pos[0] + 1) if pos and pos[0] < 25 else 0.0
    return pd.Series(out)


def rr_mag_only(lists, mag_d):
    import gl_fuse
    out = {}
    for m, lst in lists.items():
        o = gl_fuse.rerank_multi(lst["smis"], lst["smis"], lst["base"], lst["forms"], [mag_d[m]], [1.0], top_n=len(lst["smis"]))
        pos = [i for i, j in enumerate(o) if lst["truth"][j]]
        out[m] = 1.0 / (pos[0] + 1) if pos and pos[0] < 25 else 0.0
    return pd.Series(out)


def mol_mean(df, col, mask=None):
    x = df if mask is None else df[mask]
    return x.groupby("mid")[col].mean()


def power_block(pt):
    """MAGMa 単独の力・救う / 壊す (pt はその側・その層の対)。"""
    acc_s = mol_mean(pt.assign(v=(pt.mag == 1).astype(float)), "v")
    acc_h = mol_mean(pt.assign(v=np.where(pt.mag == 1, 1.0, np.where(pt.mag == 0, 0.5, 0.0))), "v")
    wrong, right = pt[pt.B0 == 0], pt[pt.B0 == 1]
    res = wrong[wrong.mag == 1]
    brk = right[right.mag == -1]
    return {"n_mol": int(pt.mid.nunique()), "n_pair": int(len(pt)),
            "acc_strict": ci_mean(acc_s), "acc_half": ci_mean(acc_h), "tie_rate": r4((pt.mag == 0).mean()),
            "B0_acc": ci_mean(mol_mean(pt, "B0")),
            "rescue": {"n_pair_B0_wrong": int(len(wrong)), "n_rescued": int(len(res)), "rate": r4(len(res) / max(len(wrong), 1)),
                       "n_mol_B0_wrong": int(wrong.mid.nunique()), "n_mol_rescued": int(res.mid.nunique()),
                       "mag_tie_on_wrong": r4((wrong.mag == 0).mean()), "mag_against_on_wrong": r4((wrong.mag == -1).mean())},
            "break": {"n_pair_B0_right": int(len(right)), "n_broken": int(len(brk)), "rate": r4(len(brk) / max(len(right), 1)),
                      "n_mol_broken": int(brk.mid.nunique()), "mag_tie_on_right": r4((right.mag == 0).mean())}}


def decompose(mg, pen_idx, mid, t, d, cfg):
    """ΔS = S(t) − S(d) をピークの区分の寄与に分ける (spectrum の平均)。"""
    pm, wt = cfg
    parts = {"both": 0.0, "truth_only": 0.0, "decoy_only": 0.0}
    cnt = {"both": 0, "truth_only": 0, "decoy_only": 0, "neither": 0, "both_t_cheaper": 0, "both_d_cheaper": 0}
    top_t = []
    js = [j for (m, c, j) in pen_idx if m == mid and c == t]
    used = 0
    for j in js:
        w = mg.w[(mid, j)]
        if len(w) == 0 or (mid, d, j) not in pen_idx:
            continue
        used += 1
        ww = np.sqrt(w) if wt == "sqrt" else w
        ww = ww / ww.sum()
        pt, pd_ = pen_idx[(mid, t, j)], pen_idx[(mid, d, j)]
        ft, fd = np.isfinite(pt), np.isfinite(pd_)
        b = ft & fd
        parts["both"] += float(np.sum(ww[b] * (pd_[b] - pt[b])))
        parts["truth_only"] += float(np.sum(ww[ft & ~fd] * (pm - pt[ft & ~fd])))
        parts["decoy_only"] += float(np.sum(ww[~ft & fd] * (pd_[~ft & fd] - pm)))
        cnt["both"] += int(b.sum()); cnt["truth_only"] += int((ft & ~fd).sum()); cnt["decoy_only"] += int((~ft & fd).sum())
        cnt["neither"] += int((~ft & ~fd).sum())
        cnt["both_t_cheaper"] += int((b & (pt < pd_)).sum()); cnt["both_d_cheaper"] += int((b & (pt > pd_)).sum())
        mz = np.asarray(mg.mz[(mid, j)])
        for p in np.where(ft & ~fd)[0]:
            top_t.append((float(ww[p]), round(float(mz[p]), 4), float(pt[p])))
    if used == 0:
        return None
    parts = {k: v / used for k, v in parts.items()}
    top_t = sorted(top_t, reverse=True)[:3]
    return parts, cnt, top_t


def main():
    meta = pd.read_parquet(ROOT / "data/processed/p067/eval/cand_meta.parquet")
    cs = pd.read_parquet(ROOT / "data/processed/p075/diag/cand_spec.parquet")
    layer = cs.groupby("mid").layer.first()
    meta = meta[meta.mid.isin(layer.index)]
    sc = P5.Scores(cs)
    mg = Magma()
    pk = pd.read_parquet(D77 / "peaks.parquet")
    mg.mz = {(r.mid, r.j): np.asarray(r.mz, float) for r in pk.itertuples()}
    mfd = pd.read_parquet(D77 / "mf.parquet")
    mf = {(r.mid, r.cand): r.mf for r in mfd.itertuples()}
    # j の並びが p075 と同じ (= gl の covered の順) を数で確かめる
    nj75 = cs[cs.adset == "H"].groupby("mid").j.nunique()
    nj77 = pk.groupby("mid").j.nunique()
    common = nj75.index.intersection(nj77.index)
    assert len(common) == len(nj75) and (nj75[common] == nj77[common]).all(), "spectrum の本数が p075 とずれる"
    groups = build_pairs(sc, meta, layer)
    res = {"rules": "experiments/evidence/p077-prereg/rules.json"}
    per75 = pd.read_parquet(ROOT / "experiments/evidence/p075-diag/per_molecule.parquet")

    # ---- 段 1: 格子ごとの単独の力 (選ぶ側で S_mag)
    grid_sel, grid_read = {}, {}
    pts = {}
    for c in GRID:
        pt = pair_rows(groups, mg.scores(c), mf, layer)
        pts[c] = pt
        sel = pt[(pt.layer == MAIN) & (pt.half == "select")]
        grid_sel[cfg_name(c)] = power_block(sel)["acc_half"]
        grid_read[cfg_name(c)] = power_block(pt[(pt.layer == MAIN) & (pt.half == "read")])
    s_mag = max(GRID, key=lambda c: (grid_sel[cfg_name(c)]["mean"], -GRID.index(c)))
    pt = pts[s_mag]
    # 照合: B0 の対が p075 と同じ
    b0m = pt.groupby("mid").B0.mean()
    ref = per75.B0.reindex(b0m.index)
    assert ref.notna().all() and np.allclose(b0m, ref, atol=1e-12), "B0 の対の正答率が p075 とずれる"
    res["check"] = {"pair_mol": int(len(b0m)), "pair_main_n": int(pt[pt.layer == MAIN].mid.nunique()),
                    "B0_pair_matches_p075": True,
                    "magma_fail_rate": r4(1 - mg.ok.mean()), "mf_nan_rate": r4(float(np.mean(~np.isfinite(mfd.mf))))}
    rd = pt[(pt.layer == MAIN) & (pt.half == "read")]
    res["stage1"] = {"select_acc_half": grid_sel, "S_mag": cfg_name(s_mag), "read": power_block(rd),
                     "read_all_grid_descriptive": {k: {"acc_half": v["acc_half"]["mean"], "acc_strict": v["acc_strict"]["mean"],
                                                       "rescued": v["rescue"]["n_rescued"], "broken": v["break"]["n_broken"]}
                                                   for k, v in grid_read.items()},
                     "sub": power_block(pt[pt.layer == SUB])}

    # ---- 段 2: MetFrag-lite との重複
    def overlap(x):
        res_m = x[(x.B0 == 0) & (x.mag == 1)]
        mfp = x.assign(mag=x.mf)
        return {"agree_3way": r4((x.mag == x.mf).mean()),
                "agree_when_both_decide": r4((x.mag == x.mf)[(x.mag != 0) & (x.mf != 0)].mean()),
                "mf_tie_rate": r4((x.mf == 0).mean()),
                "mag_rescued_n": int(len(res_m)), "mag_rescued_also_mf": int((res_m.mf == 1).sum()),
                "share_mag_rescued_also_mf": r4((res_m.mf == 1).mean()) if len(res_m) else None,
                "mf_alone": power_block(mfp)}
    res["stage2"] = {"read": overlap(rd), "sub": overlap(pt[pt.layer == SUB])}

    # ---- 段 3: 救えた対の中身 (読む側)
    pen_idx = {(r.mid, r.cand, r.j): np.asarray(r.pen, float) for r in mg.pen.itertuples() if r.ok}
    truth_of = meta[meta.role == "truth"].groupby("mid").smiles.first()
    resc = rd[(rd.B0 == 0) & (rd.mag == 1)]
    dec_rows = []
    for r in resc.itertuples():
        out = decompose(mg, pen_idx, r.mid, truth_of[r.mid], r.b, s_mag)
        if out is None:
            continue
        parts, cnt, top_t = out
        dec_rows.append({"mid": r.mid, "truth": truth_of[r.mid], "decoy": r.b, "dS": r.dS, **{f"c_{k}": v for k, v in parts.items()},
                         **{f"n_{k}": v for k, v in cnt.items()}, "top_truth_only_peaks": json.dumps(top_t)})
    dec = pd.DataFrame(dec_rows)
    EV.mkdir(parents=True, exist_ok=True)
    if len(dec):
        dec.sort_values("dS", ascending=False).to_csv(EV / "rescued_pairs.csv", index=False)
        tot = dec[["c_both", "c_truth_only", "c_decoy_only"]].sum()
        main_src = np.where(dec.c_truth_only + dec.c_decoy_only > dec.c_both, "explain", "penalty")
        res["stage3"] = {"n_pair": int(len(dec)), "n_mol": int(dec.mid.nunique()),
                         "dS_sum_by_part": {k: r4(v) for k, v in tot.items()},
                         "share_explain_vs_penalty": {"explain (片方だけが説明)": r4((tot.c_truth_only + tot.c_decoy_only) / tot.sum()),
                                                      "penalty (両方が説明、切断の差)": r4(tot.c_both / tot.sum())},
                         "pairs_main_source": pd.Series(main_src).value_counts().to_dict(),
                         "median_counts": {k: r4(dec[f"n_{k}"].median()) for k in ("both", "truth_only", "decoy_only", "neither",
                                                                                   "both_t_cheaper", "both_d_cheaper")},
                         "dS_median": r4(dec.dS.median())}
        # 比較: 救えなかった B0 誤答の対 (MAGMa が decoy を支持) の同じ分解
        lost = rd[(rd.B0 == 0) & (rd.mag == -1)]
        lr = [decompose(mg, pen_idx, r.mid, truth_of[r.mid], r.b, s_mag) for r in lost.itertuples()]
        lr = [x[0] for x in lr if x is not None]
        if lr:
            lt = pd.DataFrame(lr).sum()
            res["stage3"]["contrast_mag_wrong_on_B0_wrong"] = {"n_pair": len(lr), "dS_sum_by_part": {k: r4(v) for k, v in lt.items()}}

    # ---- 段 4: 組み合わせ
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {}
    for q, g in c.groupby("qid"):
        mid = q.split(":", 1)[1]
        if mid in layer.index and mid in sc.spec:
            lists[mid] = {"smis": g.smiles.tolist(), "base": g.a_score.astype(float).tolist(), "forms": g.formula.tolist(),
                          "truth": g.is_truth.tolist()}
    gl = {m: {s: float(v) for s, v in zip(l["smis"], sc.get("B0", m, l["smis"])) if np.isfinite(v)} for m, l in lists.items()}
    magS = mg.scores(s_mag)
    mag_d = {m: {s: magS.get((m, s), np.nan) for s in l["smis"]} for m, l in lists.items()}
    mf_d = {m: {s: mf.get((m, s), np.nan) for s in l["smis"]} for m, l in lists.items()}
    rr0 = rr_arm(lists, gl, [], [])
    ref = per75.rr_B0.reindex(rr0.index)
    ok = ref.notna()
    assert ok.sum() > 0 and np.allclose(rr0[ok], ref[ok], atol=1e-12), "B0 の rr が p075 とずれる"
    res["check"]["rr_matches_p075"] = int(ok.sum())
    rr_mag = {w: rr_arm(lists, gl, [mag_d], [w]) for w in GRID_W}
    rr_mf = {w: rr_arm(lists, gl, [mf_d], [w]) for w in GRID_W}
    lay = pd.Series({m: layer[m] for m in lists})
    hv = pd.Series({m: half(m) for m in lists})
    sel_m = lay.index[(lay == MAIN) & (hv == "select")]
    rd_m = lay.index[(lay == MAIN) & (hv == "read")]
    sub_m = lay.index[lay == SUB]
    s4 = max(GRID_W, key=lambda w: (rr_mag[w][sel_m].mean(), -w))
    s4f = max(GRID_W, key=lambda w: (rr_mf[w][sel_m].mean(), -w))
    rr_both = rr_arm(lists, gl, [mag_d, mf_d], [s4, s4f])
    rr_magonly = rr_mag_only(lists, mag_d)
    pt4 = pair_rows(groups, magS, mf, layer, w_mag=s4, w_mf=s4f)
    r4p = pt4[(pt4.layer == MAIN) & (pt4.half == "read")]
    s4p = pt4[pt4.layer == SUB]

    def pair_delta(x, col):
        a = x.groupby("mid")[["B0", col]].mean()
        return ci_delta(a.B0.to_numpy(), a[col].to_numpy())

    def flips(x, col):
        return {"rescued_pairs": int(((x.B0 == 0) & (x[col] == 1)).sum()), "broken_pairs": int(((x.B0 == 1) & (x[col] == 0)).sum())}

    res["stage4"] = {
        "select_rr_by_w": {str(w): r4(rr_mag[w][sel_m].mean()) for w in GRID_W}, "select_rr_base": r4(rr0[sel_m].mean()),
        "S4_w": s4,
        "read": {"rr": ci_delta(rr0[rd_m].to_numpy(), rr_mag[s4][rd_m].to_numpy()),
                 "all_pairs": pair_delta(r4p, f"comb_mag_{s4}"), "pair_flips": flips(r4p, f"comb_mag_{s4}")},
        "read_all_w_descriptive": {str(w): {"rr_d": ci_delta(rr0[rd_m].to_numpy(), rr_mag[w][rd_m].to_numpy())["d"],
                                            "pair_d": pair_delta(r4p, f"comb_mag_{w}")["d"]} for w in GRID_W},
        "descriptive": {
            "mf_S4f_w": s4f,
            "mf_read_rr": ci_delta(rr0[rd_m].to_numpy(), rr_mf[s4f][rd_m].to_numpy()),
            "mf_read_pairs": pair_delta(r4p, f"comb_mf_{s4f}"),
            "both_read_rr": ci_delta(rr0[rd_m].to_numpy(), rr_both[rd_m].to_numpy()),
            "both_vs_mf_read_rr": ci_delta(rr_mf[s4f][rd_m].to_numpy(), rr_both[rd_m].to_numpy()),
            "both_read_pairs": pair_delta(r4p, "comb_both"),
            "mag_only_read_rr (GL なし、λ 1)": ci_delta(rr0[rd_m].to_numpy(), rr_magonly[rd_m].to_numpy()),
            "sub_rr": ci_delta(rr0[sub_m].to_numpy(), rr_mag[s4][sub_m].to_numpy()),
            "sub_pairs": pair_delta(s4p, f"comb_mag_{s4}"),
        },
    }

    # ---- 判定 (rules の verdict_rule、上から順)
    r_rr, r_pr = res["stage4"]["read"]["rr"], res["stage4"]["read"]["all_pairs"]
    p1 = res["stage1"]["read"]
    t1 = r_rr["ci"][0] > 0 or r_pr["ci"][0] > 0
    no_power = p1["acc_half"]["ci"][0] <= 0.5
    resc_le_brk = p1["rescue"]["n_rescued"] <= p1["break"]["n_broken"]
    share_mf = res["stage2"]["read"]["share_mag_rescued_also_mf"]
    if t1:
        typ, sub = "T1", "GLACIER の誤答を救い、壊す分より多い"
    elif no_power:
        typ, sub = "T3", "判別の力が無い (単独の acc_half の CI が 0.5 を含む)"
    elif resc_le_brk:
        typ, sub = "T3", "GLACIER に対して判別の力が無い (救う件数 ≤ 壊す件数)"
    elif share_mf is not None and share_mf >= 0.5:
        typ, sub = "T2", "MetFrag-lite と重複していて上積みが無い"
    else:
        typ, sub = "T3", "判別の力はあるが組み合わせの得が検出できない (MetFrag-lite とも重ならない)"
    res["verdict"] = {"type": typ, "sub_label": sub, "T1_cond": bool(t1), "no_power": bool(no_power),
                      "rescued_le_broken": bool(resc_le_brk), "share_mag_rescued_also_mf": share_mf}
    (EV / "read.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    per = pt.assign(mag_s=(pt.mag == 1).astype(float)).groupby("mid")[["B0", "mag_s"]].mean()
    per = per.join(pd.DataFrame({"rr_B0": rr0, "rr_mag_S4": rr_mag[s4], "rr_mf": rr_mf[s4f], "rr_both": rr_both,
                                 "rr_mag_only": rr_magonly}), how="outer")
    per["layer"] = per.index.map(layer)
    per["half"] = per.index.map(half)
    per.to_parquet(EV / "per_molecule.parquet")
    print(json.dumps({"check": res["check"], "S_mag": res["stage1"]["S_mag"], "S4": s4, "verdict": res["verdict"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
