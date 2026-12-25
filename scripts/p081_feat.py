"""PROP-081 対の判別器の特徴量 (予測 A・B × 実測)。**.venv_fwd 専用** (gl_runner の numba の kernel)。CPU のみ。

対 (a, b) と分子の [M+H]+ spectrum の組ごとに特徴を作り、両方の予測がある spectrum で平均する。
J と学習で**同じ関数** (pair_feats) を使う。前処理・許容幅・予測の引き方は p075_diag と同じ (clean_query・pred_of・prep)。
  反対称 (a と b を入れ替えると符号が反転、名前 d_*): 変種 5 つの類似度の差、説明できた実測の重みの差 (全体・固有ピーク・
    m/z/前駆体 の 4 区間)、上位 1/3/5 本の実測ピークを当てた数の差、予測の精度 (実測に当たる予測の重み) の差 (全体・4 区間)、
    固有の予測ピークが当たる / 外れる重みの差、線形の内積の差、予測ピーク数の差
  対称 (s_*): B0 の平均、予測どうしの類似 pp、両方が説明する / どちらも説明しない実測の重み、前駆体 m/z、実測ピーク数、
    CE bucket、装置 token、実測の重みの entropy、spectrum 数
  B0a・B0b: 候補の点 (= gl_out、spectrum の平均)。読みの B0 の勝ち負けはこの 2 つで決める (p075 の pair_table と同じ)
集合:
  --set J      公式 GL の保存物 (data/processed/p075/pred/{J,JNa}) で、J-alt の MSG 外 (p075 の主の層) と J-np の items_J の全分子。
               対 = ctx pair (正解 × b1) と ctx rr (A v2 の上位 25 の同じ式の群の中の全対)。p075_diag と同じ作り
  --set train  data/processed/p081/pred/<name> (scripts/p081_gl_dump.py) の各分子の (正解, decoy) の対 (ctx train)
検査: 候補の B0 (spectrum 平均) が gl_out と一致 (|差| ≤ 1e-9)、対が 0 本・特徴が全部 0 の列は assert で落とす
出力: data/processed/p081/feat/{J,train}.parquet
実行: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p081_feat.py --set J|train
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p075_diag import R, SIMV, TOL, PPM, clean_query, dot_matched, matched_mask, pred_of, prep  # noqa: E402

P75 = ROOT / "data/processed/p075"
P81 = ROOT / "data/processed/p081"
EVD = ROOT / "data/processed/p067/eval"
OUT = P81 / "feat"
REG = (0.3, 0.6, 0.9)                        # m/z / 前駆体 の区間の境
ANTI = (["d_" + v for v in SIMV] + ["d_expl", "d_uniq"] + [f"d_expl_r{k}" for k in range(4)]
        + [f"d_uniq_r{k}" for k in range(4)] + ["d_top1", "d_top3", "d_top5", "d_prec"] + [f"d_prec_r{k}" for k in range(4)]
        + ["d_upconf", "d_upunconf", "d_dot", "d_npk"])
SYM = ["s_B0", "s_pp", "s_both", "s_neither", "s_prec", "s_nq", "s_ceb", "s_instr", "s_qent"]


def covered(item):
    out = []
    for sp in item.get("spectra") or []:
        if R.is_covered(sp) and sp["adduct"] == "[M+H]+":
            cm, ci = clean_query(sp)
            cm, ci = cm.astype(np.float64), ci.astype(np.float64)
            qm, qp = prep(cm, ci, 1.0, True)
            qv = {v: prep(cm, ci, p, e) for v, (p, e, _, _) in SIMV.items()}
            out.append({"qm": qm, "qp": qp, "qv": qv, "ad": sp["adduct"], "ins": R.instr_token(sp),
                        "ceb": R.ce_bucket(R.spectrum_ce(sp)), "prec": float(sp["prec"])})
    return out


def cand_spec(cov, cache, c, mc):
    """候補 c の spectrum ごとの量 (予測が無い spectrum は None)。"""
    out = []
    for q in cov:
        pr = pred_of(cache, c, q["ad"], q["ins"], q["ceb"], mc)
        if pr is None:
            out.append(None)
            continue
        pm, pp = prep(pr[0], pr[1], 1.0, True)
        sims = {}
        for v, (p, e, tl, pm_) in SIMV.items():
            a, b = prep(pr[0], pr[1], p, e)
            s = R.entropy_sim(q["qv"][v][0], q["qv"][v][1], a, b, tl, pm_)
            sims[v] = float(s) if np.isfinite(s) else np.nan
        out.append({"pm": pm, "pp": pp, "mq": matched_mask(q["qm"], pm, TOL, PPM), "mp": matched_mask(pm, q["qm"], TOL, PPM),
                    "sims": sims, "dot": dot_matched(q["qm"], q["qp"], pm, pp, TOL, PPM)})
    return out


def pair_feats(cov, A, B):
    """対 (a, b) の特徴 (spectrum の平均)。A・B は cand_spec の出力。両方の予測がある spectrum が無ければ None。"""
    rows = []
    for q, x, y in zip(cov, A, B):
        if x is None or y is None:
            continue
        qm, qp, prec = q["qm"], q["qp"], q["prec"]
        r = {}
        for v in SIMV:
            r["d_" + v] = x["sims"][v] - y["sims"][v]
        ua = ~matched_mask(x["pm"], y["pm"], TOL, PPM)
        ub = ~matched_mask(y["pm"], x["pm"], TOL, PPM)
        qa_u = matched_mask(qm, x["pm"][ua], TOL, PPM)
        qb_u = matched_mask(qm, y["pm"][ub], TOL, PPM)
        r["d_expl"] = float(qp[x["mq"]].sum() - qp[y["mq"]].sum())
        r["d_uniq"] = float(qp[qa_u].sum() - qp[qb_u].sum())
        rq = np.digitize(qm / prec, REG)
        for k in range(4):
            m = rq == k
            r[f"d_expl_r{k}"] = float(qp[x["mq"] & m].sum() - qp[y["mq"] & m].sum())
            r[f"d_uniq_r{k}"] = float(qp[qa_u & m].sum() - qp[qb_u & m].sum())
        o = np.argsort(-qp, kind="stable")
        for k in (1, 3, 5):
            t = o[:k]
            r[f"d_top{k}"] = float(x["mq"][t].sum() - y["mq"][t].sum()) / k
        r["d_prec"] = float(x["pp"][x["mp"]].sum() - y["pp"][y["mp"]].sum())
        ra, rb = np.digitize(x["pm"] / prec, REG), np.digitize(y["pm"] / prec, REG)
        for k in range(4):
            r[f"d_prec_r{k}"] = float(x["pp"][x["mp"] & (ra == k)].sum() - y["pp"][y["mp"] & (rb == k)].sum())
        r["d_upconf"] = float(x["pp"][ua & x["mp"]].sum() - y["pp"][ub & y["mp"]].sum())
        r["d_upunconf"] = float(x["pp"][ua & ~x["mp"]].sum() - y["pp"][ub & ~y["mp"]].sum())
        r["d_dot"] = x["dot"] - y["dot"]
        r["d_npk"] = float(len(x["pm"]) - len(y["pm"]))
        r["s_B0"] = 0.5 * (x["sims"]["B0"] + y["sims"]["B0"])
        s = R.entropy_sim(x["pm"], x["pp"], y["pm"], y["pp"], TOL, PPM)
        r["s_pp"] = float(s) if np.isfinite(s) else np.nan
        r["s_both"] = float(qp[x["mq"] & y["mq"]].sum())
        r["s_neither"] = float(qp[~x["mq"] & ~y["mq"]].sum())
        r["s_prec"] = prec
        r["s_nq"] = float(len(qm))
        r["s_ceb"] = q["ceb"] if np.isfinite(q["ceb"]) else -1.0
        r["s_instr"] = 1.0 if q["ins"] == "Orbitrap" else 0.0
        r["s_qent"] = float(-(qp[qp > 0] * np.log(qp[qp > 0])).sum())
        rows.append(r)
    if not rows:
        return None
    d = pd.DataFrame(rows)
    out = d.mean().to_dict()
    out["s_pp_min"] = float(d.s_pp.min())
    out["n_spec"] = len(rows)
    return out


def b0_of(cs):
    v = [x["sims"]["B0"] for x in cs if x is not None and np.isfinite(x["sims"]["B0"])]
    return float(np.mean(v)) if v else np.nan


def work(args):
    mid, item, pairs, gl_ref, key = args
    cache = G[key]
    cov = covered(item)
    assert cov, f"{mid}: [M+H]+ の spectrum が無い"
    mc, cs = {}, {}
    need = list(dict.fromkeys([a for _, a, _ in pairs] + [b for _, _, b in pairs]))
    for c in need:
        cs[c] = cand_spec(cov, cache, c, mc)
        ref = gl_ref.get(c)
        b0 = b0_of(cs[c])
        if ref is None:
            assert not np.isfinite(b0), f"{mid}: gl_out が None の候補に点が付いた"
        else:
            assert abs(b0 - ref) <= 1e-9, f"{mid}: B0 {b0} と gl_out {ref} がずれる"
    out = []
    for ctx, a, b in pairs:
        f = pair_feats(cov, cs[a], cs[b])
        if f is None:
            continue
        f.update({"ctx": ctx, "mid": mid, "a": a, "b": b, "B0a": b0_of(cs[a]), "B0b": b0_of(cs[b])})
        out.append(f)
    return out


G = {}


def load_pred(d):
    """= p075_diag.load_pred だが保存物の dir を直接受ける。"""
    idx = pd.read_parquet(Path(d) / "pred_index.parquet")
    z = np.load(Path(d) / "pred_peaks.npz")
    mz, it = z["mz"], z["it"]                                       # 1 回だけ読む
    return {(r.smiles, r.adduct, r.instr, float(r.ce)): None if r.n == 0 else (
        mz[r.off:r.off + r.n].astype(np.float64), it[r.off:r.off + r.n].astype(np.float64)) for r in idx.itertuples()}


def init(stores):
    for k, p in stores.items():
        G[k] = load_pred(p)


def jobs_J():
    """p075_diag と同じ対の作り。対象 = J-alt の MSG 外 + J-np の items_J の全分子。"""
    items = {it["mid"]: it for it in json.load(open(EVD / "items_J.json"))}
    gl = json.load(open(P75 / "pred/J/gl_out.json"))
    meta = pd.read_parquet(EVD / "cand_meta.parquet")
    mm = pd.read_parquet(ROOT / "data/processed/p003/mol_msg.parquet").set_index("qid")
    alt = meta[meta.panel.eq("J-alt")].mid.unique()
    io = {m: mm.in_msg.get(f"J-alt:{m}") for m in alt}
    targets = {m: "J-alt_msg_out" for m, v in io.items() if v is not None and pd.notna(v) and not bool(v)}
    lay = pd.read_parquet(ROOT / "data/processed/p080/diag/layers.parquet").set_index("mid").layer
    targets.update({m: lay[m] for m in lay.index if m in items})
    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    lists = {q: g for q, g in c.groupby("qid")}
    jobs = []
    for mid in targets:
        if mid not in items:
            continue
        g = meta[meta.mid == mid]
        panel = g.panel.iloc[0]
        t = g[g.role == "truth"].smiles.iloc[0]
        pairs = [("pair", t, b) for b in g[g.role == "b1"].smiles if b != t]
        lst = lists.get(f"{panel}:{mid}")
        if lst is not None:
            for _, gg in lst.groupby("formula", sort=False):
                grp = gg.smiles.tolist()
                pairs += [("rr", a, b) for k, a in enumerate(grp) for b in grp[k + 1:] if a != b]
        pairs = list(dict.fromkeys(pairs))
        jobs.append((mid, items[mid], pairs, gl[mid], "J"))
    return jobs, targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["J", "train"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.set == "J":
        jobs, targets = jobs_J()
        stores = {"J": str(P75 / "pred/J")}
    else:
        mols = pd.read_parquet(P81 / "mols.parquet").set_index("mid")
        jobs, stores = [], {}
        for d in sorted((P81 / "pred").iterdir()):
            if not (d / "done.json").exists() or not d.name.startswith(("main_", "sens_")):
                continue                                            # smoke などの dir は使わない
            stores[d.name] = str(d)
            gl = json.load(open(d / "gl_out.json"))
            for it in json.load(open(P81 / f"items/{d.name}.json")):
                t = it["cands"][0]
                assert t == mols.smiles[it["mid"]], f"{it['mid']}: 先頭の候補が正解でない"
                jobs.append((it["mid"], it, [("train", t, b) for b in it["cands"][1:] if b != t], gl[it["mid"]], d.name))
        assert {"main_0", "main_1", "main_2"} <= set(stores), f"保存物が揃っていない: {sorted(stores)}"
        targets = {m: mols.layer[m] for m, *_ in jobs}
    print(a.set, "分子", len(jobs), "対", sum(len(j[2]) for j in jobs), flush=True)
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    rows = []
    # 保存物ごとに worker の pool を分ける (全部を各 worker に読むとメモリが重い)
    for key in stores:
        js = [j for j in jobs if j[4] == key]
        with ProcessPoolExecutor(nw, initializer=init, initargs=({key: stores[key]},)) as ex:
            for k, r in enumerate(ex.map(work, js, chunksize=8)):
                rows += r
                if k % 500 == 0:
                    print(key, k, len(js), len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["layer"] = df.mid.map(targets)
    assert len(df), "対が 0 本"
    for col in ANTI + SYM:
        assert col in df and df[col].abs().sum() > 0, f"特徴 {col} が全部 0 か無い"
    df.to_parquet(OUT / f"{a.set}.parquet", index=False)
    print({"rows": len(df), "by_ctx": df.ctx.value_counts().to_dict(), "by_layer": df.layer.value_counts().to_dict()})


if __name__ == "__main__":
    main()
