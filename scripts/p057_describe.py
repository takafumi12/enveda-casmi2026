"""PROP-057 段 0: 入力の記述 (正解を読まない)。p057-prereg の線の「段 0 上限」と、離散の通過確率・P(採用) の SE を出す。

panel × バッチごとにグラフ (主 = 表あり、C-nomass = 表なし) を作り、N (λ = 2)・λ = 1 / 4・N+④ で並べ替えて、
辺の数・辺の率・修飾の内訳・1 位の変化数・分子式も替わる割合・正解なしの上限 U を数える。truth_<panel>.pkl は読まない。
グラフは data/processed/p057/graphs/ に保存して段 1 (p057_score.py) で使い回す。
出力: experiments/evidence/p057-describe/{describe.json, per_molecule.parquet}
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p057_describe.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p057_net as net  # noqa: E402

P = os.path.join(ROOT, "data/processed/p057")
EV = os.path.join(ROOT, "experiments/evidence/p057-describe")
PANELS = ["jnp_t0", "jc1_t0", "jalt_t0", "jalt_t101", "jalt_t102", "e180", "mb116", "visible"]
E_HIGH, E_LOW = 0.23, 0.04
U_LINE = 0.006


def graph_job(args):
    name, b, mids = args
    inp = pickle.load(open(os.path.join(P, "inputs", f"{name}.pkl"), "rb"))
    sp = {m: inp["spectra"][m] for m in mids}
    ms = {m: inp["masses"][m] for m in mids}
    edges, info, allw = net.build_graph(mids, sp, ms, keep_all_w=True)
    e_nm, info_nm = net.build_graph(mids, sp, ms, table=False)
    out = {"mids": mids, "edges": edges, "info": info, "allw": allw, "edges_nomass": e_nm, "info_nomass": info_nm}
    pickle.dump(out, open(os.path.join(P, "graphs", f"{name}_b{b}.pkl"), "wb"))
    return name, b


def formula_of(s):
    return net.cand_info(s)[1]


def main():
    os.makedirs(EV, exist_ok=True)
    os.makedirs(os.path.join(P, "graphs"), exist_ok=True)
    jobs = []
    inps = {}
    for name in PANELS:
        inp = pickle.load(open(os.path.join(P, "inputs", f"{name}.pkl"), "rb"))
        inps[name] = inp
        for b, mids in enumerate(inp["batches"]):
            jobs.append((name, b, mids))
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    with ProcessPoolExecutor(min(nw, len(jobs))) as ex:
        for name, b in ex.map(graph_job, jobs):
            print("graph", name, b, flush=True)

    rep, rows = {"params": {k: getattr(net, k) for k in ["W_MIN", "MIN_MATCH", "K_MAX", "FRAG_TOL", "MASS_TOL_DA",
                                                        "MASS_TOL_PPM", "ISO_MIN", "TOPK_EVID", "LAM", "PREC_CUT"]},
                 "panels": {}}, []
    for name in PANELS:
        inp = inps[name]
        pr = {"batches": []}
        for b, mids in enumerate(inp["batches"]):
            g = pickle.load(open(os.path.join(P, "graphs", f"{name}_b{b}.pkl"), "rb"))
            edges = g["edges"]
            mods = Counter(net.MODS[m][0] for v in edges.values() for _, _, mt in v for m, s in mt if s > 0)
            deg = Counter(len(v) for v in edges.values())
            bi = {"batch": b, "info": g["info"], "info_nomass": g["info_nomass"],
                  "e_rate": g["info"]["n_mol_with_edge"] / max(1, len(mids)),
                  "e_rate_nomass": g["info_nomass"]["n_mol_with_edge"] / max(1, len(mids)),
                  "mods_edges_half": dict(mods.most_common()), "degree": {str(k): v for k, v in sorted(deg.items())}}
            if inp["lists"]:
                lists = {m: inp["lists"][m] for m in mids}
                res = {}
                for lam in (1.0, 2.0, 4.0):
                    new, dg = net.rerank_all(lists, edges, lam=lam)
                    res[lam] = (new, dg)
                new4, dg4 = net.rerank_all(lists, edges, lam=2.0, mutual=True)
                newnm, _ = net.rerank_all(lists, g["edges_nomass"], lam=2.0, check_formula=False)
                new, dg = res[2.0]
                n_edge = sum(1 for m in mids if edges[m])
                top1 = [m for m in mids if dg["mol"][m]["top1_changed"]]
                fchg = sum(1 for m in top1 if formula_of(new[m][0]) != formula_of(lists[m][0]))
                moved = [m for m in mids if new[m] != lists[m]]
                U = {m: net.gain_upper(lists[m], new[m]) for m in mids if edges[m]}
                bi.update({"n_edge": n_edge, "n_S_any": sum(1 for m in mids if dg["mol"][m]["S_any"]),
                           "n_moved": len(moved), "n_top1_changed": {str(l): sum(1 for m in mids if res[l][1]["mol"][m]["top1_changed"]) for l in res},
                           "n_top1_formula_changed": fchg, "n_mutual_reverted_N4": dg4["n_mutual_reverted"],
                           "n_top1_changed_nomass": sum(1 for m in mids if newnm[m][:1] != lists[m][:1]),
                           "U_sum": float(sum(U.values()))})
                for m in mids:
                    rows.append({"panel": name, "batch": b, "mid": m, "edge": bool(edges[m]), "deg": len(edges[m]),
                                 "S_any": dg["mol"][m]["S_any"], "top1_changed": dg["mol"][m]["top1_changed"],
                                 "moved": new[m] != lists[m], "U": U.get(m, 0.0),
                                 "L": net.loss_upper(lists[m], new[m]) if edges[m] else 0.0, "list_len": len(lists[m])})
            pr["batches"].append(bi)
        if inp["lists"]:
            bs = pr["batches"]
            n = sum(len(m) for m in inp["batches"])
            ne = sum(x["n_edge"] for x in bs)
            pr["total"] = {"n_mol": n, "n_edge": ne, "e_rate": ne / n, "n_moved": sum(x["n_moved"] for x in bs),
                           "n_top1_changed": {l: sum(x["n_top1_changed"][l] for x in bs) for l in ("1.0", "2.0", "4.0")},
                           "n_top1_formula_changed": sum(x["n_top1_formula_changed"] for x in bs),
                           "n_mutual_reverted_N4": sum(x["n_mutual_reverted_N4"] for x in bs),
                           "U_sum": sum(x["U_sum"] for x in bs)}
        rep["panels"][name] = pr
        print(name, json.dumps(pr.get("total", [x["e_rate"] for x in pr["batches"]]), ensure_ascii=False), flush=True)

    # 段 0 の上限 (J-np) と判断
    t = rep["panels"]["jnp_t0"]["total"]
    U = t["U_sum"] / max(1, t["n_edge"]) * E_HIGH
    rep["stage0"] = {"n_edge_jnp": t["n_edge"], "U_sum_jnp": t["U_sum"], "U_proj_high": U, "line": U_LINE,
                     "pass": bool(U >= U_LINE), "G0_line_sumRR": 0.026 * t["n_edge"], "G1_line_sumRR": 0.013 * t["n_edge"]}

    # 離散の通過確率 (G1) と LB の paired SE (正解なし、仮定つき)
    pm = pd.DataFrame(rows)
    jn = pm[(pm["panel"] == "jnp_t0") & pm["edge"] & pm["moved"]]
    u_mv, l_mv = jn["U"].to_numpy(), jn["L"].to_numpy()
    n_ch = int(pm[(pm["panel"] == "jnp_t0") & pm["top1_changed"]].shape[0])
    n_edge = t["n_edge"]
    rng = np.random.default_rng(57)
    grid = []
    for q in (0.05, 0.1, 0.2, 0.3):
        for h in (0.05, 0.1, 0.2, 0.3):
            ok = 0
            for _ in range(10000):
                r = rng.random(len(u_mv))
                up, dn = r < q, (r >= q) & (r < q + h)
                s_ = float(u_mv[up].sum() - l_mv[dn].sum())
                ok += (s_ >= 0.013 * n_edge) and (up.sum() > dn.sum())
            grid.append({"q": q, "h": h, "pass_G1": ok / 10000})
    f_ch = n_ch / max(1, n_edge)
    f_mv = len(u_mv) / max(1, n_edge)
    se = {}
    for nm, e in (("high", E_HIGH), ("low", E_LOW)):
        var = f_ch * e * 0.25 + f_mv * e * float(np.mean(np.r_[u_mv, l_mv] ** 2)) * 0.2   # 1 位の変化 |d| ≈ 0.5、動いた分子は 2 割で U/L 程度 [仮定]
        se[nm] = {"f_top1_change_test": f_ch * e, "paired_se_n400": float(np.sqrt(var / 400)),
                  "paired_se_n100": float(np.sqrt(var / 100))}
    rep["pass_prob_G1"] = {"n_top1_changed_jnp": n_ch, "n_moved_edge_jnp": int(len(u_mv)),
                           "U_moved_sum": float(u_mv.sum()), "L_moved_sum": float(l_mv.sum()),
                           "model": "順が動いた辺のある分子ごとに 確率 q で正解が最も上がった候補 (得 = U_i)、確率 h で正解が最も下がった候補 "
                                    "(損 = L_i)、それ以外 0。q = h は情報なし",
                           "grid": grid}
    rep["lb_paired_se"] = se
    pm.to_parquet(os.path.join(EV, "per_molecule.parquet"), index=False)
    json.dump(rep, open(os.path.join(EV, "describe.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print("STAGE0", json.dumps(rep["stage0"]), flush=True)


if __name__ == "__main__":
    main()
