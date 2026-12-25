"""PROP-057 段 1: 正解を使った採点と p057-prereg の線 (R0 → 段 0 → G0 → G1 → G1_harm → G1c)。

arm: 基準 / N (λ=2) / O (近傍の上位 3 を近傍の正解 1 本 π=1) / C-mass (表に合い w<0.3 の組から N と同じ本数、seed 57、
w は N の値を流用、分子式の一致は保つ) / 記述 N-λ1・N-λ4・N+④・C-nomass。グラフは段 0 (p057_describe.py) の保存物。
層: 辺の有無 × 兄弟 (同じバッチで正解の ECFP4 Tanimoto >= 0.6 の別分子) / 主な証拠 j* の上位 3 に j* の正解 × 基準の順位。
記述: train の兄弟 (正解と fold 0-4 構造の Tanimoto 最大 >= 0.7)、MB116 のペプチド (PROP-047 の is_peptide)、自前の analog の強さ。
出力: experiments/evidence/p057-g0/{g0.json, per_molecule.parquet}
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p057_score.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p057_net as net  # noqa: E402

P = os.path.join(ROOT, "data/processed")
PG = os.path.join(P, "p057")
EV = os.path.join(ROOT, "experiments/evidence/p057-g0")
PANELS = ["jnp_t0", "jc1_t0", "jalt_t0", "jalt_t101", "jalt_t102", "e180", "mb116"]
SEED, NB = 57, 2000
E_HIGH, E_LOW = 0.23, 0.04
ATK_W = {"evid_ok": 0.5, "rank": {"1": 0.35, "2-4": 0.12, "other": 0.53}}   # 攻めの test 型の重み [仮定] (PROP §3.1)


def first_smiles(s):
    return str(s).split(",")[0]


def rank_of(lst, kmap, tk):
    for t, s in enumerate(lst[:25]):
        if kmap.get(s) in tk:
            return t + 1
    return 0


def rr(r):
    return 1.0 / r if 1 <= r <= 25 else 0.0


def cmass_edges(mids, edges, allw, masses, batch):
    """辺のある分子 i ごとに、質量差は表に合うが w < 0.3 の相手から N と同じ本数を選ぶ (seed 57)。w は N の値。"""
    low = {m: [] for m in mids}
    for (a, b), w in allw.items():
        if w < 0.3:
            low[a].append(b); low[b].append(a)
    out, short = {}, 0
    for t, m in enumerate(mids):
        nb = edges[m]
        if not nb:
            out[m] = []
            continue
        pool = sorted(low[m])
        rng = np.random.default_rng([SEED, batch, t])
        k = min(len(nb), len(pool))
        short += len(nb) - k
        pick = [pool[i] for i in rng.choice(len(pool), k, replace=False)] if k else []
        out[m] = [(j, nb[i][1], net.mass_matches(masses[m], masses[j])) for i, j in enumerate(pick)]
    return out, short


def train_max_tc(args):
    smis, = args
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = pickle.load(open(os.path.join(PG, "train_fps.pkl"), "rb"))
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out.append(max(DataStructs.BulkTanimotoSimilarity(g.GetFingerprint(m), fps)) if m is not None else np.nan)
    return out


def ensure_train_fps():
    f = os.path.join(PG, "train_fps.pkl")
    if os.path.exists(f):
        return
    from casmi.pool import train_structures
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ts = train_structures()
    fps = [g.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in ts["smiles"]) if m is not None]
    assert len(fps) > 200_000, f"train 構造の FP が少ない ({len(fps)})"
    pickle.dump(fps, open(f, "wb"))


def boot(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(df, arm):
    d = df[f"rr_{arm}"] - df["rr_base"]
    e = df["edge"]
    return {"n": int(len(df)), "mrr_base": float(df["rr_base"].mean()), "mrr_arm": float(df[f"rr_{arm}"].mean()),
            "delta": float(d.mean()), "ci": boot(d), "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum()),
            "n_edge": int(e.sum()), "sumRR_edge": float(d[e].sum()), "n_up_edge": int((d[e] > 0).sum()),
            "n_down_edge": int((d[e] < 0).sum()),
            "delta_edge": float(d[e].sum() / max(1, e.sum())),
            "top1_demoted": int(((df["rank_base"] == 1) & (df[f"rank_{arm}"] != 1)).sum()),
            "top1_promoted": int(((df["rank_base"] != 1) & (df[f"rank_{arm}"] == 1)).sum())}


def main():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from casmi.metric import rdkit_version_ok
    from casmi.evalv2 import coverage_keys, natural_table, ranks_from_candidates
    from eval_panels import baseline_sources
    from p047_analyze import is_peptide
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rep = {"R0": {}, "panels": {}}
    rows = []
    srcs, j_keys = baseline_sources()
    declared = {s.name for s in srcs}
    for name in PANELS:
        inp = pickle.load(open(os.path.join(PG, "inputs", f"{name}.pkl"), "rb"))
        tru = pickle.load(open(os.path.join(PG, "inputs", f"truth_{name}.pkl"), "rb"))
        n_short = 0
        for b, mids in enumerate(inp["batches"]):
            g = pickle.load(open(os.path.join(PG, "graphs", f"{name}_b{b}.pkl"), "rb"))
            assert g["mids"] == mids
            edges = g["edges"]
            lists = {m: inp["lists"][m] for m in mids}
            kmaps = {m: dict(zip(inp["lists"][m], inp["keys"][m])) for m in mids}
            tsm = {m: first_smiles(tru["truth_smiles"][m]) for m in mids}
            arms = {}
            arms["base"] = (lists, None)
            l0 = net.rerank_all(lists, edges, lam=0.0)[0]
            assert all(l0[m] == lists[m] for m in mids), f"R0: {name} b{b} で λ=0 が恒等でない"
            for lam, nm in ((2.0, "N"), (1.0, "N_l1"), (4.0, "N_l4")):
                arms[nm] = net.rerank_all(lists, edges, lam=lam)
            arms["N4"] = net.rerank_all(lists, edges, lam=2.0, mutual=True)
            arms["O"] = net.rerank_all(lists, edges, lam=2.0, evidence={m: [tsm[m]] for m in mids}, k=1, pis=(1.0,))
            ce, short = cmass_edges(mids, edges, g["allw"], inp["masses"], b)
            n_short += short
            arms["Cmass"] = net.rerank_all(lists, ce, lam=2.0)
            arms["Cnomass"] = net.rerank_all(lists, g["edges_nomass"], lam=2.0, check_formula=False)
            # 兄弟 (同じバッチ、正解の Tanimoto >= 0.6)
            fps = [gen.GetFingerprint(Chem.MolFromSmiles(tsm[m])) if Chem.MolFromSmiles(tsm[m]) else None for m in mids]
            sib = {}
            for t, m in enumerate(mids):
                if fps[t] is None:
                    sib[m] = -1
                    continue
                others = [f for u, f in enumerate(fps) if u != t and f is not None]
                sims = DataStructs.BulkTanimotoSimilarity(fps[t], others)
                sib[m] = int(sum(s >= 0.6 for s in sims))
            dN = arms["N"][1]["mol"]
            for m in mids:
                tk = tru["truth"][m]
                cov = bool(tru["covered"][m])
                row = {"panel": name, "batch": b, "mid": m, "edge": bool(edges[m]), "deg": len(edges[m]),
                       "covered": cov, "sib": sib[m], "truth_smiles": tsm[m]}
                for a, (lst, _) in arms.items():
                    assert sorted(lst[m]) == sorted(lists[m]), f"R0: {name} {a} で list の集合が変わった"
                    r = rank_of(lst[m], kmaps[m], tk)
                    row[f"rank_{a}"] = r
                    row[f"rr_{a}"] = rr(r) * cov
                js = dN[m].get("jstar")
                row["jstar"] = js
                row["evid_ok"] = (js is not None and any(kmaps[js].get(s) in tru["truth"][js] for s in lists[js][:3]))
                row["sib_edge"] = bool(edges[m]) and any(
                    DataStructs.TanimotoSimilarity(fps[mids.index(m)], fps[mids.index(j)]) >= 0.6
                    for j, _, _ in edges[m] if fps[mids.index(m)] is not None and fps[mids.index(j)] is not None)
                row["mutual_reverted"] = bool(arms["N4"][1]["mol"][m].get("mutual_reverted", False))
                rows.append(row)
        rep["panels"].setdefault(name, {})["cmass_short_partners"] = n_short

    pm = pd.DataFrame(rows)
    # 記述: train の兄弟・ペプチド・analog
    ensure_train_fps()
    sm = sorted(set(pm["truth_smiles"]))
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    chunks = [sm[i::nw * 2] for i in range(nw * 2)]
    with ProcessPoolExecutor(nw) as ex:
        res = list(ex.map(train_max_tc, [(c,) for c in chunks]))
    tc = {s: v for c, r in zip(chunks, res) for s, v in zip(c, r)}
    pm["train_tc"] = pm["truth_smiles"].map(tc)
    pm["train_sib"] = pm["train_tc"] >= 0.7
    mbm = pm["panel"] == "mb116"
    pep = {s: bool(is_peptide(Chem.MolFromSmiles(s))) for s in set(pm.loc[mbm, "truth_smiles"])}
    pm["peptide"] = [pep.get(s) if b else None for s, b in zip(pm["truth_smiles"], mbm)]
    fa = pd.read_parquet(os.path.join(P, "p020/f100/features_molecule.parquet"), columns=["qid", "ana_tmax"])
    ana = fa.groupby("qid")["ana_tmax"].max()
    pm["ana_tmax"] = pm["mid"].map(ana)

    # R0
    for name in ("jnp_t0", "jalt_t0", "jalt_t101", "jalt_t102", "jc1_t0"):
        inp = pickle.load(open(os.path.join(PG, "inputs", f"{name}.pkl"), "rb"))
        tag, pset = inp["tag"], inp["set"]
        qdir = {"t0": "p002", "t101": "p005_rs101", "t102": "p005_rs102"}[tag]
        q = pd.read_parquet(os.path.join(P, qdir, "queries.parquet")).set_index("qid")
        c = pd.read_parquet(os.path.join(P, f"p020/cands/F100/{tag}/cands_bag.parquet"))
        cover = coverage_keys(srcs, j_keys, pset)[0]
        ref = natural_table(q, ranks_from_candidates(c, q, pset, cover, declared), cover, pset)["rr"]
        mine = pm[pm["panel"] == name].set_index("mid")["rr_base"].reindex(ref.index)
        rep["R0"][f"natural_mrr_{name}"] = {"evalv2": float(ref.mean()), "mine": float(mine.mean()),
                                           "max_abs_diff": float((ref - mine).abs().max())}
        assert (ref - mine).abs().max() < 1e-12, f"R0: {name} の基準の自然被覆 MRR が evalv2 と一致しない"
    for name in PANELS:
        x = pm[pm["panel"] == name]
        assert (x["rank_N_l1"] >= 0).all()
    rep["R0"]["identity_lambda0"] = True   # 各バッチで assert 済み (λ=0 の並べ替え = 基準)
    meta = json.load(open(os.path.join(PG, "inputs/meta.json")))
    rep["R0"]["replay_identity"] = {k: meta[k]["replay_identity_vs_p042"] for k in ("e180", "mb116")}
    rep["R0"]["forced_removed_rows"] = {k: meta[k].get("n_forced_rows_removed") for k in meta if "jalt" in k or "jnp" in k}

    # panel ごとの集計
    arms = ["N", "O", "Cmass", "N_l1", "N_l4", "N4", "Cnomass"]
    for name in PANELS:
        x = pm[pm["panel"] == name]
        pr = rep["panels"][name]
        pr.update({a: summ(x, a) for a in arms})
        pr["moved_N"] = int((x["rank_N"] != x["rank_base"]).sum())
        lay = {}
        for e in (True, False):
            for s in (True, False):
                y = x[(x["edge"] == e) & ((x["sib"] > 0) == s)]
                d = y["rr_N"] - y["rr_base"]
                lay[f"edge={e}_sib={s}"] = {"n": int(len(y)), "sumRR": float(d.sum()), "up": int((d > 0).sum()), "down": int((d < 0).sum())}
        pr["layers_edge_sib"] = lay
        lb = {}
        xe = x[x["edge"]]
        for ok in (True, False):
            for rk, msk in (("1", xe["rank_base"] == 1), ("2-4", xe["rank_base"].between(2, 4)),
                            ("other", ~xe["rank_base"].between(1, 4))):
                y = xe[(xe["evid_ok"] == ok) & msk]
                d = y["rr_N"] - y["rr_base"]
                lb[f"evid_ok={ok}_rank={rk}"] = {"n": int(len(y)), "sumRR": float(d.sum()), "mean": float(d.mean()) if len(y) else 0.0}
        pr["layers_evid_rank"] = lb
        proj = 0.0
        for ok in (True, False):
            for rk in ("1", "2-4", "other"):
                c = lb[f"evid_ok={ok}_rank={rk}"]
                w = (ATK_W["evid_ok"] if ok else 1 - ATK_W["evid_ok"]) * ATK_W["rank"][rk]
                proj += w * c["mean"]
        pr["delta_edge_atk_weighted"] = proj
        ys, yn = x[x["edge"] & x["sib_edge"]], x[x["edge"] & ~x["sib_edge"]]
        ds = float((ys["rr_N"] - ys["rr_base"]).mean()) if len(ys) else float("nan")
        dn = float((yn["rr_N"] - yn["rr_base"]).mean()) if len(yn) else float("nan")
        pr["sib_edge"] = {"n_sib_edge": int(len(ys)), "n_nonsib_edge": int(len(yn)), "delta_sib": ds, "delta_nonsib": dn,
                          "edge_precision": float(len(ys) / max(1, len(ys) + len(yn))),
                          "p_star": float(-dn / (ds - dn)) if np.isfinite(ds) and np.isfinite(dn) and ds != dn else float("nan")}
        de = pr["N"]["delta_edge"]
        pr["proj"] = {"high": de * E_HIGH, "low": de * E_LOW, "e_LB": (0.003 / de) if de > 0 else float("inf")}
        pr["train_sib_layers"] = {str(k): {"n": int(len(y)), "sumRR_N": float((y["rr_N"] - y["rr_base"]).sum())}
                                  for k, y in x[x["edge"]].groupby("train_sib")}
        pr["mutual_reverted_N4"] = int(x["mutual_reverted"].sum())
        if name == "mb116":
            pr["peptide"] = {str(k): summ(y, "N") for k, y in x.groupby("peptide")}
        if name == "jnp_t0":
            xe2 = x[x["edge"]].copy()
            xe2["ana_q"] = pd.qcut(xe2["ana_tmax"].rank(method="first"), 3, labels=["low", "mid", "high"])
            pr["analog_tertiles"] = {str(k): {"n": int(len(y)), "sumRR_N": float((y["rr_N"] - y["rr_base"]).sum())}
                                     for k, y in xe2.groupby("ana_q", observed=True)}
    # J-alt 3 抽出の平均 (記述)
    ja = [rep["panels"][f"jalt_{t}"]["N"]["delta"] for t in ("t0", "t101", "t102")]
    rep["jalt_mean_delta_N"] = float(np.mean(ja))

    # 線 (p057-prereg)
    jn, e1, mb = rep["panels"]["jnp_t0"], rep["panels"]["e180"], rep["panels"]["mb116"]
    ne = jn["N"]["n_edge"]
    harm3 = 0
    for nm in ("jnp_t0", "e180", "mb116"):
        c = rep["panels"][nm]["layers_edge_sib"]["edge=True_sib=False"]
        harm3 += c["down"] - c["up"]
    moved = sum(int((pm[pm["panel"] == nm]["rank_N"] != pm[pm["panel"] == nm]["rank_base"]).sum()) for nm in ("jnp_t0", "e180", "mb116"))
    lines = {
        "G0": {"sumRR_O": jn["O"]["sumRR_edge"], "line": 0.026 * ne, "pass": jn["O"]["sumRR_edge"] >= 0.026 * ne},
        "G1": {"sumRR_N": jn["N"]["sumRR_edge"], "line": 0.013 * ne, "up": jn["N"]["n_up_edge"], "down": jn["N"]["n_down_edge"],
               "pass": jn["N"]["sumRR_edge"] >= 0.013 * ne and jn["N"]["n_up_edge"] > jn["N"]["n_down_edge"]},
        "G1_harm": {"i_e180_down_le_up": [e1["N"]["n_down_edge"], e1["N"]["n_up_edge"]],
                    "ii_mb116_demoted_le_promoted": [mb["N"]["top1_demoted"], mb["N"]["top1_promoted"]],
                    "iii_edge_nonsib_down_minus_up": harm3,
                    "pass": e1["N"]["n_down_edge"] <= e1["N"]["n_up_edge"] and mb["N"]["top1_demoted"] <= mb["N"]["top1_promoted"] and harm3 <= 1},
        "G1c": {"sumRR_N_minus_Cmass": jn["N"]["sumRR_edge"] - jn["Cmass"]["sumRR_edge"],
                "pass": jn["N"]["sumRR_edge"] - jn["Cmass"]["sumRR_edge"] > 0},
        "unmeasurable": {"moved": moved, "close": moved < 8}}
    order = ["G0", "G1", "G1_harm", "G1c"]
    verdict, closed_at = "pass", None
    if lines["unmeasurable"]["close"]:
        verdict, closed_at = "closed", "unmeasurable"
    else:
        for k in order:
            if not lines[k]["pass"]:
                verdict, closed_at = "closed", k
                break
    rep["lines"] = lines
    rep["verdict"] = {"result": verdict, "closed_at": closed_at}
    pm.drop(columns=["truth_smiles"]).to_parquet(os.path.join(EV, "per_molecule.parquet"), index=False)
    json.dump(rep, open(os.path.join(EV, "g0.json"), "w"), ensure_ascii=False, indent=1, default=lambda o: o if not isinstance(o, (np.bool_, np.integer, np.floating)) else o.item())
    print(json.dumps({"lines": lines, "verdict": rep["verdict"]}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
