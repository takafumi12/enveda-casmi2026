#!/usr/bin/env python3
"""PROP-053 tuning (T1-T5、J を開く前): train の query (fold 0-4) の A' OOF の logits で、FP 単独の MRR@25 を重みの族ごとに出し X を 1 本に決める。

採点 (R-a と同じ物差し): 候補 = p008/own/cand.parquet (pool_v1 ±10 ppm、正解は必ず入る)、点 = Σ_j w_j ll_j。
  ll_j(c) = f_c·r_j + (候補によらない定数) なので、点の順位は f_c·(Σ_j w_j r_j) と同じ。順位 = 1 + (正解の最大より点が上の候補数) (method='min' と同じ楽観)
  r_j = 分子の OOF の half (自 group と逆) の行。S_τ が全行なら保存済みの行 (data/processed/p008/own/logits_h{0,1}.npy) を使い、
  S_τ が全行でない分子は merged の 1 本を S_τ から作り直す (p053_common.pair_logits_sub、single は全行、fp16 に丸める = 保存と同じ)
段:
  T1 fold 0-3 の 2 本以上の分子で係数: WR1 の 25 格子・WR2 の γ 3 つは S_τ の merged で採点して最大を取る。
     WL は fold 0-3 の 95% で学習 (目的 = softmax CE、merged は全行のまま)、L2 ∈ {1e-3,1e-2,1e-1} × 温度 ∈ {30,100,300} は残り 5% の MRR@25 (S_τ の形) で選ぶ
  T2 fold 4 の 2 本以上の分子で W0・WA・WR1*・WR2*・WL* (全部 S_τ の形)。paired CI = 分子の復元抽出 2,000 回 seed 53
  T3 (i) L4 の X − W0 の CI 上端 >= 0、(ii) timsTOF の分子で X − WA の点 >= 0 を満たす族で点が最大。WL と最良の規則の差の CI が 0 を含めば規則
  T4 X − WA の CI 下端 <= 0、または (i)(ii) を満たす族が無い → 閉じる
  T5 J-alt の forecast を書き直す
出力: data/processed/p053/X.json (X の族・係数・φ の標準化)・experiments/evidence/p053-tune/{tune.json, fold4_per_molecule.parquet}
  CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_gpu/bin/python scripts/p053_tune.py
"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from casmi.oof import oof_half  # noqa: E402
from p053_common import (PHI_NAMES, TAU, layer, mol_phi, norm_w, pair_logits_sub, raw_weights, stau)  # noqa: E402

P = os.path.join(ROOT, "data/processed")
OUT = os.path.join(P, "p053")
EV = os.path.join(ROOT, "experiments/evidence/p053-tune")
FPD = os.path.join(P, "p008/fpnet")
SEED, NB = 53, 2000
LGRID = [0.0, 0.1, 0.25, 0.5, 1.0]
GGRID = [0.5, 1.0, 2.0]
L2GRID = [1e-3, 1e-2, 1e-1]
TGRID = [30.0, 100.0, 300.0]   # softmax の温度 (点 f·z の分子内の SD の中央値 ~400 に対して。T = 1 は最大マージンだけを見る)
COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev",
        "ionization_mode"]
G = {}


def ci(d):
    d = np.asarray(d, float)
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(d):
    d = np.asarray(d, float)
    return {"n": int(len(d)), "mean": float(d.mean()), "ci": ci(d), "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum())}


def bits_of(qid):
    return np.unpackbits(G["fpm"][G["cand"][qid][0]], axis=1)[:, :6930].astype(np.float32)


def a_stored(qid):
    """保存済みの行 (S_τ = 全行) での A[c, j] = f_c·r_j (float64)。"""
    pos, h = G["mol"][qid]
    R = G["Lh"][h][pos].astype(np.float32)
    assert np.isfinite(R).all(), qid
    return (bits_of(qid).astype(np.float64) @ R.T.astype(np.float64))


def a_from_rows(qid, R):
    return bits_of(qid).astype(np.float64) @ R.T.astype(np.float64)


def rank_of(A, w, truth):
    s = A @ w
    return 1 + int((s > s[truth].max()).sum())


def rr_of(rk):
    rk = np.asarray(rk, float)
    return np.where(rk <= 25, 1.0 / rk, 0.0)


class Patterns:
    """S_τ の形ごとの A (S_τ が全行の分子は保存済みの A_all を返す)。作り直した行はキャッシュする。"""

    def __init__(self, nets, dev, raw):
        self.nets, self.dev, self.raw = nets, dev, raw
        self.cache = {}
        self.n_recomputed = 0

    def get(self, qids, keeps):
        out, todo = {}, {}
        for q in qids:
            k = keeps[q]
            if k.all():
                out[q] = G["A_all"][q]
                continue
            key = (q, k.tobytes())
            if key in self.cache:
                out[q] = self.cache[key]
            else:
                todo[q] = k
        for h in (0, 1):
            qs_ = [q for q in todo if G["mol"][q][1] == h]
            for i in range(0, len(qs_), 1500):
                part = qs_[i:i + 1500]
                groups = [self.raw.loc[G["rows"][q]] for q in part]
                R = pair_logits_sub(groups, [todo[q] for q in part], self.nets[h], self.dev).astype(np.float16)
                o = 0
                for q, g in zip(part, groups):
                    Rq = R[o:o + len(g)].astype(np.float32)
                    o += len(g)
                    A = a_from_rows(q, Rq)
                    self.cache[(q, todo[q].tobytes())] = A
                    out[q] = A
                    self.n_recomputed += 1
        return out


def fam_w(q, fam, prm, std=None):
    g = G["g"][q]
    wr = raw_weights(g, fam, prm, std)
    return norm_w(wr), stau(g, wr)


def eval_fam(qids, fam, prm, pats, std=None):
    W, K = {}, {}
    for q in qids:
        W[q], K[q] = fam_w(q, fam, prm, std)
    A = pats.get(qids, K)
    rk = np.array([rank_of(A[q], W[q], G["truth"][q]) for q in qids])
    return rr_of(rk), rk, K


def fit_wl(qids, l2, std, temp):
    """θ を softmax CE (点 ÷ 温度) で学習 (merged は全行 = 保存済みの A_all)。"""
    import torch

    Phi, Aflat, ci_, sj, cm, ct, sm = [], [], [], [], [], [], []
    nc = ns = 0
    for mi, q in enumerate(qids):
        A = G["A_all"][q]
        ph = mol_phi(G["g"][q])
        ph[:, :6] = (ph[:, :6] - std["mu"]) / std["sd"]
        Phi.append(ph)
        c, j = np.meshgrid(np.arange(A.shape[0]), np.arange(A.shape[1]), indexing="ij")
        Aflat.append(A.ravel())
        ci_.append(c.ravel() + nc)
        sj.append(j.ravel() + ns)
        cm.append(np.full(A.shape[0], mi))
        t = np.zeros(A.shape[0], bool)
        t[G["truth"][q]] = True
        ct.append(t)
        sm.append(np.full(A.shape[1], mi))
        nc += A.shape[0]
        ns += A.shape[1]
    T = lambda x, dt=torch.float64: torch.as_tensor(np.concatenate(x), dtype=dt)
    Phi_t, A_t = T(Phi), T(Aflat)
    ci_t, sj_t, cm_t, sm_t = T(ci_, torch.long), T(sj, torch.long), T(cm, torch.long), T(sm, torch.long)
    ct_t = T(ct, torch.bool)
    nm = len(qids)
    theta = torch.zeros(len(PHI_NAMES), dtype=torch.float64, requires_grad=True)

    def seg_lse(x, seg, n):
        mx = torch.full((n,), -np.inf, dtype=x.dtype).scatter_reduce(0, seg, x, "amax", include_self=True).detach()
        return torch.log(torch.zeros(n, dtype=x.dtype).scatter_add(0, seg, torch.exp(x - mx[seg]))) + mx

    def loss_fn():
        e = Phi_t @ theta
        w = torch.exp(e - seg_lse(e, sm_t, nm)[sm_t])
        s = torch.zeros(nc, dtype=torch.float64).scatter_add(0, ci_t, A_t * w[sj_t]) / temp
        lall = seg_lse(s, cm_t, nm)
        st = torch.where(ct_t, s, torch.full_like(s, -np.inf))
        ltru = seg_lse(st, cm_t, nm)
        return (lall - ltru).mean() + l2 * (theta ** 2).sum()

    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lo = loss_fn()
        lo.backward()
        return lo

    l0 = float(loss_fn())
    opt.step(closure)
    return theta.detach().numpy().tolist(), {"loss0": l0, "loss": float(loss_fn())}


def work_a(q):
    return q, a_stored(q)


def main():
    import torch

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from casmi.channels.pubfp import load_pair

    nets = {h: load_pair(f"{FPD}/fp_single_h{h}.pt", f"{FPD}/fp_merged_h{h}.pt", dev) for h in (0, 1)}
    q = pd.read_parquet(os.path.join(P, "p002/queries.parquet"))
    qs = pd.read_parquet(os.path.join(P, "p002/query_spectra.parquet")).reset_index(drop=True)
    qs["qs_pos"] = np.arange(len(qs))
    ph = pd.read_parquet(os.path.join(OUT, "phi.parquet"))
    tq = q[q["set"] == "train"].set_index("qid")
    s = qs[qs["qid"].isin(tq.index)].merge(ph, on="row", how="left", validate="many_to_one")
    assert s["adduct"].notna().all()
    multi = [k for k, n in s.groupby("qid").size().items() if n >= 2]
    ctab = pd.read_parquet(os.path.join(P, "p008/own/cand.parquet"), columns=["qid", "is_truth"])
    has_t = ctab.groupby("qid")["is_truth"].any()
    no_truth = [k for k in multi if not bool(has_t.get(k, False))]   # 候補に正解が無い分子は全 arm で rr 0 → 差に効かないので外す (件数を記録)
    assert len(no_truth) <= 0.005 * len(multi), f"正解の無い分子が多い {len(no_truth)}"
    multi = [k for k in multi if k not in set(no_truth)]
    s = s[s["qid"].isin(multi)]
    G["g"] = {k: v.reset_index(drop=True) for k, v in s.groupby("qid", sort=False)}
    hq = {k: int(1 - oof_half(int(tq.loc[k, "group_id"]))) for k in multi}
    G["mol"] = {k: (G["g"][k]["qs_pos"].to_numpy(), hq[k]) for k in multi}
    G["rows"] = {k: G["g"][k]["row"].to_numpy() for k in multi}
    G["Lh"] = [np.load(os.path.join(P, f"p008/own/logits_h{h}.npy"), mmap_mode="r") for h in (0, 1)]
    G["fpm"] = np.load(os.path.join(P, "p008/p1/pool_v1_fp6930.npy"))
    cand = pd.read_parquet(os.path.join(P, "p008/own/cand.parquet"), columns=["qid", "pidx", "is_truth"])
    cand = cand[cand["qid"].isin(multi)]
    G["cand"] = {k: (v["pidx"].to_numpy(), v["is_truth"].to_numpy()) for k, v in cand.groupby("qid", sort=False)}
    G["truth"] = {k: np.flatnonzero(v[1]) for k, v in G["cand"].items()}
    assert all(len(G["truth"][k]) > 0 for k in multi), "正解の無い分子"
    fold = tq.loc[multi, "fold"].astype(int)
    f03 = [k for k in multi if fold[k] <= 3]
    f4 = [k for k in multi if fold[k] == 4]
    print(f"分子 2 本以上: fold0-3 {len(f03):,} / fold4 {len(f4):,} {time.time() - t0:.0f}s", flush=True)
    with get_context("fork").Pool(int(os.environ.get("CASMI_MAX_WORKERS", 8))) as p:
        G["A_all"] = dict(p.imap_unordered(work_a, multi, chunksize=32))
    print(f"A_all {time.time() - t0:.0f}s", flush=True)
    rep = {"n_multi": {"f03": len(f03), "f4": len(f4)}, "excluded_no_truth": len(no_truth), "tau": TAU}
    # R0: W0 (保存済みの行の平均) の正解順位が特徴表の fp_ll_mean_rk と一致
    fb = pd.read_parquet(os.path.join(P, "p008/own/features_molecule.parquet"), columns=["qid", "is_truth", "fp_ll_mean_rk"])
    fb = fb[fb["is_truth"] & fb["qid"].isin(multi)].groupby("qid")["fp_ll_mean_rk"].min()
    rk0 = pd.Series({k: rank_of(G["A_all"][k], np.full(len(G["g"][k]), 1 / len(G["g"][k])), G["truth"][k]) for k in multi})
    rr_a, rr_b = rr_of(rk0[multi]), rr_of(fb.reindex(multi))
    rep["R0_w0_vs_features"] = {"rank_exact_frac": float((rk0[multi].to_numpy() == fb.reindex(multi).to_numpy()).mean()),
                                "rr_diff_frac": float((rr_a != rr_b).mean()), "rr_diff_max": float(np.abs(rr_a - rr_b).max())}
    print("R0", rep["R0_w0_vs_features"], flush=True)
    assert rep["R0_w0_vs_features"]["rr_diff_frac"] <= 0.02, "R0: W0 が特徴表の順位と合わない"
    # 生の spectrum (S_τ の merged を作り直す分子用)
    allrows = np.unique(np.concatenate(list(G["rows"].values())))
    raw = pq.read_table(os.path.join(ROOT, "data/raw/train.parquet"), columns=COLS).take(allrows).to_pandas()
    raw.index = allrows
    pats = Patterns(nets, dev, raw)
    # R0: pair_logits_sub (keep 全部) = 保存済みの行 (300 分子)
    chk = f4[:300]
    for h in (0, 1):
        part = [k for k in chk if G["mol"][k][1] == h]
        groups = [raw.loc[G["rows"][k]] for k in part]
        R = pair_logits_sub(groups, [np.ones(len(g), bool) for g in groups], nets[h], dev).astype(np.float16)
        Rs = np.concatenate([G["Lh"][h][G["mol"][k][0]] for k in part])
        rep.setdefault("R0_pairsub_vs_stored", {})[f"h{h}"] = {
            "exact_frac": float((R.view(np.uint16) == Rs.view(np.uint16)).mean()),
            "max_abs": float(np.abs(R.astype(np.float32) - Rs.astype(np.float32)).max())}
    print("R0 pairsub", rep["R0_pairsub_vs_stored"], flush=True)
    # 標準化 (fold 0-3 の行)
    P03 = np.concatenate([mol_phi(G["g"][k]) for k in f03])
    std = {"mu": P03[:, :6].mean(0), "sd": P03[:, :6].std(0) + 1e-9}
    # ---- T1 -------------------------------------------------------------------------------------------------
    t1 = {"WR1": {}, "WR2": {}, "WL": {}}
    for a in LGRID:
        for b in LGRID:
            rr, _, _ = eval_fam(f03, "WR1", {"l_nak": a, "l_nh4": b}, pats)
            t1["WR1"][f"{a},{b}"] = float(rr.mean())
    best1 = max(t1["WR1"], key=t1["WR1"].get)
    prm1 = {"l_nak": float(best1.split(",")[0]), "l_nh4": float(best1.split(",")[1])}
    print("T1 WR1", best1, f"{time.time() - t0:.0f}s", flush=True)
    for gm in GGRID:
        rr, _, _ = eval_fam(f03, "WR2", {"gamma": gm}, pats)
        t1["WR2"][str(gm)] = float(rr.mean())
    best2 = max(t1["WR2"], key=t1["WR2"].get)
    prm2 = {"gamma": float(best2)}
    print("T1 WR2", best2, f"{time.time() - t0:.0f}s", flush=True)
    grp = tq.loc[f03, "group_id"].astype(int)
    rng = np.random.default_rng(SEED)
    ug = np.unique(grp.to_numpy())
    hold_g = set(rng.choice(ug, int(round(0.05 * len(ug))), replace=False).tolist())
    hold = [k for k in f03 if grp[k] in hold_g]
    trn = [k for k in f03 if grp[k] not in hold_g]
    wl_cands = {}
    for l2 in L2GRID:
        for tp in TGRID:
            th, info = fit_wl(trn, l2, std, tp)
            rr, _, _ = eval_fam(hold, "WL", {"theta": th}, pats, std)
            wl_cands[f"{l2},{tp}"] = {"theta": th, "hold_mrr": float(rr.mean()), **info}
            print("T1 WL", l2, tp, wl_cands[f"{l2},{tp}"]["hold_mrr"], info, f"{time.time() - t0:.0f}s", flush=True)
    rr_h0, _, _ = eval_fam(hold, "W0", {}, pats)
    bestl = max(wl_cands, key=lambda k: wl_cands[k]["hold_mrr"])
    prmL = {"theta": wl_cands[bestl]["theta"]}
    t1["WL"] = {"n_train": len(trn), "n_hold": len(hold), "hold_mrr_W0": float(rr_h0.mean()), "cands": wl_cands, "l2_temp": bestl,
                "wl_beats_w0_on_hold": bool(wl_cands[bestl]["hold_mrr"] > rr_h0.mean())}
    rep["T1"] = {"grid": t1, "WR1": prm1, "WR2": prm2, "WL_l2_temp": bestl}
    fams = {"W0": ("W0", {}), "WA": ("WA", {}), "WR1": ("WR1", prm1), "WR2": ("WR2", prm2)}
    if t1["WL"]["wl_beats_w0_on_hold"]:
        fams["WL"] = ("WL", prmL)
    else:
        rep["T1"]["WL_dropped"] = "fold 0-3 の 5% で W0 を超えない → 族から外す (中止条件)"
    # ---- T2 -------------------------------------------------------------------------------------------------
    rr4, rk4, K4 = {}, {}, {}
    for name, (fam, prm) in fams.items():
        rr4[name], rk4[name], K4[name] = eval_fam(f4, fam, prm, pats, std)
        print("T2", name, float(rr4[name].mean()), f"{time.time() - t0:.0f}s", flush=True)
    lay = np.array([layer(G["g"][k]) for k in f4])
    tims = np.array([(G["g"][k]["instrument_type"] == "timsTOF").all() for k in f4])
    # oracle (記述): 分子ごとに最良の 1 本だけ
    orc = np.array([max(rr_of([rank_of(G["A_all"][k], np.eye(len(G["g"][k]))[j], G["truth"][k])])[0]
                        for j in range(len(G["g"][k]))) for k in f4])
    t2 = {"mrr": {n: float(v.mean()) for n, v in rr4.items()}, "oracle_best_single": float(orc.mean()),
          "n_timsTOF": int(tims.sum()), "layers_n": pd.Series(lay).value_counts().to_dict()}
    for n in fams:
        if n == "W0":
            continue
        d0, dA = rr4[n] - rr4["W0"], rr4[n] - rr4["WA"]
        t2[n] = {"vs_W0": summ(d0), "vs_WA": summ(dA), "stau_not_all": int(sum(not K4[n][k].all() for k in f4)),
                 "layers_vs_W0": {L: summ(d0[lay == L]) for L in ["L1", "L2", "L3", "L4"] if (lay == L).sum() >= 10},
                 "layers_vs_WA": {L: summ(dA[lay == L]) for L in ["L1", "L2", "L3", "L4"] if (lay == L).sum() >= 10},
                 "L2-L4_vs_WA": summ(dA[np.isin(lay, ["L2", "L3", "L4"])]),
                 "timsTOF_vs_WA": summ(dA[tims]), "timsTOF_vs_W0": summ(d0[tims]), "nontims_vs_W0": summ(d0[~tims])}
    rep["T2"] = t2
    # ---- T3・T4 ---------------------------------------------------------------------------------------------
    elig = {}
    for n in [x for x in ("WR1", "WR2", "WL") if x in fams]:
        c_i = t2[n]["layers_vs_W0"].get("L4", {"ci": [0, 0]})["ci"][1] >= 0
        c_ii = t2[n]["timsTOF_vs_WA"]["mean"] >= 0
        elig[n] = {"L4_ci_hi_ge0": bool(c_i), "timsTOF_vs_WA_ge0": bool(c_ii), "mrr": t2["mrr"][n]}
    ok = [n for n, e in elig.items() if e["L4_ci_hi_ge0"] and e["timsTOF_vs_WA_ge0"]]
    X = max(ok, key=lambda n: t2["mrr"][n]) if ok else None
    t3 = {"eligible": elig, "X_raw": X}
    if X == "WL":
        rules = [n for n in ok if n != "WL"]
        if rules:
            br = max(rules, key=lambda n: t2["mrr"][n])
            c = ci(rr4["WL"] - rr4[br])
            t3["WL_vs_best_rule"] = {"rule": br, "ci": c}
            if c[0] <= 0 <= c[1]:
                X = br
    t3["X"] = X
    if X is None:
        t3["close"] = True
        t3["reason"] = "T3 の条件 (i)(ii) を満たす族が無い"
    else:
        t3["X_vs_WA_ci_lo"] = t2[X]["vs_WA"]["ci"][0]
        t3["close"] = bool(t2[X]["vs_WA"]["ci"][0] <= 0)
        if t3["close"]:
            t3["reason"] = "X − WA の fold 4 の CI 下端 <= 0 (重み付けは A-pos を超えない)"
        t3["claim_part1_L2L4_vs_WA_ci_lo_gt0"] = bool(t2[X]["L2-L4_vs_WA"]["ci"][0] > 0)
    rep["T3T4"] = t3
    # ---- T5 -------------------------------------------------------------------------------------------------
    if X is not None and not t3["close"]:
        wa = t2["WA"]["vs_W0"]["mean"]
        ratio = 0.0047 / wa if wa > 0 else float("nan")
        ra = t2[X]["vs_W0"]["mean"] * ratio
        rep["T5"] = {"fold4_WA_vs_W0": wa, "ratio_F100_Jalt_over_fold4": ratio, "forecast_Jalt_Ra": ra,
                     "forecast_Jalt_Rb": ra * 0.40, "forecast_LB_cons": 0.002 * ra * 0.40 / 0.003,
                     "forecast_LB_attack": 0.001 * ra * 0.40 / 0.003,
                     "note": "比 = 049 の A-pos の J-alt R-a (+0.0047) ÷ fold 4 の WA − W0。X = WR1 なら L2-L4 の分は構成上 0"}
        fam, prm = fams[X]
        xj = {"family": fam, "params": prm, "tau": TAU, "phi_names": PHI_NAMES,
              "phi_std": {"mu": std["mu"].tolist(), "sd": std["sd"].tolist()}}
        os.makedirs(OUT, exist_ok=True)
        json.dump(xj, open(os.path.join(OUT, "X.json"), "w"), indent=1)
        rep["X"] = xj
    rep["patterns_recomputed_molecules"] = pats.n_recomputed
    rep["sec"] = round(time.time() - t0)
    os.makedirs(EV, exist_ok=True)
    mol = pd.DataFrame({"qid": f4, "layer": lay, "timsTOF": tims, "oracle": orc, **{f"rr_{n}": v for n, v in rr4.items()}})
    mol.to_parquet(os.path.join(EV, "fold4_per_molecule.parquet"), index=False)
    json.dump(rep, open(os.path.join(EV, "tune.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: rep.get(k) for k in ("T1", "T3T4", "T5")}, ensure_ascii=False, default=float)[:3000], flush=True)
    print("DONE p053_tune", flush=True)


if __name__ == "__main__":
    main()
