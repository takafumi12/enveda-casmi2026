"""PROP-101 gate 0 (a): engine 2 の 2 つの ranker から J-np の行を除いて学び直し、jnp_c1・jnp_c2 の記憶の大きさと、
部品の Δ (093・098) が記憶でどれだけ動くか (DiD) を数える。

  rows  : ranker の学習行の腕 (ident・nojnp・ctrl1-4) を data/processed/p101/rows/ に書く
          ranker (b) = megayak sim_rank_rows_nofp.npz (Q == 0 = 'np' の 500 group を除く)
          ranker (a) = prvsiyan rank_train.npz (G < 250 = make_ranker3 の dataset A = 250 common NPs を c1・c2 とも除く)
  e2    : p093_diag の comp (jnp_c1 / jnp_c2) で engine 2 を CPU で回し、ranker に入る特徴を保存 (p101_runner.py)
          mode base = パッチ無効 / live = p093 のパッチ / cosw = p098 の腕 (p093 + 重み cosine) / orig = 無改変の eng_runner.py (E.main、identity 用)
  fit   : 腕ごとに ranker を 1 回学び (行数を assert、n_iter_ を記録)、全 comp・mode の特徴に当てて list を出す (eng_runner と同じ混ぜ・dedup)
          kfold の腕は p101_rowcheck.py の対応表 (group ↔ 分子) から作る
  score : 腕ごとの RR (上位 25、casmi.metric の key) → 水準の差 M・部品の Δ・DiD・床・identity
usage:
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p101_e2.py --stage rows
  scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p101_e2.py --stage e2 --name jnp_c1 --mode base
  scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p101_e2.py --stage fit
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p101_e2.py --stage score
出力: data/processed/p101/ (git 外)・experiments/evidence/p101-g0/
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
OUT = os.path.join(DATA, "processed/p101")
ROWS = os.path.join(OUT, "rows")
P093 = os.path.join(DATA, "processed/p093/diag")
P098 = os.path.join(DATA, "processed/p098/g0")
EV = os.path.join(ROOT, "experiments/evidence/p101-g0")
ASSETS = os.path.join(DATA, "processed/kaggle_assets/casmi26-p026-b420-assets")
OURS_NPZ = os.path.join(ASSETS, "casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz")
PV_NPZ = os.path.join(ASSETS, "casmi26-ranker-features/rank_train.npz")
NAMES = ("jnp_c1", "jnp_c2")
RUNS = (("jnp_c1", "base"), ("jnp_c2", "base"), ("jnp_c1", "live"), ("jnp_c1", "cosw"))
N_A = 250   # make_ranker3: G = concat(A1, A2, B1 + nA, B2 + nA)、nA = 250
N_CTRL = 4
KFOLD = 5
# 腕: (pv (a) の行, pv の seed, ours (b) の行, ours の seed)。seed 腕は全行・別 seed (床、レビュー R2)
PV_SEEDS0, OURS_SEEDS0 = (0, 1, 2, 3), (0, 1)
ARMS = {"base": ("orig", PV_SEEDS0, "orig", OURS_SEEDS0), "ident": ("ident", PV_SEEDS0, "ident", OURS_SEEDS0),
        "nojnp_b": ("orig", PV_SEEDS0, "nojnp", OURS_SEEDS0), "nojnp_a": ("nojnp", PV_SEEDS0, "orig", OURS_SEEDS0),
        "nojnp_ab": ("nojnp", PV_SEEDS0, "nojnp", OURS_SEEDS0)}
for _i in range(1, N_CTRL + 1):
    ARMS[f"ctrl{_i}"] = (f"ctrl{_i}", PV_SEEDS0, f"ctrl{_i}", OURS_SEEDS0)
for _i in range(1, 4):
    ARMS[f"seed{_i}"] = ("orig", tuple(range(4 * _i, 4 * _i + 4)), "orig", (2 * _i, 2 * _i + 1))


def stage_rows():
    import numpy as np
    os.makedirs(ROWS, exist_ok=True)
    z = np.load(OURS_NPZ, allow_pickle=True)
    X, Y, S, G, Q = z["X"], z["Y"], z["S"], z["G"], z["Q"]
    assert str(z["sets"][0]) == "np" and len(np.unique(G[Q == 0])) == 500, "ranker (b) の np の query set が 500 group でない"
    assert len(np.unique(G[(Q == 0) & (S == 0)])) == 250 and len(np.unique(G[(Q == 0) & (S == 1)])) == 250
    keep = {"ident": np.ones(len(Y), bool), "nojnp": Q != 0}
    for i in range(1, N_CTRL + 1):   # 量の対照: J-np でない group を S=0・S=1 で 250 ずつ無作為に除く (構造の対は取れない)
        rng = np.random.default_rng(1010 + i)
        drop = set()
        for s in (0, 1):
            gs = np.unique(G[(Q != 0) & (S == s)])
            drop |= set(rng.choice(gs, 250, replace=False).tolist())
        keep[f"ctrl{i}"] = ~np.isin(G, list(drop))
    info = {"ours": {}, "pv": {}}
    for k, m in keep.items():
        np.savez(os.path.join(ROWS, f"ours_{k}.npz"), X=X[m], Y=Y[m], S=S[m], G=G[m], Q=Q[m], blocks=z["blocks"], sets=z["sets"])
        info["ours"][k] = dict(rows=int(m.sum()), groups=int(len(np.unique(G[m]))), np_groups=int(len(np.unique(G[m & (Q == 0)]))))
    z2 = np.load(PV_NPZ)
    X2, Y2, M2, G2 = z2["X"], z2["Y"], z2["M"], z2["G"]
    assert len(np.unique(G2)) == 819 and G2.max() == 818
    for m_ in (0, 1):   # A の group は M=0・M=1 の両方にある
        assert len(np.unique(G2[(M2 == m_) & (G2 < N_A)])) == N_A
    keep2 = {"ident": np.ones(len(Y2), bool), "nojnp": G2 >= N_A}
    for i in range(1, N_CTRL + 1):   # B の 569 query から 250 query を c1・c2 とも除く (構造で対)
        rng = np.random.default_rng(1010 + i)
        keep2[f"ctrl{i}"] = ~np.isin(G2, rng.choice(np.arange(N_A, 819), N_A, replace=False))
    for k, m in keep2.items():
        np.savez(os.path.join(ROWS, f"pv_{k}.npz"), X=X2[m], Y=Y2[m], M=M2[m], G=G2[m])
        info["pv"][k] = dict(rows=int(m.sum()), groups=int(len(np.unique(G2[m]))), A_groups=int(len(np.unique(G2[m & (G2 < N_A)]))))
    info["ours"]["orig"] = dict(rows=int(len(Y)), groups=int(len(np.unique(G))))
    info["pv"]["orig"] = dict(rows=int(len(Y2)), groups=819)
    os.makedirs(EV, exist_ok=True)
    json.dump(info, open(os.path.join(EV, "rows_info.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


def _eng_src(mode):
    import importlib
    import p035_e2 as E2
    import p071_e2 as E71
    import p093_e2 as P93E
    import p086_e2 as P6
    if P6.P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P6.P84_SCRIPTS)
    Q = importlib.import_module("p084_parts")
    src = P93E.patch_sources(Q.engine_sources())
    if mode == "cosw":
        import p098_g0
        src = p098_g0.patch(src)
    bname, bdir = E71.BIO["new"]
    pairs = [(d, os.path.join(E2.P026_ASSETS, d)) for d in E2.E2_DIRS if d != "chebi-lipidmaps-casmi26"] + [(bname, bdir), (Q.PCL_DS_NAME, Q.PCL_LOCAL)]
    return src, pairs


def stage_e2(name: str, mode: str):
    comp = os.path.join(P093, name, "comp")
    work = os.path.join(OUT, name, mode)
    done = os.path.join(work, "eng_lists.json" if mode == "orig" else "feats.pkl")
    assert not os.path.exists(done), done
    inp, eng = os.path.join(work, "kroot", "input"), os.path.join(work, "eng")
    os.makedirs(inp, exist_ok=True); os.makedirs(eng, exist_ok=True)
    src, pairs = _eng_src(mode)
    for nm, s in pairs:
        dst = os.path.join(inp, nm)
        if not os.path.islink(dst):
            os.symlink(str(Path(s).resolve()), dst)
    src["p101_runner.py"] = open(os.path.join(HERE, "p101_runner.py")).read()
    ncpu = len(os.sched_getaffinity(0))
    for k, v in src.items():
        v = v.replace("/kaggle/input", inp)
        if k == "eng_runner.py":
            v = v.replace("workers=os.cpu_count()", f"workers={ncpu}")
        open(os.path.join(eng, k), "w").write(v)
    env = {k: v for k, v in os.environ.items() if not k.startswith("P093_")}
    env["CUDA_VISIBLE_DEVICES"] = ""   # CPU だけ (PROP-101 の承認の範囲)
    if mode in ("live", "cosw"):   # p093 diag と同じ資産 (ref_emb.npz はこの comp の library で作り直したもの)
        adir = os.path.join(P093, name, "assets")
        assert os.path.exists(os.path.join(adir, "ref_emb.npz")), adir
        env["P093_DIR"] = adir
    t0 = time.time()
    if mode == "orig":   # 無改変の eng_runner.py (E.main で ranker を学ぶ) = identity の参照 (レビュー B4 (c))
        cmd = [sys.executable, os.path.join(eng, "eng_runner.py"), os.path.join(comp, "test.parquet"), os.path.join(comp, "train.parquet"),
               os.path.join(comp, "sample_submission.csv"), done]
    else:
        cmd = [sys.executable, os.path.join(eng, "p101_runner.py"), os.path.join(comp, "test.parquet"), os.path.join(comp, "train.parquet"),
               work, os.path.join(inp, "casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz")] + (["--dump"] if mode == "base" else [])
    with open(os.path.join(work, "runner.log"), "w") as lf:
        r = subprocess.run(cmd, cwd=eng, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    log = open(os.path.join(work, "runner.log")).read()
    assert r.returncode == 0, log[-3000:]
    loaded = "[p093] LOADED ok" in log
    assert loaded == (mode in ("live", "cosw")), ("p093 の読み込み", mode, loaded)
    summ = [l for l in log.splitlines() if l.startswith("[p093] SUMMARY ")]
    if mode == "cosw":
        s = json.loads(summ[-1][len("[p093] SUMMARY "):])
        assert s.get("p098_cosw") and len(s["p098_flags"]) == s["n_mol"] == 250, s
    json.dump(dict(name=name, mode=mode, secs=round(time.time() - t0), summary=summ[-1] if summ else None),
              open(os.path.join(work, "meta.json"), "w"), indent=1)
    print("[p101 e2]", name, mode, round(time.time() - t0), flush=True)


def _kfold_rows():
    """p101_rowcheck.py の対応表から kfold の行を作る。返り値 {fold: (pv_npz, ours_npz, mids)}。"""
    import numpy as np
    mp = json.load(open(os.path.join(EV, "group_map.json")))
    mids = sorted(mp["mids"])
    rng = np.random.default_rng(101)
    fold = dict(zip(mids, rng.permutation(len(mids)) % KFOLD))
    z = np.load(OURS_NPZ, allow_pickle=True); z2 = np.load(PV_NPZ)
    out, info = {}, {}
    for f in range(KFOLD):
        fm = {m for m in mids if fold[m] == f}
        dpv = [g for m, g in mp["pv"].items() if m in fm]
        dou = [g for m, gs in mp["ours"].items() if m in fm for g in gs]
        k2 = ~np.isin(z2["G"], dpv); k = ~np.isin(z["G"], dou)
        p2, p = os.path.join(ROWS, f"pv_kf{f}.npz"), os.path.join(ROWS, f"ours_kf{f}.npz")
        np.savez(p2, X=z2["X"][k2], Y=z2["Y"][k2], M=z2["M"][k2], G=z2["G"][k2])
        np.savez(p, X=z["X"][k], Y=z["Y"][k], S=z["S"][k], G=z["G"][k], Q=z["Q"][k], blocks=z["blocks"], sets=z["sets"])
        out[f] = (p2, p, sorted(fm))
        info[f] = dict(n_mid=len(fm), pv_groups_dropped=len(dpv), pv_rows=int(k2.sum()), ours_groups_dropped=len(dou), ours_rows=int(k.sum()))
    return out, fold, info


def stage_fit():
    import numpy as np
    from threadpoolctl import threadpool_limits
    eng = os.path.join(OUT, "jnp_c1", "base", "eng")
    sys.path.insert(0, eng)
    import casmi_engine as E
    E.RANK.W_A = (0.35, 0.55)
    info = json.load(open(os.path.join(EV, "rows_info.json")))
    F = {f"{n}_{m}": pickle.load(open(os.path.join(OUT, n, m, "feats.pkl"), "rb")) for n, m in RUNS}
    cache = os.path.join(OUT, "scores"); os.makedirs(cache, exist_ok=True)
    fitlog = {}

    def scores(kind, var, path, seeds, expect_rows):
        fn = os.path.join(cache, f"{kind}_{var}_{'-'.join(map(str, seeds))}.pkl")
        if os.path.exists(fn):
            return pickle.load(open(fn, "rb"))
        n = int(np.load(path)["Y"].shape[0])
        assert n == expect_rows, (kind, var, n, expect_rows)   # 腕の行が使われたか (レビュー B4 (a))
        t = time.time()
        with threadpool_limits(len(os.sched_getaffinity(0))):
            if kind == "ours":
                E.RANK.SEEDS = tuple(seeds)
                rk, blocks = E.fit_rankers(path)
                assert blocks == ["base", "libx", "anapol", "fragx"], blocks
            else:
                rk, _ = E.fit_pv_rankers(path, seeds=tuple(seeds))
            S = {run: {d["mid"]: np.mean([m.predict_proba(d["Xo" if kind == "ours" else "Xp"])[:, 1] for m in rk], axis=0) for d in FF}
                 for run, FF in F.items()}
        meta = dict(rows=n, n_iter=[int(m.n_iter_) for m in rk], secs=round(time.time() - t))
        pickle.dump(dict(S=S, meta=meta), open(fn, "wb"))
        print("[p101 fit]", kind, var, seeds, meta, flush=True)
        return dict(S=S, meta=meta)

    def path_of(kind, var):
        if var == "orig":
            return OURS_NPZ if kind == "ours" else PV_NPZ
        return os.path.join(ROWS, f"{kind}_{var}.npz")
    kc = {}

    def lists(sc_pv, sc_ours, run):
        smi = {d["mid"]: d["smiles"] for d in F[run]}
        bl = E.blend_scores(sc_pv, sc_ours, 0.88)
        res = {}
        for mid, sc in bl.items():
            order = np.argsort(-sc, kind="mergesort")[:80]
            smis, seen = [], set()
            for c in order:
                s = smi[mid][c]
                if s not in kc:
                    kc[s] = E.canon_key(s)
                k = kc[s]
                if k is None or k in seen:
                    continue
                seen.add(k); smis.append(s)
                if len(smis) >= 40:
                    break
            res[mid] = dict(smiles=smis)
        return res
    L = {run: {} for run in F}
    for arm, (pvv, pvs, ov, os_) in ARMS.items():
        a = scores("pv", pvv, path_of("pv", pvv), pvs, info["pv"][pvv]["rows"])
        b = scores("ours", ov, path_of("ours", ov), os_, info["ours"][ov]["rows"])
        fitlog[arm] = dict(pv=a["meta"], ours=b["meta"])
        for run in F:
            L[run][arm] = lists(a["S"][run], b["S"][run], run)
    if os.path.exists(os.path.join(EV, "group_map.json")):   # kfold: 分子ごとに自分の fold の group を除いた ranker で採点
        kf, fold, kinfo = _kfold_rows()
        for run in F:
            L[run]["kfold"] = {}
        for f, (p2, p, fm) in kf.items():
            a = scores("pv", f"kf{f}", p2, PV_SEEDS0, kinfo[f]["pv_rows"])
            b = scores("ours", f"kf{f}", p, OURS_SEEDS0, kinfo[f]["ours_rows"])
            fitlog[f"kf{f}"] = dict(pv=a["meta"], ours=b["meta"], **kinfo[f])
            fms = set(fm)
            for run in F:
                ll = lists({m: v for m, v in a["S"][run].items() if m in fms}, {m: v for m, v in b["S"][run].items() if m in fms}, run)
                L[run]["kfold"].update({m: v for m, v in ll.items() if m in fms})
        for run in F:   # 対応の取れない分子は base の list (記憶が残る、score で除いて読む)
            for m, v in L[run]["base"].items():
                L[run]["kfold"].setdefault(m, v)
    for run in F:
        json.dump(L[run], open(os.path.join(OUT, f"lists_{run}.json"), "w"))
    os.makedirs(EV, exist_ok=True)
    json.dump(fitlog, open(os.path.join(EV, "fitlog.json"), "w"), indent=1)
    print("[p101 fit] done", flush=True)


def _boot(d, rng, n=2000):
    import numpy as np
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return [round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)]


def stage_score():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def keys(L):
        out = []
        for s in L:
            if s not in kc:
                kc[s] = metric_key(s)
            k = kc[s]
            if k and k not in out:
                out.append(k)
        return out[:25]

    def rr_table(name, lists):
        tr = pd.read_parquet(os.path.join(P093, name, "comp", "truth.parquet")).set_index("molecule_id")
        assert len(tr) == 250
        R, K = {}, {}
        for arm, L in lists.items():
            rr, kk = {}, {}
            for mid in tr.index:
                ks = keys(L.get(mid, {}).get("smiles", []))
                t = tr.at[mid, "key"]
                rr[mid] = 1.0 / (ks.index(t) + 1) if t in ks else 0.0
                kk[mid] = tuple(ks)
            R[arm], K[arm] = rr, kk
        return pd.DataFrame(R), K

    mp = json.load(open(os.path.join(EV, "group_map.json"))) if os.path.exists(os.path.join(EV, "group_map.json")) else None
    both = sorted(set(mp["pv"]) & set(mp["ours"])) if mp else []
    res = {"identity": {}, "positive_control": {}, "level": {}, "delta": {}, "did": {}, "kfold_mids_both": len(both)}
    per = {}
    for name, mode in RUNS:
        L = json.load(open(os.path.join(OUT, f"lists_{name}_{mode}.json")))
        per[(name, mode)] = rr_table(name, L)
        df, K = per[(name, mode)]
        res["identity"][f"{name}_{mode}_ident_eq_base"] = int(sum(K["ident"][m] == K["base"][m] for m in df.index))
        for a in ["nojnp_b", "nojnp_a", "nojnp_ab"] + [f"ctrl{i}" for i in range(1, N_CTRL + 1)]:
            res["positive_control"][f"{name}_{mode}_{a}_differs"] = int(sum(K[a][m] != K["base"][m] for m in df.index))
    # identity (i'): 新しい loop の base = 無改変の E.main (eng_runner.py) の list
    old = json.load(open(os.path.join(OUT, "jnp_c1", "orig", "eng_lists.json")))
    _, Ko = rr_table("jnp_c1", {"orig": old})
    dfb, Kb = per[("jnp_c1", "base")]
    res["identity"]["jnp_c1_base_eq_Emain"] = int(sum(Ko["orig"][m] == Kb["base"][m] for m in dfb.index))
    # 記述: 前回の GPU の保存物との一致 (p093 diag base / live、p098 cosw)
    for (name, mode), path in {("jnp_c1", "base"): f"{P093}/jnp_c1/base/eng_lists.json", ("jnp_c2", "base"): f"{P093}/jnp_c2/base/eng_lists.json",
                               ("jnp_c1", "live"): f"{P093}/jnp_c1/live/eng_lists.json", ("jnp_c1", "cosw"): f"{P098}/jnp_c1/cosw/eng_lists.json"}.items():
        if os.path.exists(path):
            dfo, Kx = rr_table(name, {"old": json.load(open(path))})
            df, K = per[(name, mode)]
            res["identity"][f"{name}_{mode}_eq_saved_gpu"] = int(sum(Kx["old"][m] == K["base"][m] for m in df.index))
            res["identity"][f"{name}_{mode}_mrr_minus_saved_gpu"] = round(float(df["base"].mean() - dfo["old"].mean()), 4)
    arms = [a for a in per[("jnp_c1", "base")][0].columns]
    # 水準の差 M (記述)
    for name, mode in RUNS:
        df, K = per[(name, mode)]
        rng = np.random.default_rng(101)
        r = {"mrr": {a: round(float(df[a].mean()), 4) for a in arms}}
        for a in arms:
            if a == "base":
                continue
            d = (df[a] - df["base"]).to_numpy()
            r[f"{a}-base"] = dict(d=round(float(d.mean()), 4), ci=_boot(d, rng), up=int((d > 0).sum()), down=int((d < 0).sum()),
                                 touched=int(sum(K[a][m] != K["base"][m] for m in df.index)))
            if a == "kfold" and both:
                db = (df.loc[both, a] - df.loc[both, "base"]).to_numpy()
                r["kfold-base_mapped"] = dict(n=len(both), d=round(float(db.mean()), 4), ci=_boot(db, rng))
        res["level"][f"{name}_{mode}"] = r
    # 部品の Δ と DiD (jnp_c1): Δ[arm] = comp − base (同じ ranker の腕)、DiD = Δ[arm] − Δ[base]
    for comp in ("live", "cosw"):
        dfb, Kb = per[("jnp_c1", "base")]
        dfc, Kc = per[("jnp_c1", comp)]
        rng = np.random.default_rng(101)
        dd, did = {}, {}
        for a in arms:
            d = (dfc[a] - dfb[a]).to_numpy()
            ci = _boot(d, rng)
            touched = int(sum(Kc[a][m] != Kb[a][m] for m in dfb.index))
            dd[a] = dict(d=round(float(d.mean()), 4), ci=ci, touched=touched, up=int((d > 0).sum()), down=int((d < 0).sum()),
                         fires=bool(touched >= 10 and ci[1] < 0))
            if a != "base":
                x = ((dfc[a] - dfb[a]) - (dfc["base"] - dfb["base"])).to_numpy()
                did[a] = dict(d=round(float(x.mean()), 4), ci=_boot(x, rng))
                if a == "kfold" and both:
                    xb = ((dfc.loc[both, a] - dfb.loc[both, a]) - (dfc.loc[both, "base"] - dfb.loc[both, "base"])).to_numpy()
                    did["kfold_mapped"] = dict(n=len(both), d=round(float(xb.mean()), 4), ci=_boot(xb, rng))
        floor = float(np.sqrt(np.mean([did[f"seed{i}"]["d"] ** 2 for i in range(1, 4)])))
        did["floor_rms_seed"] = round(floor, 4)
        res["delta"][comp] = dd; res["did"][comp] = did
    # 水準の床 (seed 腕の M の RMS)
    for name, mode in RUNS:
        r = res["level"][f"{name}_{mode}"]
        r["floor_rms_seed"] = round(float(np.sqrt(np.mean([r[f"seed{i}-base"]["d"] ** 2 for i in range(1, 4)]))), 4)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, "score.json"), "w"), indent=1)
    for (name, mode), (df, _) in per.items():
        df.to_parquet(os.path.join(OUT, f"rr_{name}_{mode}.parquet"))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rows", "e2", "fit", "score"], required=True)
    ap.add_argument("--name", choices=NAMES)
    ap.add_argument("--mode", choices=["base", "live", "cosw", "orig"])
    a = ap.parse_args()
    if a.stage == "rows":
        stage_rows()
    elif a.stage == "e2":
        stage_e2(a.name, a.mode)
    elif a.stage == "fit":
        stage_fit()
    else:
        stage_score()
