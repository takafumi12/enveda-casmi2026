"""PROP-098 gate 0 (候補 c1022-B、093 の改): engine 2 の類縁の近傍の集合は 093 (s = (1−g)·cosine + g·W の上位 200)、重みは本線の cosine。

腕 cosw: p093.py (scripts/p093_lib.py) の analogs・analogs_pol だけを差し替える (OVERRIDE を p093.py の末尾に足す)。
  - 近傍の集合 = 093 と同じ top_analogs(p, s) (s は spectrum ごとの (1−g)·c + g·W の max)
  - 重み = 本線と同じ cosine (spectrum の max = _search の s0) を構造ごとの max、並びは cosine の降順 (同点は 093 の並び)
  - 分子ごとに「cosw の近傍 (ana・anapol) が本線と違うか」の印を SUMMARY に出す (identity の検査用)
comp・資産は p093_diag のもの (data/processed/p093/diag/<name>/{comp,assets}) を読むだけ。base・p093 の list は p093-diag の保存物。
ledger: p098-g0-rule (線) → p098-g0 (結果)
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p098_g0.py --stage e2 --name jnp_c1
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p098_g0.py --stage score
  CUDA_VISIBLE_DEVICES=... CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p098_g0.py --stage mech
出力: data/processed/p098/g0/ (list・近傍の表、git 外) / experiments/evidence/p098-g0/ (集計の json)
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
D93 = os.path.join(DATA, "processed/p093/diag")
OUT = os.path.join(DATA, "processed/p098/g0")
EV = os.path.join(ROOT, "experiments/evidence/p098-g0")
NAMES = ("jnp_c1", "jnp_c2")
TC1 = 0.999

OVERRIDE = r'''

# ------------------------------------------------------------------------------------------------
# [PROP-098] gate 0 の腕 cosw: 近傍の集合は 093 (s の上位 200)、重みは本線の cosine (s0 = spectrum の max → 構造の max)
# ------------------------------------------------------------------------------------------------
import pandas as _pd

_p093_qinfo = qinfo
_p093_summary = summary
P098 = dict(flags=[])


def qinfo(specs, keep, precs, pols, target):
    r = _p093_qinfo(specs, keep, precs, pols, target)
    if ST.get("active"):
        P098["flags"].append(0)
    return r


def _cosw(top_analogs_fn, p, s, s0):
    sel = top_analogs_fn(p, s)
    if not sel:
        return sel
    cw = _pd.DataFrame({"p": p, "s": s0}).groupby("p", sort=False).s.max()
    ids = [q for q, _ in sel]
    w = cw.loc[ids].to_numpy()
    o = np.argsort(-w, kind="mergesort")
    return [(int(ids[i]), float(w[i])) for i in o]


def analogs(analog_search_fn, top_analogs_fn, R, Q, target, qis):
    if not ST.get("active"):
        return top_analogs_fn(*analog_search_fn(R, Q, target))
    p, s, s0 = _search(analog_search_fn, R, "all", Q, target, qis)
    new = _cosw(top_analogs_fn, p, s, s0)
    if new != top_analogs_fn(p, s0):
        ST["_mol"]["changed"] = True
        P098["flags"][-1] = 1
    return new


def analogs_pol(analog_search_fn, top_analogs_fn, I, Q, pols, target, qis):
    if not ST.get("active"):
        ps, ss = [], []
        for sign, name in ((1, "pos"), (-1, "neg")):
            QQ = [q for q, pl in zip(Q, pols) if pl == sign]
            if QQ:
                p, s = analog_search_fn(I[name], QQ, target); ps.append(p); ss.append(s)
        return top_analogs_fn(np.concatenate(ps), np.concatenate(ss)) if ps else []
    ps, ss, s0s = [], [], []
    for sign, name in ((1, "pos"), (-1, "neg")):
        j = [i for i, pl in enumerate(pols) if pl == sign]
        if j:
            p, s, s0 = _search(analog_search_fn, I[name], name, [Q[i] for i in j], target, [qis[i] for i in j])
            ps.append(p); ss.append(s); s0s.append(s0)
    if not ps:
        return []
    P, S, S0 = np.concatenate(ps), np.concatenate(ss), np.concatenate(s0s)
    new = _cosw(top_analogs_fn, P, S, S0)
    if new != top_analogs_fn(P, S0):
        ST["_mol"]["changed"] = True
        P098["flags"][-1] = 1
    return new


def summary():
    out = _p093_summary()
    if ST.get("active"):
        out["p098_cosw"] = True
        out["p098_flags"] = "".join(str(f) for f in P098["flags"])
    return out
'''


def patch(src: dict) -> dict:
    out = dict(src)
    assert "def analogs(" in out["p093.py"] and "P098" not in out["p093.py"]
    out["p093.py"] = out["p093.py"] + OVERRIDE
    return out


# ------------------------------------------------------------------------------------------------
def stage_e2(name: str):
    import p035_e2 as E2
    import p071_e2 as E71
    import p093_e2 as P93E
    import p086_e2 as P6
    if P6.P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P6.P84_SCRIPTS)
    Q = importlib.import_module("p084_parts")
    comp = os.path.join(D93, name, "comp")
    work = os.path.join(OUT, name, "cosw")
    out = os.path.join(work, "eng_lists.json")
    assert not os.path.exists(out), out
    inp, eng = os.path.join(work, "kroot", "input"), os.path.join(work, "eng")
    os.makedirs(inp, exist_ok=True); os.makedirs(eng, exist_ok=True)
    bname, bdir = E71.BIO["new"]
    pairs = [(d, os.path.join(E2.P026_ASSETS, d)) for d in E2.E2_DIRS if d != "chebi-lipidmaps-casmi26"] + [(bname, bdir), (Q.PCL_DS_NAME, Q.PCL_LOCAL)]
    for nm, src in pairs:
        dst = os.path.join(inp, nm)
        if not os.path.islink(dst):
            os.symlink(str(Path(src).resolve()), dst)
    src = patch(P93E.patch_sources(Q.engine_sources()))   # p093_diag.stage_e2 と同じ + OVERRIDE
    ncpu = len(os.sched_getaffinity(0))
    for k, v in src.items():
        v = v.replace("/kaggle/input", inp)
        if k == "eng_runner.py":
            v = v.replace("workers=os.cpu_count()", f"workers={ncpu}")
        open(os.path.join(eng, k), "w").write(v)
    env = {k: v for k, v in os.environ.items() if not k.startswith("P093_")}
    adir = os.path.join(D93, name, "assets")
    assert os.path.exists(os.path.join(adir, "ref_emb.npz")), adir
    env["P093_DIR"] = adir
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(eng, "eng_runner.py"), os.path.join(comp, "test.parquet"), os.path.join(comp, "train.parquet"),
                        os.path.join(comp, "sample_submission.csv"), out], cwd=eng, env=env, capture_output=True, text=True)
    open(os.path.join(work, "eng_runner.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "[p093] LOADED ok" in r.stdout, "p093 が読み込まれない"
    summ = [l for l in r.stdout.splitlines() if l.startswith("[p093] SUMMARY ")]
    assert summ, "SUMMARY が無い"
    s = json.loads(summ[-1][len("[p093] SUMMARY "):])
    assert s.get("p098_cosw") and len(s["p098_flags"]) == s["n_mol"] == 250, s
    json.dump(dict(name=name, secs=round(time.time() - t0), summary=s), open(os.path.join(work, "meta.json"), "w"), indent=1)
    print("[p098 e2]", name, round(time.time() - t0), {k: v for k, v in s.items() if k != "p098_flags"}, "flags=1:", s["p098_flags"].count("1"), flush=True)


# ------------------------------------------------------------------------------------------------
def _keys_fn():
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
    return keys


def _boot(d, seed=93, n=2000):
    rng = np.random.default_rng(seed)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)]


def stage_score():
    import pandas as pd
    keys = _keys_fn()
    res = {}
    for name in NAMES:
        tr = pd.read_parquet(os.path.join(D93, name, "comp", "truth.parquet")).set_index("molecule_id")
        L = {"base": json.load(open(os.path.join(D93, name, "base", "eng_lists.json"))),
             "p093": json.load(open(os.path.join(D93, name, "live", "eng_lists.json"))),
             "cosw": json.load(open(os.path.join(OUT, name, "cosw", "eng_lists.json")))}
        meta = json.load(open(os.path.join(OUT, name, "cosw", "meta.json")))
        flags = meta["summary"]["p098_flags"]
        mids = sorted(tr.index)       # compute_channels は molecule_id の昇順で回る
        assert len(flags) == len(mids) == 250
        # identity: cosw の近傍が本線と同じ分子では list が base の保存物と完全一致
        same = [m for m, f in zip(mids, flags) if f == "0"]
        mism = [m for m in same if L["cosw"][m] != L["base"][m]]
        assert not mism, ("identity 崩れ: 近傍が本線と同じなのに list が違う", len(mism), len(same), mism[:5])
        rows = []
        for mid in mids:
            t = tr.at[mid, "key"]
            r = dict(mid=mid, nb_changed=int(flags[mids.index(mid)]))
            for a in L:
                ks = keys(L[a].get(mid, {}).get("smiles", []))
                r[a] = 1.0 / (ks.index(t) + 1) if t in ks else 0.0
                r["k_" + a] = ks
            rows.append(r)
        df = pd.DataFrame(rows)
        o = dict(n=len(df), identity=dict(nb_same_mol=len(same), list_equal=len(same) - len(mism)),
                 mrr={a: round(float(df[a].mean()), 4) for a in ("base", "p093", "cosw")},
                 top1={a: int((df[a] == 1).sum()) for a in ("base", "p093", "cosw")})
        for a, b in (("cosw", "base"), ("p093", "base"), ("cosw", "p093")):
            d = (df[a] - df[b]).to_numpy()
            touched = np.array([ka != kb for ka, kb in zip(df["k_" + a], df["k_" + b])])
            dt = d[touched]
            o[f"{a}-{b}"] = dict(d=round(float(d.mean()), 4), ci=_boot(d), up=int((d > 0).sum()), down=int((d < 0).sum()),
                                 top1_lost=int(((df[b] == 1) & (df[a] < 1)).sum()), top1_gained=int(((df[b] < 1) & (df[a] == 1)).sum()),
                                 lost_from_25=int(((df[b] > 0) & (df[a] == 0)).sum()), gained_into_25=int(((df[b] == 0) & (df[a] > 0)).sum()),
                                 touched=int(touched.sum()), touched_ci=_boot(dt) if len(dt) else None)
        # 093 の上がった・下がった分子で cosw はどうか
        up93 = df[df.p093 > df.base]; dn93 = df[df.p093 < df.base]
        o["p093_up_mols"] = dict(n=len(up93), cosw_minus_base_sum=round(float((up93.cosw - up93.base).sum()), 3),
                                 p093_minus_base_sum=round(float((up93.p093 - up93.base).sum()), 3), cosw_kept_up=int((up93.cosw > up93.base).sum()))
        o["p093_down_mols"] = dict(n=len(dn93), cosw_minus_base_sum=round(float((dn93.cosw - dn93.base).sum()), 3),
                                   p093_minus_base_sum=round(float((dn93.p093 - dn93.base).sum()), 3), cosw_still_down=int((dn93.cosw < dn93.base).sum()))
        res[name] = o
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        df.drop(columns=[c for c in df.columns if c.startswith("k_")]).to_parquet(os.path.join(OUT, name, "per_molecule.parquet"), index=False)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, "score.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)


# ------------------------------------------------------------------------------------------------
def load_engine():
    import p093_e2
    P5, _, _ = p093_e2.setup()
    d = os.path.join(OUT, "eng_src")
    os.makedirs(d, exist_ok=True)
    for k, v in patch(P5.sources(8)).items():
        open(os.path.join(d, k), "w").write(v)
    sys.path.insert(0, d)
    E = importlib.import_module("casmi_engine")
    X = importlib.import_module("p093")
    assert hasattr(X, "P098"), "p093.py に OVERRIDE が入っていない"
    import p093_pairs as PP
    E.find = lambda n: PP.FP_BITS if n == "fp_bits.npy" else (_ for _ in ()).throw(FileNotFoundError(n))
    return E, X


def stage_mech():
    import pandas as pd
    import pyarrow.parquet as pq
    t0 = time.time()
    E, X = load_engine()
    import pv
    name = "jnp_c1"
    comp = os.path.join(D93, name, "comp")
    train = os.path.join(comp, "train.parquet")
    pm = pd.read_parquet(os.path.join(OUT, name, "per_molecule.parquet"))
    mech93 = pd.read_parquet(os.path.join(D93, name, "mech_neighbors_raw.parquet"))
    g93 = mech93.groupby("mid").group.first().to_dict()
    lost93 = [m for m, g in g93.items() if g == "lost"]
    assert len(lost93) == 20, len(lost93)
    lostc = pm[(pm.base == 1.0) & (pm.cosw < 1.0)].mid.tolist()
    upc = pm[pm.cosw > pm.base].mid.tolist()
    dnc = pm[pm.cosw < pm.base].mid.tolist()
    mids = sorted(set(g93) | set(lostc) | set(upc) | set(dnc))
    tru = pd.read_parquet(os.path.join(comp, "truth.parquet")).set_index("molecule_id")
    lists = {"p093": json.load(open(os.path.join(D93, name, "live", "eng_lists.json"))),
             "cosw": json.load(open(os.path.join(OUT, name, "cosw", "eng_lists.json")))}
    # 競合: p093-mech と同じ (p093 の list の正解でない最上位) と、cosw 自身の list の正解でない最上位
    comp_smi = {}
    for src in ("p093", "cosw"):
        for m in mids:
            tk = E.canon_key(tru.at[m, "smiles"])
            comp_smi[(src, m)] = next(s for s, k in zip(lists[src][m]["smiles"], lists[src][m]["keys"]) if k != tk)
    L = E.load_library(train)
    ik = pd.Series(L["ik"]); codes, uniq = pd.factorize(ik)
    L["row_p"] = np.where(ik.isna().to_numpy(), -1, codes).astype(np.int64)
    smi_p = {}
    for r, p in enumerate(L["row_p"]):
        if p >= 0 and p not in smi_p:
            smi_p[int(p)] = L["smi"][r]
    I = E.build_index(L)
    te = pd.read_parquet(os.path.join(comp, "test.parquet"))
    te = te[te.molecule_id.isin(mids)]

    def neighbors():
        out = {}
        for mid, sub in te.groupby("molecule_id", sort=True):
            specs = []
            for r in sub.itertuples():
                a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
                k_ = a_ <= float(r.precursor_mz) + 2.0
                a_, b_ = a_[k_], b_[k_]
                specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
            nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values)
            target = float(np.median(nms[np.isfinite(nms)]))
            modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
            _, ana, _ = E.molecule_channels(L, I, specs, sub.precursor_mz.values.astype(np.float64), modes, target)
            out[mid] = ana
        return out
    E.CFG.N_ANALOG = 200
    X.ST.clear(); X.ST.update(active=False)
    nb = {"base": neighbors()}
    os.environ["P093_DIR"] = os.path.join(D93, name, "assets")
    for k in ("P093_STUB", "P093_FORCE_G0"):
        os.environ.pop(k, None)
    X.attach(L, I, train)
    assert X.ST.get("active")
    nb["cosw"] = neighbors()
    # p093 の近傍 = 同じ s の上位 200 を s で (OVERRIDE の前の関数で) 作り直す
    X._cosw_saved = X._cosw
    X._cosw = lambda top_analogs_fn, p, s, s0: top_analogs_fn(p, s)
    X.P098["flags"].clear()
    nb["p093"] = neighbors()
    X._cosw = X._cosw_saved
    print(f"[p098 mech] 近傍 {len(mids)} 分子 {time.time()-t0:.0f}s", flush=True)
    # identity: base・p093 の近傍は p093-mech の記録と一致、cosw の集合 = p093 の集合、cosw の重み = base の重み (共通の構造)
    rec = {a: {m: list(zip(g["rank"], g.w)) for m, g in mech93[mech93.arm == a].groupby("mid")} for a in ("base", "live")}
    n_chk = dict(base=0, p093=0)
    for a, a93 in (("base", "base"), ("p093", "live")):
        for m in g93:
            got = [float(w) for _, w in nb[a][m]]; want = [float(w) for _, w in sorted(rec[a93][m])]
            assert len(got) == len(want) and np.allclose(got, want, atol=1e-6), ("p093-mech の記録と近傍が違う", a, m)
            n_chk[a] += 1
    for m in mids:
        sc, s9 = {int(p) for p, _ in nb["cosw"][m]}, {int(p) for p, _ in nb["p093"][m]}
        assert sc == s9, ("cosw の集合 ≠ p093 の集合", m)
        wb = {int(p): w for p, w in nb["base"][m]}
        for p, w in nb["cosw"][m]:
            if int(p) in wb:
                assert abs(wb[int(p)] - w) < 1e-6, ("cosw の重み ≠ base の cosine", m, p)
    rows = []
    for arm, D in nb.items():
        for mid, ana in D.items():
            for rank, (p, w) in enumerate(ana, 1):
                rows.append(dict(arm=arm, mid=mid, rank=rank, w=float(w), smiles=smi_p.get(int(p)), truth_smiles=tru.at[mid, "smiles"],
                                 comp_smiles=comp_smi[("p093", mid)], comp2_smiles=comp_smi[("cosw", mid)]))
    df = pd.DataFrame(rows)
    df = add_tc(df, E)
    df.to_parquet(os.path.join(OUT, name, "mech_neighbors.parquet"), index=False)
    groups = dict(lost93=lost93, kept93=[m for m, g in g93.items() if g == "kept"], up93=[m for m, g in g93.items() if g == "up"],
                  lost_cosw=lostc, up_cosw=upc, down_cosw=dnc)
    out = dict(identity=dict(mech93_match=n_chk, cosw_set_eq_p093=len(mids), n_mids=len(mids)))
    for gname, gm in groups.items():
        if not gm:
            out[gname] = dict(n=0)
            continue
        cc = "tc_comp2" if gname in ("lost_cosw", "up_cosw", "down_cosw") else "tc_comp"
        o = dict(n=len(gm), competitor="cosw の list" if cc == "tc_comp2" else "p093 の list (p093-mech と同じ)")
        per = {}
        for arm in ("base", "p093", "cosw"):
            s = df[(df.arm == arm) & df.mid.isin(gm)]
            g = s.groupby("mid").apply(lambda x: pd.Series(dict(ap_t=float((x.tc_truth * x.w ** 3).max()), ap_c=float((x[cc] * x.w ** 3).max()),
                                                                n_t=int((x.tc_truth >= TC1).sum()),
                                                                w_t=float(x[x.tc_truth >= TC1].w.max()) if (x.tc_truth >= TC1).any() else 0.0)))
            g["gap"] = g.ap_t - g.ap_c
            per[arm] = g
            o[arm] = dict(frac_comp_ge_truth=round(float((g.gap <= 0).mean()), 3) if len(g) else None,
                          n_comp_ge_truth=int((g.gap <= 0).sum()),
                          ap_gap_median=round(float(g.gap.median()), 4) if len(g) else None,
                          ap_truth_median=round(float(g.ap_t.median()), 4) if len(g) else None,
                          ap_comp_median=round(float(g.ap_c.median()), 4) if len(g) else None,
                          truth_ref_in_top200=int((g.n_t > 0).sum()), truth_ref_w_median=round(float(g.w_t.median()), 4) if len(g) else None)
        for arm in ("p093", "cosw"):
            o[f"d_{arm}"] = dict(ap_truth=round(float((per[arm].ap_t - per["base"].ap_t).median()), 4),
                                 ap_comp=round(float((per[arm].ap_c - per["base"].ap_c).median()), 4),
                                 ap_gap=round(float((per[arm].gap - per["base"].gap).median()), 4))
        out[gname] = o
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, "mech.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)


def add_tc(df, E):
    """Tc (engine 2 の fp_and_mass、6,930 bit)。p093_mech.add_tc と同じ式 (p093 の eng_src を書き換えないよう engine は自前の E)"""
    if "m2" not in E._g:   # canon_key が _g に "te" だけ入れると fp_and_mass が _fp_init を飛ばして黙って None を返す (p093_mech と同じ手当て)
        E._fp_init()
    cache = {}

    def fp(s):
        if s not in cache:
            r = E.fp_and_mass(s) if isinstance(s, str) else None
            cache[s] = None if r is None else np.unpackbits(r[0])[:6930].astype(np.float32)
        return cache[s]

    def tc(a, b):
        if a is None or b is None:
            return np.nan
        i = float(a @ b)
        return i / (a.sum() + b.sum() - i + 1e-9)
    df = df.copy()
    for col, ref in (("tc_truth", "truth_smiles"), ("tc_comp", "comp_smiles"), ("tc_comp2", "comp2_smiles")):
        df[col] = [tc(fp(t), fp(x)) for t, x in zip(df[ref], df.smiles)]
        assert df[col].notna().mean() > 0.99, ("Tc が作れない", col, int(df[col].isna().sum()))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["e2", "score", "mech"], required=True)
    ap.add_argument("--name", choices=NAMES)
    a = ap.parse_args()
    if a.stage == "e2":
        stage_e2(a.name)
    elif a.stage == "score":
        stage_score()
    else:
        stage_mech()
