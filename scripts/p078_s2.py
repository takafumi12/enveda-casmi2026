"""PROP-078 段 2 (記述、採否に使わない): 段 1 で選んだ調停の規則を、攻めの本線 p071 の再生 (PROP-076 の保存物) に当てる。

規則 (experiments/evidence/p078-prereg/rules.json の stage2_describe): cell 17 の門を通る分子 (PubChem あり ∧ lib_max < 0.9) で点 s ≥ θ なら
XF の後の list の中で PubChem の list にある最初の候補を 1 位に、s < θ なら engine の list (base25 ∪ engine 2) にある最初の候補を 1 位に置き、
残りは元の順のまま、その後に rank2 (提出 NB の p68_rank2 の写し) を当てる。何もしない腕の正解の順位が PROP-076 の r_r2 と全分子で一致を assert。
特徴は段 1 と同じ定義 (cell 17 の入口で分かる量だけ)。尺度の検査 (結果を見る前の規則) で rel が系統でずれたら、攻めに出す腕は C5。
出力: experiments/evidence/p078-s2/s2.json・per_molecule.parquet
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p078_s2.py [--identity-only]
"""
from __future__ import annotations

import json, os, pickle, sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from p078_s1 import FSETS, C6, tanimoto_o, _boot, FS  # noqa: E402

P = ROOT / "data/processed"
EV = ROOT / "experiments/evidence/p078-s2"
WORK = {"mb116": "p042/local/mb116", "e180_400": "p042/local/e180_400_ref", "e180_rest1172": "p042/local/e180_rest1172_ref"}
PPM, N_PUB = 10.0, 400
DELTAS = [-0.005, 0.0, 0.003, 0.006, 0.010]


def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def load_panel(panel, per):
    V = pd.read_parquet(P / "p076/replay" / panel / "p076_variants.parquet")
    S = {v: dict(zip(g.molecule_id.astype(str), g.smiles)) for v, g in V.groupby("variant")}
    tok = lambda v, m: [x for x in str(S[v].get(m, "") or "").split(";") if x and x != "CCO"]
    PC = json.load(open(P / WORK[panel] / "kroot/kaggle/working/pc_lists.json"))
    tdir = "mb116" if panel == "mb116" else "e180_all1572"
    T = pd.read_parquet(P / "p033/panels" / tdir / "truth.parquet")
    truth = {str(m): (k, s) for m, k, s in zip(T.molecule_id, T.key, T.smiles)}
    mass = np.load(P / "kaggle_assets/casmi26-p026-pctier/pc_mass.npy", mmap_mode="r")
    rows = []
    for m in per[per.panel == panel].molecule_id.astype(str):
        p = PC.get(m) or {}
        L = dict(xf=tok("xf", m), pc=tok("pc_c15", m), pcraw=tok("pc_raw", m), base=tok("base25", m), eng=tok("eng", m)[:40])
        t = p.get("target")
        nwin = int(np.searchsorted(mass, t + t * PPM * 1e-6, "right") - np.searchsorted(mass, t - t * PPM * 1e-6, "left")) if t else None
        rows.append(dict(panel=panel, molecule_id=m, lists=L, top_pop=float(p.get("top_pop") or 0.0), nwin=nwin,
                         truth_key=truth[m][0], truth_smi=truth[m][1]))
    return rows


IDENTITY_ONLY = "--identity-only" in sys.argv


def main():
    from concurrent.futures import ProcessPoolExecutor
    from collections import Counter
    from casmi.metric import metric_key, rdkit_version_ok
    from p076_score import _heavy_smiles
    from p043_g0b import _X
    assert rdkit_version_ok()
    workers = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    per = pd.read_parquet(ROOT / "experiments/evidence/p076-funnel/per_molecule.parquet")
    per["molecule_id"] = per.molecule_id.astype(str)
    R = [r for pn in WORK for r in load_panel(pn, per)]
    # key: 重原子の組成が分子の中で重なる文字列 (+ 正解と同じ組成) にだけ metric key を付ける (p076_score と同じ考え方、等号の判定は同じ)
    with ProcessPoolExecutor(workers) as ex:
        uniq = sorted({x for r in R for v in r["lists"].values() for x in v} | {r["truth_smi"] for r in R})
        HV = dict(zip(uniq, ex.map(_heavy_smiles, uniq, chunksize=256)))
        need = set()
        for r in R:
            U = sorted({x for v in r["lists"].values() for x in v})
            c = Counter(HV[x] for x in U)
            th = HV[r["truth_smi"]]
            need.update(x for x in U if HV[x] is not None and (c[HV[x]] >= 2 or HV[x] == th))
        need = sorted(need)
        K = dict(zip(need, ex.map(metric_key, need, chunksize=16)))
    print(f"[p078 s2] strings {len(uniq)} keyed {len(K)}", flush=True)

    def kk(x):
        if HV.get(x) is None:
            return None
        return K[x] if x in K else ("u", x)

    def rank(L, tk):
        seen, pos = set(), 0
        for x in L:
            k = kk(x)
            if k is None or k in seen:
                continue
            seen.add(k); pos += 1
            if k == tk:
                return pos
        return None

    def rank2(L, eng):
        """提出 NB の p68_rank2 の写し (key = 公式 key + 重原子組成と同値)"""
        if not eng:
            return L
        x1 = eng[0]
        kx = kk(x1)
        if kx is None or (L and kx == kk(L[0])):
            return L
        seen, out = set(), []
        for t in L[:1] + [x1] + L[1:]:
            k = kk(t) or t
            if k not in seen:
                seen.add(k); out.append(t)
        return out[:25]

    def pin(L, src, alt):
        keys = {kk(x) for x in src} - {None}
        X = next((x for x in L if kk(x) in keys), alt)
        if X is None or (L and kk(L[0]) == kk(X)):
            return L
        return ([X] + [x for x in L if kk(x) != kk(X)])[:25]

    P76 = per.set_index("molecule_id")
    feat = []
    for r in R:
        m, L = r["molecule_id"], r["lists"]
        q = P76.loc[m]
        rel = float(q.rel) if pd.notna(q.rel) and abs(float(q.rel)) < 1e8 else np.nan
        s1o, s5o = tanimoto_o(L["pc"][0], L["base"]) if L["pc"] and L["base"] else (np.nan, np.nan)
        feat.append(dict(panel=r["panel"], molecule_id=m, lib_max=float(q.lib_max), rel=rel, log_pop=float(np.log1p(r["top_pop"])),
                         logwin=float(np.log1p(r["nwin"])) if r["nwin"] is not None else np.nan, sim1o=s1o, sim5o=s5o,
                         in_D=q.gate in ("gentle", "aggressive"), has_mh=bool(q.has_mh), pep=q.pep, sib=q.sib, r_r2=q.r_r2, r_post=q.r_post,
                         pc_top_reordered=bool(L["pc"] and L["pcraw"] and L["pc"][0] != L["pcraw"][0])))
    F = pd.DataFrame(feat)
    assert F[F.in_D].logwin.notna().all() and F[F.in_D].sim1o.notna().mean() > 0.95
    # identity: 何もしない腕に rank2 の写し
    r0 = [rank(rank2(r["lists"]["xf"], r["lists"]["eng"]), r["truth_key"]) for r in R]
    rr2 = [None if pd.isna(x) else int(x) for x in F.r_r2]
    bad = sum(a != b for a, b in zip(r0, rr2))
    assert bad == 0, f"何もしない腕の正解の順位が p076 の r_r2 と {bad} 分子で違う"
    res = dict(identity=dict(n_mol=len(R), n_mismatch_r2=bad, n_post_ne_r2=int(sum((F.r_r2.fillna(-1) != F.r_post.fillna(-1)))),
                             pc_top_reordered_D=int(F[F.in_D].pc_top_reordered.sum())))
    # 尺度の検査 (結果を見る前の規則)
    s1f = pd.read_parquet(P / "p078/s1_features.parquet")
    J = s1f[(s1f.set == "J-alt") & s1f.in_D & (s1f.ext == "t0")]
    screen = {}
    for c in C6:
        qi, qo = J.loc[J.y == 0, c].quantile([0.25, 0.75]).tolist(), J.loc[J.y == 1, c].quantile([0.25, 0.75]).tolist()
        mm = float(F[F.in_D & (F.panel == "mb116")][c].median())
        me = float(F[F.in_D & F.panel.str.startswith("e180")][c].median())
        dm = "lo" if mm < qi[0] else ("hi" if mm > qi[1] else "in")
        de = "lo" if me < qo[0] else ("hi" if me > qo[1] else "in")
        screen[c] = dict(jalt_pool_in_iqr=qi, jalt_pool_out_iqr=qo, mb116_D_median=mm, e180_D_median=me,
                         shifted=bool(dm != "in" and dm == de), dirs=[dm, de])
    deployed = "C5" if screen["rel"]["shifted"] else "C6"
    res["scale_screen"], res["deployed_set"] = screen, deployed
    res["scale_screen_other_shifted"] = [c for c in C6 if c != "rel" and screen[c]["shifted"]]
    if IDENTITY_ONLY:                      # 規則を当てる前の確かめ (identity と尺度の検査だけ。ΔRR は数えない)
        print(json.dumps(res, indent=1, ensure_ascii=False))
        return
    s1 = json.load(open(ROOT / "experiments/evidence/p078-s1/s1.json"))
    models = pickle.load(open(P / "p078/s1_models.pkl", "rb"))
    # 各組の選んだ腕を当てる
    layers = {"E180_MH": lambda d: d.panel.str.startswith("e180") & d.has_mh, "E180_noMH": lambda d: d.panel.str.startswith("e180") & ~d.has_mh,
              "E180_sibless": lambda d: d.panel.str.startswith("e180") & (d.sib == False), "MB116": lambda d: d.panel == "mb116",  # noqa: E712
              "MB116_nonpep": lambda d: (d.panel == "mb116") & (d.pep == False)}  # noqa: E712
    EV.mkdir(parents=True, exist_ok=True)
    out = {}
    for fs in FSETS:
        ch = s1["chosen"][fs]
        if ch["label"] is None:
            out[fs] = dict(arm="nothing")
            continue
        mdl = models[(fs, ch["label"])]
        Dm = F.in_D.to_numpy()
        s = np.full(len(F), np.nan)
        s[Dm] = mdl.predict_proba(_X(F[Dm], FSETS[fs]))[:, 1]
        zone = np.where(~Dm, "0", np.where(s >= ch["theta"], "P", "E"))
        rn, top_changed = [], []
        for r, z in zip(R, zone):
            L0 = r["lists"]["xf"]
            if z == "P":
                L1 = pin(L0, r["lists"]["pc"], r["lists"]["pc"][0] if r["lists"]["pc"] else None)
            elif z == "E":
                L1 = pin(L0, r["lists"]["base"] + r["lists"]["eng"], r["lists"]["base"][0] if r["lists"]["base"] else None)
            else:
                L1 = L0
            top_changed.append(bool(L1 and L0 and kk(L1[0]) != kk(L0[0])))
            rn.append(rank(rank2(L1, r["lists"]["eng"]), r["truth_key"]))
        G = F.assign(s=s, zone=zone, touched=top_changed, rr0=[1 / x if x else 0.0 for x in r0], rr1=[1 / x if x else 0.0 for x in rn])
        G["d"] = G.rr1 - G.rr0
        lay = {}
        for nm, f in layers.items():
            g = G[f(G)]
            lay[nm] = dict(n_mol=int(len(g)), base_mrr=float(g.rr0.mean()), dmrr=float(g.d.mean()), ci=_boot(g.d.to_numpy()),
                           n_D=int(g.in_D.sum()), zone_P=int((g.zone == "P").sum()), zone_E=int((g.zone == "E").sum()),
                           touched=int(g.touched.sum()), touched_P=int((g.touched & (g.zone == "P")).sum()), touched_E=int((g.touched & (g.zone == "E")).sum()),
                           up=int((g.d > 0).sum()), down=int((g.d < 0).sum()), rescue=int(((g.rr0 < 1) & (g.rr1 == 1)).sum()),
                           break_=int(((g.rr0 == 1) & (g.rr1 < 1)).sum()), d_from_P=float(g.d.where(g.zone == "P", 0).mean()),
                           d_from_E=float(g.d.where(g.zone == "E", 0).mean()),
                           reject_rule=bool(nm in ("E180_sibless", "MB116_nonpep") and g.touched.sum() >= 10 and _boot(g.d.to_numpy())[1] < 0))
        e, mb = G[layers["E180_MH"](G)], G[layers["MB116_nonpep"](G)]
        Df = {str(f): float(f * e.d.mean() + (1 - f) * mb.d.mean()) for f in FS}
        # 線の案の費用 (f 0.40 の混合の分子ごとの ΔRR の SD、n_pub 400)
        f = 0.40
        m1, m2 = f * e.d.mean() + (1 - f) * mb.d.mean(), f * (e.d ** 2).mean() + (1 - f) * (mb.d ** 2).mean()
        sd = float(np.sqrt(max(m2 - m1 ** 2, 0)))
        se = sd / np.sqrt(N_PUB)
        tf = float(f * e.touched.mean() + (1 - f) * mb.touched.mean())
        costs = {str(dl): dict(pass_standard=_phi((dl - 0.003) / se), pass_relaxed=_phi((dl + 0.003) / se)) for dl in DELTAS}
        out[fs] = dict(arm=ch["arm"], label=ch["label"], theta=ch["theta"], layers=lay, D_f=Df,
                       lb_line=dict(sigma_d_f040=sd, se_pub400=se, touched_frac_f040=tf, kubun="小" if tf <= 0.20 else "大", pass_prob=costs))
        G.assign(fs=fs).to_parquet(EV / f"per_molecule_{fs}.parquet", index=False)
    res["arms"] = out
    F.to_parquet(EV / "features_attack.parquet", index=False)
    json.dump(res, open(EV / "s2.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
