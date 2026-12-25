"""PROP-078 段 1: 分子ごとの調停 (PubChem の 1 位と engine の 1 位のどちらを 1 位に守るか) の規則を、攻めでも計算できる共通の特徴だけで
自前系統の J-alt で作り、hash で分けた読む側で読む。規則と読み方は experiments/evidence/p078-prereg/rules.json (ledger p078-prereg)。

起点は PROP-043 gate 0b の表 (data/processed/p043/g0b_features.parquet)。足すのは R1 の 1 位の SMILES と、list の順の Tanimoto (sim1o・sim5o)。
  stage features: R1 の 1 位を p043_g0b と同じ手順で作り直し、Tanimoto を足す → data/processed/p078/s1_features.parquet
  stage run     : T-alt で学習 → J-alt の選ぶ側で格子から 1 腕 → 読む側で読む → experiments/evidence/p078-s1/s1.json
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p078_s1.py --stage features|run
"""
from __future__ import annotations

import argparse, hashlib, json, os, pickle, sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
P = ROOT / "data/processed"
OUT_D = P / "p078"
OUT_E = ROOT / "experiments/evidence/p078-s1"
RULES = ROOT / "experiments/evidence/p078-prereg/rules.json"
C6 = ["lib_max", "rel", "log_pop", "logwin", "sim1o", "sim5o"]
C5 = ["lib_max", "log_pop", "logwin", "sim1o", "sim5o"]
FSETS = {"C6": C6, "C5": C5}
THETAS = [round(0.05 * i, 2) for i in range(1, 20)]
MIN_PROM, N_BOOT, FS = 20, 2000, (0.25, 0.40, 0.52)


def _fp(smi):
    from rdkit import Chem, DataStructs  # noqa: F401
    from rdkit.Chem import rdFingerprintGenerator
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)


def tanimoto_o(pc0, eng_list):
    """PubChem の 1 位と engine の list の 1 位 / 1-5 位の最大 (ECFP4 2048、list の順)。攻め (p078_s2) も同じ関数を使う"""
    from rdkit import DataStructs
    f0 = _fp(pc0)
    fs = [_fp(s) for s in eng_list[:5]]
    if f0 is None or not fs or fs[0] is None:
        s1 = np.nan
    else:
        s1 = float(DataStructs.TanimotoSimilarity(f0, fs[0]))
    v = [DataStructs.TanimotoSimilarity(f0, f) for f in fs if f is not None] if f0 is not None else []
    return s1, (float(max(v)) if v else np.nan)


def _set_rows(name):
    import lightgbm as lgb
    from p043_g0b import SETS, D17
    from casmi.pubchem_rank import rank_pubchem
    tab, qdir, use = SETS[name]
    q17 = pd.read_parquet(D17 / f"{tab}_q.parquet")
    q17 = q17[q17["set"].isin(use)]
    a = pd.read_parquet(D17 / f"{tab}_a.parquet").sort_values(["qid", "pos"])
    pc = pd.read_parquet(D17 / f"{tab}_pc.parquet")
    feats = json.load(open(ROOT / "experiments/evidence/p017-g0/features.json"))["frozen"]["pc"]
    boosters = [lgb.Booster(model_file=str(P / f"p017/ranker/r1_m50_s{s}.txt")) for s in range(5)]
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key", "smiles"]).drop_duplicates("key").set_index("key").smiles
    a_g = {k: v for k, v in a.groupby("qid")}
    pc_g = {k: v for k, v in pc.groupby("qid")}
    rows = []
    for qid in q17.index:
        al, g = a_g.get(qid), pc_g.get(qid)
        d = dict(ext=name, qid=qid)
        if g is not None and len(g):
            cd = rank_pubchem(g.drop(columns=["is_truth"]).reset_index(drop=True), boosters, feats, m=50)
            if not cd.empty:
                top = cd.iloc[0]
                own = al["key"].tolist()[:5] if al is not None else []
                own_smi = [pool.get(k) for k in own]
                assert all(isinstance(s, str) for s in own_smi), (qid, "自前の候補の SMILES が pool に無い")
                s1, s5 = tanimoto_o(top["smiles"], own_smi)
                d.update(pc0_key=top["key"], pc0_smiles=top["smiles"], sim1o=s1, sim5o=s5,
                         pc0_truth_re=bool(top["key"] in set(g.loc[g["is_truth"], "key"])))
        rows.append(d)
    print(f"[p078 s1] {name}: {len(rows)} 分子", flush=True)
    return rows


def features():
    from multiprocessing import Pool
    from p043_g0b import SETS
    g0b = pd.read_parquet(P / "p043/g0b_features.parquet")
    with Pool(min(4, int(os.environ.get("CASMI_MAX_WORKERS", "4")))) as pool:
        parts = pool.map(_set_rows, list(SETS))
    add = pd.DataFrame([r for p in parts for r in p])
    df = g0b.merge(add, on=["ext", "qid"], how="left", validate="one_to_one")
    assert len(df) == len(g0b)
    D = df[df.in_D]
    # identity control: 作り直した R1 の 1 位が正解か = g0b の pc0_is_truth (全行)
    bad = (D.pc0_truth_re.astype(bool) != D.pc0_is_truth.astype(bool)).sum()
    assert bad == 0, f"R1 の 1 位が g0b と {bad} 行で違う"
    for c in C6:
        v = D[c]
        assert v.notna().mean() > 0.9 and v.nunique() > 1, (c, "特徴が欠けている/定数 (配線切れの疑い)")
    OUT_D.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_D / "s1_features.parquet", index=False)
    print("[p078 s1] features", df.shape, "D", len(D), "sim の欠け", float(D.sim1o.isna().mean()), flush=True)


def side_of(qid):
    return "choose" if int(hashlib.md5(("p078:" + qid).encode()).hexdigest()[:12], 16) / 16 ** 12 < 0.5 else "read"


def _per_mol(full, mask, st="J-alt"):
    """分子ごとに 3 抽出の Δrr を平均 (J-np は t0 だけ)。mask = PubChem を守る行"""
    sub = full[full.set == st].copy()
    sub["d"] = np.where(mask[full.set == st], sub.rr_prom, sub.rr_base) - sub.rr_base
    return sub.groupby("qid")["d"].mean()


def _boot(x, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _counts(sub, prom):
    b, p = sub.rr_base.to_numpy(), sub.rr_prom.to_numpy()
    p = np.where(prom, p, b)
    n_ext = sub.ext.nunique()
    c = dict(protect_pc=float(prom.sum() / n_ext), break_=float(((b == 1) & (p < 1)).sum() / n_ext),
             rescue=float(((b < 1) & (p == 1)).sum() / n_ext), down_small=float(((p < b) & (b < 1)).sum() / n_ext),
             up_small=float(((p > b) & (p < 1)).sum() / n_ext))
    return c


def run():
    from sklearn.linear_model import LinearRegression
    from p043_g0b import _model, _X, _oof, _auc, _logit, QUIRK_NUM, QUIRK_CAT
    rules = json.load(open(RULES))
    assert rules["prop"] == "PROP-078"
    df = pd.read_parquet(OUT_D / "s1_features.parquet")
    df["y_out"], df["y_pc"] = df.y.astype(int), df.pc0_is_truth.fillna(False).astype(int)
    df["side"] = [side_of(q) if s == "J-alt" else s for q, s in zip(df.qid, df.set)]
    T = df[(df.set == "T-alt") & df.in_D].reset_index(drop=True)
    full = df[df.set != "T-alt"].reset_index(drop=True)
    inD = full.in_D.to_numpy()
    levels = {c: sorted(T[c].astype(str).value_counts().loc[lambda s: s >= 10].index) for c in QUIRK_CAT}
    res = dict(n=dict(T_alt_D=int(len(T)), **{f"{s}:{x}": int(len(g)) for (s, x), g in full[full.set == "J-alt"].groupby(["side", "ext"])}),
               n_mol={s: int(g.qid.nunique()) for s, g in full.groupby("side")})
    models, scores = {}, {}
    for fs, cols in FSETS.items():
        for lab in ("out", "pc"):
            m = _model().fit(_X(T, cols), T[f"y_{lab}"].to_numpy())
            models[(fs, lab)] = m
            s = np.full(len(full), np.nan)
            s[inD] = m.predict_proba(_X(full[inD], cols))[:, 1]
            scores[(fs, lab)] = s
    # 格子: 選ぶ側で選ぶ (全分子、D の外は 0)
    grid, chosen = {}, {}
    for fs in FSETS:
        arms = [("nothing", None, None)] + [(f"{lab}@{th:.2f}", lab, th) for lab in ("out", "pc") for th in THETAS]
        tab = []
        for name, lab, th in arms:
            mask = np.zeros(len(full), bool) if lab is None else (inD & (np.nan_to_num(scores[(fs, lab)], nan=-1) >= th))
            pm = _per_mol(full, mask)
            side = full[full.set == "J-alt"].drop_duplicates("qid").set_index("qid").side.reindex(pm.index)
            row = dict(arm=name, label=lab, theta=th)
            for sd in ("choose", "read"):
                sub = full[(full.set == "J-alt") & (full.side == sd)]
                row[f"{sd}_dmrr"] = float(pm[side == sd].mean())
                row[f"{sd}_protect_pc"] = float(mask[(full.set == "J-alt").to_numpy() & (full.side == sd).to_numpy()].sum() / sub.ext.nunique())
            tab.append(row)
        tab = pd.DataFrame(tab)
        ok = tab[(tab.arm == "nothing") | (tab.choose_protect_pc >= MIN_PROM)]
        best = ok.sort_values(["choose_dmrr", "theta"], ascending=[False, False], na_position="last").iloc[0]
        if best.choose_dmrr <= 0:
            best = tab[tab.arm == "nothing"].iloc[0]
        grid[fs] = tab.to_dict("records")
        chosen[fs] = dict(arm=best.arm, label=best.label, theta=None if best.theta is None or pd.isna(best.theta) else float(best.theta))
    res["grid"], res["chosen"] = grid, chosen
    # 読む: 各組の選んだ腕
    read = {}
    for fs in FSETS:
        ch = chosen[fs]
        if ch["label"] is None:
            read[fs] = dict(arm="nothing", note="選ぶ側の最大が 0 以下 → 何もしない")
            continue
        s = scores[(fs, ch["label"])]
        mask = inD & (np.nan_to_num(s, nan=-1) >= ch["theta"])
        pm = _per_mol(full, mask)
        side = full[full.set == "J-alt"].drop_duplicates("qid").set_index("qid").side.reindex(pm.index)
        out = {}
        for sd in ("choose", "read", "all"):
            x = pm if sd == "all" else pm[side == sd]
            out[sd] = dict(n_mol=int(len(x)), dmrr=float(x.mean()), ci=_boot(x))
        out["opposite_sign"] = bool(np.sign(out["choose"]["dmrr"]) * np.sign(out["read"]["dmrr"]) < 0)
        out["reading"] = "all" if out["opposite_sign"] else "read"
        jr = full[(full.set == "J-alt") & (full.side == "read")]
        mr = mask[((full.set == "J-alt") & (full.side == "read")).to_numpy()]
        out["base_mrr_read"] = float(jr.groupby("qid").rr_base.mean().mean())
        out["counts_read"] = _counts(jr, mr)
        # 判別の力 (読む側の D)
        jd = jr.assign(dec=mr)[jr.in_D.to_numpy()]
        better = np.where(jd.rr_prom > jd.rr_base, 1, np.where(jd.rr_base > jd.rr_prom, 0, -1))
        acc = {}
        for yv, nm in ((0, "pool_in"), (1, "pool_out")):
            k = (jd.y.to_numpy() == yv) & (better >= 0)
            acc[nm] = dict(n=int(k.sum()) / jd.ext.nunique(), acc=float((jd.dec.to_numpy()[k].astype(int) == better[k]).mean()) if k.any() else None,
                           protect_pc_rate=float(jd.dec.to_numpy()[jd.y.to_numpy() == yv].mean()))
        out["accuracy_read_D"] = acc
        sr = s[((full.set == "J-alt") & (full.side == "read")).to_numpy()]
        kk = jr.in_D.to_numpy()
        out["auc_read"] = dict(label=_auc(jr[f"y_{ch['label']}"].to_numpy()[kk], sr[kk]),
                               pool_out=_auc(jr.y.to_numpy()[kk], sr[kk]))
        # 癖を除いた残差の AUC (g0b の L1b と同じ作り)
        cols = FSETS[fs]
        oof_T = _oof(_X(T, cols), T[f"y_{ch['label']}"].to_numpy())
        reg = LinearRegression().fit(_X(T, QUIRK_NUM, QUIRK_CAT, levels), _logit(oof_T))
        jrD = jr[kk]
        resid = _logit(sr[kk]) - reg.predict(_X(jrD, QUIRK_NUM, QUIRK_CAT, levels))
        out["auc_read"]["resid_pool_out"] = _auc(jrD.y.to_numpy(), resid)
        out["auc_read"]["resid_label"] = _auc(jrD[f"y_{ch['label']}"].to_numpy(), resid)
        # D_J(f)
        pmr = pm[side == "read"]
        yq = jr.drop_duplicates("qid").set_index("qid").y.reindex(pmr.index)
        out["D_J_f"] = {str(f): float(f * pmr[yq == 1].mean() + (1 - f) * pmr[yq == 0].mean()) for f in FS}
        out["per_layer_read"] = {nm: dict(n_mol=int((yq == v).sum()), dmrr=float(pmr[yq == v].mean())) for v, nm in ((0, "pool_in"), (1, "pool_out"))}
        # J-np (記述だけ)
        jn = full[full.set == "J-np"]
        mn = mask[(full.set == "J-np").to_numpy()]
        pn = _per_mol(full, mask, "J-np")
        out["jnp"] = dict(n_mol=int(len(pn)), dmrr=float(pn.mean()), ci=_boot(pn), base_mrr=float(jn.rr_base.mean()), **_counts(jn, mn))
        out["coef"] = dict(zip(cols, map(float, models[(fs, ch["label"])][-1].coef_[0])))
        read[fs] = out
    res["read"] = read
    # 単独特徴の AUC (読む側の D、向きつき)
    jr = full[(full.set == "J-alt") & (full.side == "read") & full.in_D]
    res["auc_single_read"] = {c: dict(auc_pool_out=_auc(jr.y, jr[c].fillna(jr[c].median())), auc_pc=_auc(jr.y_pc, jr[c].fillna(jr[c].median())))
                              for c in C6}
    OUT_E.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT_E / "s1.json", "w"), indent=1, ensure_ascii=False)
    pickle.dump({k: v for k, v in models.items()}, open(OUT_D / "s1_models.pkl", "wb"))
    sc = full[["ext", "qid", "set", "side", "in_D", "y_out", "y_pc", "rr_base", "rr_prom"] + C6].copy()
    for (fs, lab), s in scores.items():
        sc[f"s_{fs}_{lab}"] = s
    sc.to_parquet(OUT_E / "s1_scores.parquet", index=False)
    summ = {fs: {k: read[fs].get(k) for k in ("read", "choose", "all", "reading", "counts_read", "accuracy_read_D", "auc_read", "D_J_f", "jnp")}
            for fs in FSETS}
    print(json.dumps(dict(chosen=chosen, read=summ), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "run"], required=True)
    a = ap.parse_args()
    features() if a.stage == "features" else run()
