"""PROP-062 2 段目 (G0-1b): E180 の攻めの list を物差しに、上位 10 本を全部点付けし直した GL で N0F2 (主) と N0F1 (副) を読む。

    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p062_g01.py [--check]

線 (p062-g01-prereg で固定): 主 = N0F2 の ΣΔRR (E180 の GL の届く 408) > 0。拒否権 3 つ = MB116 非ペプチドの ΣΔRR ≥ −1.0 /
E180 の兄弟なし層 (PROP-048 の tc_max < 0.7) の ΣΔRR ≥ 0 / 1 位の正解を下げた分子数 (E180 届く + MB116 非ペプチド) ≤ 2。
配線 G0-0: 基準の順位 = p059 per_molecule と全分子一致、点付けし直した点と元の gl_out の重なりの差の中央値 ≤ 0.003。
--check: G0-0 と件数だけ (ΔRR は数えない)。
入力: data/processed/p062/g01/<panel>/gl_work/gl_out.json (scripts/p062_g01_gl.py)・p059 の再生・p048 の兄弟の表
出力: experiments/evidence/p062-g01/{g01.json, bands.csv, per_molecule.parquet, check.json}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p062_g0a as g0a  # noqa: E402  (chem・zfin・apply_form・list_rank・rr_of・band を共用)
from casmi.metric import rdkit_version_ok  # noqa: E402

G01 = ROOT / "data/processed/p062/g01"
EV = ROOT / "experiments/evidence/p062-g01"
PANELS = ("mb116", "e180_400", "e180_rest1172")
FORMS = ("F2", "F1")                       # F2 が主 (事前に決定)、F1 は副
LINE_V1, LINE_V2, LINE_V3 = -1.0, 0.0, 2


def load():
    from p047_analyze import is_peptide
    tm = pd.read_parquet(ROOT / "data/processed/p048/tasks_meta.parquet")
    sib = pd.read_parquet(ROOT / "data/processed/p048/sib.parquet")
    tm = tm[tm.panel == "E180"].merge(sib, on="k")
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))
    per_ref = pd.read_csv(ROOT / "experiments/evidence/p059-local/per_molecule.csv")
    ref = dict(zip(per_ref.molecule_id, per_ref.rank_mf))
    mols, diffs = [], []
    for panel in PANELS:
        w = ROOT / f"data/processed/p059/local/{panel}/kroot/kaggle/working"
        tdir = "mb116" if panel == "mb116" else "e180_all1572"
        fin = pd.read_parquet(w / "p059_variants.parquet")
        fin = dict(zip(*fin[fin.variant == "A+p4+q1q2+mf"][["molecule_id", "smiles"]].T.values))
        diag = pd.read_parquet(w / "p059_diag.parquet").set_index("molecule_id")
        gl_old = json.load(open(w / "gl_work/gl_out.json"))
        gl_new = json.load(open(G01 / panel / "gl_work/gl_out.json"))
        v4 = pd.read_parquet(ROOT / f"data/processed/p046/replay/{panel}/p046_variants.parquet")
        v4 = dict(zip(*v4[v4.variant == "A+p4:v4"][["molecule_id", "smiles"]].T.values))
        eng = json.load(open(w / "eng_lists.json"))
        truth = pd.read_parquet(ROOT / f"data/processed/p033/panels/{tdir}/truth.parquet").set_index("molecule_id")
        for mid, s in fin.items():
            go = {k: v for k, v in (gl_old.get(str(mid)) or {}).items() if v is not None}
            gn = {k: v for k, v in (gl_new.get(str(mid)) or {}).items() if v is not None}
            for k in set(go) & set(gn):
                diffs.append(abs(go[k] - gn[k]))
            L = [x for x in s.split(";") if x and x != "CCO"]
            F = [x for x in str(diag.at[mid, "fused_new"]).split(";") if x][:25]
            d = diag.loc[mid]
            ik_of = dict(zip(d.cands.split(";"), d.cand_mi.split(";")))
            vs = [x for x in str(v4.get(mid, "")).split(";") if x and x != "CCO"]
            e = eng.get(str(mid)) or {}
            fsc = g0a.fuse2_scores(vs, e["smiles"], e["keys"], ik_of)[1] if e.get("smiles") else {}
            pep = is_peptide(Chem.MolFromSmiles(truth.at[mid, "smiles"])) if panel == "mb116" else False
            mols.append(dict(panel="mb116" if panel == "mb116" else "e180", mid=mid, L=L, F=F, reach=bool(go),
                             gl_old=go, gl=gn, fsc=fsc, tk=truth.at[mid, "key"], pep=pep,
                             sib=bool(is_sib.get(mid, False)) if panel != "mb116" else None, ref=ref[mid]))
    return mols, np.array(diffs)


def glt_n0(L, gl):
    """N0: 上位 10 本の素の点を分子の中で z (電荷つき・欠測は NaN)。"""
    n = len(L)
    out = np.full(n, np.nan)
    top = list(range(min(10, n)))
    z = g0a.zfin(np.array([gl.get(L[i], np.nan) for i in top], float))
    for k, i in enumerate(top):
        out[i] = np.nan if g0a.chem(L[i])["charged"] else z[k]
    return out


def run_form(form, L, gl, fsc):
    """最終 list (= 同式の GL の後) に形を当てた新しい SMILES の list。F1 の融合の点 = 候補の fsc (§2.2、G0-1a と同じ)。"""
    n = len(L)
    neu = [g0a.chem(s)["neu"] for s in L]
    charged = np.array([g0a.chem(s)["charged"] for s in L])
    glt = glt_n0(L, gl)
    score = np.array([fsc.get(s, np.nan) for s in L], float)
    score = np.nan_to_num(score, nan=np.nanmin(score) if np.isfinite(score).any() else 0.0)
    o = g0a.apply_form(form, list(range(n)), score, glt, neu, charged)
    return [L[i] for i in o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    assert rdkit_version_ok()
    EV.mkdir(parents=True, exist_ok=True)
    mols, diffs = load()
    uniq = sorted({x for m in mols for x in m["L"] + m["F"]})
    with Pool(int(os.environ.get("CASMI_MAX_WORKERS", "8"))) as pool:
        for x, k in zip(uniq, pool.map(g0a._key_raw, uniq, chunksize=64)):
            g0a._key_cache[x] = k
    for m in mols:
        m["rank0"] = g0a.list_rank(m["L"], m["tk"])
    reach = [m for m in mols if m["reach"]]
    cov = [np.mean([s in m["gl"] for s in m["L"][:10]]) for m in reach]
    chk = dict(rank_identity_mismatch=int(sum(m["rank0"] != m["ref"] for m in mols)),
               n_reach={p: sum(m["panel"] == p for m in reach) for p in ("e180", "mb116")},
               score_diff_overlap=dict(n=int(len(diffs)), median=float(np.median(diffs)), p99=float(np.quantile(diffs, 0.99)),
                                       max=float(diffs.max())),
               frac_top10_scored=float(np.mean(cov)),
               n_sib_reach=int(sum(bool(m["sib"]) for m in reach if m["panel"] == "e180")),
               n_nosib_reach=int(sum(m["sib"] is False for m in reach if m["panel"] == "e180")))
    chk["g00_pass"] = bool(chk["rank_identity_mismatch"] == 0 and chk["score_diff_overlap"]["median"] <= 0.003)
    json.dump(chk, open(EV / "check.json", "w"), indent=1)
    print(json.dumps(chk))
    assert chk["rank_identity_mismatch"] == 0, "基準の順位が p059 と不一致"
    assert chk["frac_top10_scored"] > 0.95, "上位 10 本の点付けが欠けている"
    if a.check:
        return
    rows = []
    for m in mols:
        row = dict(panel=m["panel"], molecule_id=m["mid"], pep=m["pep"], sib=m["sib"], reach=m["reach"], rank0=m["rank0"])
        fr = g0a.list_rank(m["F"], m["tk"])
        row["rank0_noGL19"] = fr
        for f in FORMS:
            if m["reach"]:
                r = g0a.list_rank(run_form(f, m["L"], m["gl"], m["fsc"]), m["tk"])
                rn = g0a.list_rank(run_form(f, m["F"], m["gl"], m["fsc"]), m["tk"])        # noGL19 (記述)
                ro = g0a.list_rank(run_form(f, m["L"], m["gl_old"], m["fsc"]), m["tk"])    # 元の点 (点のある候補だけ、記述)
            else:
                r, rn, ro = m["rank0"], fr, m["rank0"]
            row[f"N0{f}"] = g0a.rr_of(r) - g0a.rr_of(m["rank0"])
            row[f"rank_N0{f}"] = r
            row[f"N0{f}_noGL19"] = g0a.rr_of(rn) - g0a.rr_of(fr)
            row[f"N0{f}_oldscore"] = g0a.rr_of(ro) - g0a.rr_of(m["rank0"])
        rows.append(row)
    pm = pd.DataFrame(rows)
    e = pm[(pm.panel == "e180") & pm.reach]
    mb = pm[pm.panel == "mb116"]
    mbn, mbp = mb[~mb.pep], mb[mb.pep]
    res = {}
    for f in FORMS:
        c = f"N0{f}"
        dem = int(((e.rank0 == 1) & (e[c] < 0)).sum() + ((mbn.rank0 == 1) & (mbn[c] < 0)).sum())
        r = dict(e180_reach=dict(n=len(e), sum_drr=float(e[c].sum()), n_up=int((e[c] > 0).sum()), n_down=int((e[c] < 0).sum()),
                                 dmrr=float(e[c].mean())),
                 e180_sib=float(e[e.sib == True][c].sum()), e180_nosib=float(e[e.sib == False][c].sum()),  # noqa: E712
                 mb116_nonpep=float(mbn[c].sum()), mb116_pep=float(mbp[c].sum()), mb116_all=float(mb[c].sum()),
                 demoted_rank1=dem,
                 noGL19=dict(e180=float(e[f"{c}_noGL19"].sum()), mb116_nonpep=float(mbn[f"{c}_noGL19"].sum())),
                 oldscore=dict(e180=float(e[f"{c}_oldscore"].sum()), mb116_nonpep=float(mbn[f"{c}_oldscore"].sum())),
                 n_mol_drr_differs_old_vs_new=int((e[c] != e[f"{c}_oldscore"]).sum()))
        rng = np.random.default_rng(62)
        d = e[c].to_numpy()
        bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(2000)]
        r["e180_ci95_sum"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        r["veto"] = dict(V1_mb116_nonpep=r["mb116_nonpep"] >= LINE_V1, V2_e180_nosib=r["e180_nosib"] >= LINE_V2,
                         V3_demoted=dem <= LINE_V3)
        r["main_line"] = r["e180_reach"]["sum_drr"] > 0
        r["pass"] = bool(chk["g00_pass"] and r["main_line"] and all(r["veto"].values()))
        res[f] = r
    bt = pd.concat([g0a.bands_table(e, [f"N0{f}" for f in FORMS], "e180_reach"),
                    g0a.bands_table(mbn, [f"N0{f}" for f in FORMS], "mb116_nonpep"),
                    g0a.bands_table(mbp, [f"N0{f}" for f in FORMS], "mb116_pep")])
    bt.to_csv(EV / "bands.csv", index=False)
    pm.to_parquet(EV / "per_molecule.parquet", index=False)
    out = dict(primary="N0F2", g00=chk, arms=res, verdict_primary_pass=res["F2"]["pass"])
    json.dump(out, open(EV / "g01.json", "w"), indent=1, default=float)
    print(json.dumps({f: dict(sum=res[f]["e180_reach"]["sum_drr"], veto=res[f]["veto"], pass_=res[f]["pass"]) for f in FORMS},
                     default=str))


if __name__ == "__main__":
    main()
