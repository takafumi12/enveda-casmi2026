"""PROP-067 LB の外れ (Δ1 −0.017、予測 +0.001 [−0.005, +0.006]) の切り分け。手元の保存物だけを読む (新しい点付け・提出なし)。.venv で動かす。

読むもの: experiments/evidence/p067-judge/per_molecule_main.parquet (J の pair・rr)・experiments/evidence/p067-replay/per_molecule.parquet (攻めの再生)・
          data/processed/p067/gl/<tag>/<set>/{gl_in,gl_out}.json (GL の点と spectrum の装置)・data/processed/p067/eval/cand_meta.parquet・
          data/processed/p003/cand_table.parquet (A v2 の順・式)・data/processed/p042/local/<panel>/.../ice_out.json (cell 15 の ICE の点)・
          data/processed/p033/panels/mb116/{truth,test}.parquet
切り分け:
  (1) 装置 token の層 (gl_runner.instr_token = Orbitrap か QTOF。test は全部 timsTOF = QTOF): J の Δpair・Δrr を panel × token で
  (2) GL の点の分布: 同式群 (≥ 3 本) ごとの生の点の SD・O と FT の Spearman・群の 1 位の一致・z の 1-2 位の差、ICE との相関 (cell 15 の和の相方)
  (3) 下流の固定の閾値: N0F2 (062 の式またぎ、上位 10 本の z の差 ≥ 1.0 で 1 位を替える) を A v2 の上位 10 本に当てた発火数と正誤 (J-np・J-alt)
  (4) MB116 の読み直し (ペプチド・NP・[M+H]+ だけの層、兄弟の層) と、再生での ICE+GL の寄与 (O − noICE、noICE は GL も止まる)
  (5) train の構造の decoy との pair (B1 で線から外した非対称)・記憶の診断の装置別・J-np の MSG 内外・分子ごとの Δrr の SD から LB の paired SE
出力: experiments/evidence/p067-lbgap/lbgap.json
実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p067_lbgap.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import paired_delta_ci  # noqa: E402

P67 = ROOT / "data/processed/p067"
EV = ROOT / "experiments/evidence/p067-lbgap"
TAGS = ("O", "F25_s1", "F50_s1")
ICE = {"e180_400": "data/processed/p042/local/e180_400_ref", "e180_rest1172": "data/processed/p042/local/e180_rest1172_ref",
       "mb116": "data/processed/p042/local/mb116"}


def instr_token(s):
    """gl_runner.instr_token と同じ (family 1 = Orbitrap/FT → Orbitrap、それ以外 → QTOF)。"""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "QTOF"
    t = str(s).lower()
    if "timstof" in t:
        return "QTOF"
    if any(k in t for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr")):
        return "Orbitrap"
    return "QTOF"


def load(tag, s, kind="out"):
    p = P67 / f"gl/{tag}/{s}/gl_{kind}.json"
    assert p.exists(), f"無い: {p}"
    return json.load(open(p))


def dci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m, (lo, hi) = paired_delta_ci(a, b)
    return {"n": int(len(a)), "a": round(float(a.mean()), 4), "d": round(m, 4), "ci": [round(lo, 4), round(hi, 4)],
            "up": int((b > a).sum()), "down": int((b < a).sum())}


# ---------------------------------------------------------------- (1) 装置 token の層
def token_layers():
    items = load("O", "J", "in")
    tok = {}
    for it in items:
        ts = {instr_token(sp.get("instrument")) for sp in it["spectra"]}
        tims = any("timstof" in str(sp.get("instrument")).lower() for sp in it["spectra"])
        tok[it["mid"]] = ("mixed" if len(ts) > 1 else ts.pop()) + ("+tims" if tims else "")
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule_main.parquet")
    pm = pm[pm.set == "J"].copy()
    pm["tok"] = pm.mid.map(tok)
    assert pm.tok.notna().all(), "J の分子に装置が付かない"
    pm["layer"] = np.where(pm.panel.eq("J-alt"), np.where(pm.in_msg.eq(True), "J-alt_msg_in", "J-alt_msg_out"), pm.panel)
    out = {"composition": {}, "delta": {}}
    for (lay, tk), g in pm[pm.tag == "O"].groupby(["layer", "tok"]):
        out["composition"][f"{lay}|{tk}"] = int(len(g))
    for t in TAGS[1:]:
        for lay in sorted(pm.layer.unique()):
            for tk in sorted(pm.tok.unique()):
                for col in ("pair_b1", "rr"):
                    A = pm[(pm.tag == "O") & (pm.layer == lay) & (pm.tok == tk)].set_index("mid")[col].dropna()
                    B = pm[(pm.tag == t) & (pm.layer == lay) & (pm.tok == tk)].set_index("mid")[col].dropna()
                    ix = A.index.intersection(B.index)
                    if len(ix) >= 10:
                        out["delta"][f"{t}|{lay}|{tk}|{col}"] = dci(A[ix], B[ix])
    return out


# ---------------------------------------------------------------- (2) 点の分布
def _formula(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    out = {}
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out[s] = CalcMolFormula(m) if m is not None else None
    return out


def _zs(v):
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def dist_set(s, groups_of, ice=None):
    """groups_of: {mid: [[smiles...] 群...]}。O と各 FT の群ごとの統計の中央値。"""
    G = {t: load(t, s) for t in TAGS}
    rows = []
    for mid, groups in groups_of.items():
        so = G["O"].get(mid) or {}
        for gi, smis in enumerate(groups):
            vo = [so.get(x) for x in smis]
            ok = [i for i, x in enumerate(vo) if x is not None and math.isfinite(x)]
            if len(ok) < 3:
                continue
            o = np.array([vo[i] for i in ok])
            for t in TAGS[1:]:
                sf = G[t].get(mid) or {}
                f = np.array([sf.get(smis[i], np.nan) for i in ok], float)
                if not np.isfinite(f).all():
                    continue
                zo, zf = np.sort(_zs(o))[::-1], np.sort(_zs(f))[::-1]
                r = {"set": s, "mid": mid, "g": gi, "tag": t, "n": len(ok), "sd_o": o.std(), "sd_f": f.std(),
                     "mean_o": o.mean(), "mean_f": f.mean(),
                     "rho": spearmanr(o, f).statistic if o.std() > 0 and f.std() > 0 else np.nan,
                     "top1_same": int(np.argmax(o) == np.argmax(f)),
                     "zgap_o": zo[0] - zo[1], "zgap_f": zf[0] - zf[1]}
                if ice is not None:
                    si = ice.get(mid) or {}
                    iv = np.array([si.get(smis[i], np.nan) for i in ok], float)
                    if np.isfinite(iv).all() and iv.std() > 0:
                        r["rho_ice_o"] = spearmanr(o, iv).statistic if o.std() > 0 else np.nan
                        r["rho_ice_f"] = spearmanr(f, iv).statistic if f.std() > 0 else np.nan
                rows.append(r)
    return rows


def score_dist():
    meta = pd.read_parquet(P67 / "eval/cand_meta.parquet")
    rows = []
    # J: 正解 + B1 decoy (同式) の群 = pair の群
    jm = meta[meta.panel.str.startswith("J-") & meta.role.isin(["truth", "b1"])]
    rows += dist_set("J", {m: [g.smiles.tolist()] for m, g in jm.groupby("mid")})
    # E180・MB116: cell 15 の ICE 候補を式で群に分ける (cell 15 の同式群の z)
    for s, d in ICE.items():
        ins = load("O", s, "in")
        allsm = sorted({c for it in ins for c in it["cands"]})
        fm = _formula(allsm)
        ice = json.load(open(ROOT / d / "kroot/kaggle/working/ice_work/ice_out.json"))
        gof = {}
        for it in ins:
            by = {}
            for c in it["cands"]:
                by.setdefault(fm.get(c), []).append(c)
            gof[it["mid"]] = [v for k, v in by.items() if k is not None]
        rows += dist_set(s, gof, ice)
    d = pd.DataFrame(rows)
    jp = meta[meta.panel.str.startswith("J-")].groupby("mid").panel.first()
    d["panel"] = np.where(d.set == "J", d.mid.map(jp), d.set)
    out = {}
    for (p, t), g in d.groupby(["panel", "tag"]):
        r = {"n_groups": int(len(g)), "n_mol": int(g.mid.nunique()),
             "sd_ratio_median": round(float((g.sd_f / g.sd_o).median()), 3),
             "mean_o": round(float(g.mean_o.mean()), 4), "mean_f": round(float(g.mean_f.mean()), 4),
             "rho_median": round(float(g.rho.median()), 3), "top1_same": round(float(g.top1_same.mean()), 3),
             "zgap_o_median": round(float(g.zgap_o.median()), 3), "zgap_f_median": round(float(g.zgap_f.median()), 3),
             "zgap_ge1_o": round(float((g.zgap_o >= 1).mean()), 3), "zgap_ge1_f": round(float((g.zgap_f >= 1).mean()), 3)}
        if "rho_ice_o" in g and g.rho_ice_o.notna().any():
            r["rho_ice_o_median"] = round(float(g.rho_ice_o.median()), 3)
            r["rho_ice_f_median"] = round(float(g.rho_ice_f.median()), 3)
        out[f"{p}|{t}"] = r
    return out


# ---------------------------------------------------------------- (3) N0F2 の型の発火 (A v2 の上位 10 本)
def n0f2_proxy():
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    un = rdMolStandardize.Uncharger()

    def neu(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return s, True
        try:
            u = un.uncharge(Chem.Mol(m))
        except Exception:
            u = m
        return CalcMolFormula(u), any(a.GetFormalCharge() != 0 for a in u.GetAtoms())

    c = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    c = c[c.in_rerank].sort_values(["qid", "a_pos"])
    G = {t: load(t, "J") for t in TAGS}
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule_main.parquet")
    pm = pm[(pm.set == "J") & (pm.tag == "O")]
    lay = {f"{p}:{m}": ("J-alt_msg_in" if p == "J-alt" and im is True else "J-alt_msg_out" if p == "J-alt" else p)
           for p, m, im in zip(pm.panel, pm.mid, pm.in_msg)}
    res = {}
    for q, g in c.groupby("qid"):
        if q not in lay or lay[q] == "J-e180":
            continue
        mid = q.split(":", 1)[1]
        L = g.smiles.tolist()[:10]
        truth = g.is_truth.tolist()[:10]
        nc = [neu(s) for s in L]
        for t in TAGS:
            sc = G[t].get(mid) or {}
            v = [sc.get(s) for s in L]
            fin = [x is not None and math.isfinite(x) for x in v]
            moved, k = False, None
            if len(L) >= 2 and sum(fin) >= 2:
                xs = np.array([x for x, f in zip(v, fin) if f], float)
                sd = xs.std()
                z = [((x - xs.mean()) / sd if sd > 0 else 0.0) if f else None for x, f in zip(v, fin)]
                gt = [z[i] if fin[i] and not nc[i][1] else None for i in range(len(L))]
                if gt[0] is not None:
                    best = [(gt[i], -i, i) for i in (1, 2) if i < len(L) and nc[i][0] != nc[0][0] and gt[i] is not None]
                    if best:
                        gb, _, k = max(best)
                        moved = gb - gt[0] >= 1.0
            r = res.setdefault(f"{lay[q]}|{t}", {"n": 0, "fired": 0, "to_truth": 0, "from_truth": 0})
            r["n"] += 1
            if moved:
                r["fired"] += 1
                r["to_truth"] += int(truth[k])
                r["from_truth"] += int(truth[0])
    return res


# ---------------------------------------------------------------- (4) MB116 の読み直しと GL の寄与
def replay_layers():
    import importlib.util
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-replay/per_molecule.parquet")
    tr = pd.read_parquet(ROOT / "data/processed/p033/panels/mb116/truth.parquet")
    te = pd.read_parquet(ROOT / "data/processed/p033/panels/mb116/test.parquet", columns=["molecule_id", "adduct"])
    add = te.groupby("molecule_id").adduct.agg(lambda x: set(x))
    from rdkit import Chem, RDConfig
    spec = importlib.util.spec_from_file_location("npscorer", str(Path(RDConfig.RDContribDir) / "NP_Score/npscorer.py"))
    nps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nps)
    model = nps.readNPModel(str(Path(RDConfig.RDContribDir) / "NP_Score/publicnp.model.gz"))
    npv = {}
    for m, s in zip(tr.molecule_id, tr.smiles):
        mol = Chem.MolFromSmiles(s)
        npv[m] = float(nps.scoreMol(mol, model)) if mol is not None else np.nan
    mb = pm[pm.panel == "mb116"].copy()
    mb["np_score"] = mb.molecule_id.map(npv)
    mb["mh_only"] = mb.molecule_id.map(lambda m: add.get(m, set()) == {"[M+H]+"})
    assert mb.np_score.notna().all() and mb.mh_only.notna().all()
    layers = {"all": mb.index == mb.index, "peptide": mb.peptide, "nonpep": ~mb.peptide,
              "np": mb.np_score >= 0.48, "np_nonpep": (mb.np_score >= 0.48) & ~mb.peptide,
              "nonnp": mb.np_score < 0.48, "mh_only": mb.mh_only, "with_mh_minus": ~mb.mh_only,
              "sib": mb.maxsim_train >= 0.7, "nosib": mb.maxsim_train < 0.7}
    out = {"mb116": {}, "moved_mb116": [], "gl_contrib": {}}
    for name, msk in layers.items():
        x = mb[msk]
        out["mb116"][name] = {t: dci(x.rr_O, x[f"rr_{t}"]) for t in ("F25_s1", "F25_s2", "F50_s1")} if len(x) else {}
    mv = mb[mb.rr_O != mb.rr_F25_s1]
    out["moved_mb116"] = [{"mid": m, "rr_O": round(a, 3), "rr_F25_s1": round(b, 3), "peptide": bool(p), "np_score": round(n, 2),
                           "mh_only": bool(h), "maxsim_train": round(float(s), 2)}
                          for m, a, b, p, n, h, s in zip(mv.molecule_id, mv.rr_O, mv.rr_F25_s1, mv.peptide, mv.np_score, mv.mh_only, mv.maxsim_train)]
    for p, g in pm.groupby("panel"):
        out["gl_contrib"][p] = {"ice_gl_on_vs_off (O − noICE)": dci(g["rr_O:noICE"], g.rr_O),
                                "F25_s1 − O": dci(g.rr_O, g.rr_F25_s1)}
    return out


# ---------------------------------------------------------------- (5) train の構造の decoy・記憶の診断の token・J-np の MSG・LB の SE
def extra():
    def pair(t, ds):
        ds = [d for d in ds if d is not None and np.isfinite(d)]
        return float(np.mean([t > d for d in ds])) if t is not None and ds else np.nan

    meta = pd.read_parquet(P67 / "eval/cand_meta.parquet")
    meta = meta[meta.panel.str.startswith("J-")]
    G = {t: load(t, "J") for t in TAGS}
    pm = pd.read_parquet(ROOT / "experiments/evidence/p067-judge/per_molecule_main.parquet")
    jm = pm[(pm.set == "J") & (pm.tag == "O")].set_index("mid")
    rows = []
    for mid, g in meta.groupby("mid"):
        t = g[g.role == "truth"].smiles.iloc[0]
        for tag, gl in G.items():
            sc = gl.get(mid) or {}
            rows.append({"mid": mid, "tag": tag, "panel": g.panel.iloc[0],
                         "tr": pair(sc.get(t), [sc.get(x) for x in g[g.role == "tr"].smiles]),
                         "av2_train": pair(sc.get(t), [sc.get(x) for x in g[(g.role == "av2") & g.in_train].smiles]),
                         "av2_nontrain": pair(sc.get(t), [sc.get(x) for x in g[(g.role == "av2") & ~g.in_train].smiles])})
    d = pd.DataFrame(rows)
    d["layer"] = np.where(d.panel.eq("J-alt"), np.where(d.mid.map(jm.in_msg).eq(True), "J-alt_msg_in", "J-alt_msg_out"), d.panel)
    out = {"train_decoy_pair": {}, "mem_token": {}, "jnp_by_msg": {}, "lb_se": {}}
    for col in ("tr", "av2_train", "av2_nontrain"):
        for lay in sorted(d.layer.unique()):
            for tag in TAGS[1:]:
                A = d[(d.tag == "O") & (d.layer == lay)].set_index("mid")[col].dropna()
                B = d[(d.tag == tag) & (d.layer == lay)].set_index("mid")[col].dropna()
                ix = A.index.intersection(B.index)
                if len(ix) >= 10:
                    out["train_decoy_pair"][f"{col}|{lay}|{tag}"] = dci(A[ix], B[ix])
    items = load("O", "mem", "in")
    tk = {it["mid"]: ("timsTOF" if "timstof" in str(it["spectra"][0].get("instrument")).lower() else instr_token(it["spectra"][0].get("instrument")))
          for it in items}
    mm = pm[pm.set == "mem"].copy()
    mm["tok"] = mm.mid.map(tk)
    for tag in TAGS[1:]:
        for (p, t), g in mm[mm.tag == "O"].groupby(["panel", "tok"]):
            A = g.set_index("mid").pair_b1.dropna()
            B = mm[mm.tag == tag].set_index("mid").pair_b1.reindex(A.index)
            if len(A) >= 10:
                out["mem_token"][f"{tag}|{p}|{t}"] = dci(A, B)
    jn = pm[(pm.set == "J") & (pm.panel == "J-np")]
    for im in (True, False):
        for col in ("pair_b1", "rr"):
            A = jn[(jn.tag == "O") & (jn.in_msg == im)].set_index("mid")[col].dropna()
            B = jn[jn.tag == "F25_s1"].set_index("mid")[col].reindex(A.index)
            if len(A):
                out["jnp_by_msg"][f"in_msg={im}|{col}"] = dci(A, B)
    # 分子ごとの Δrr の SD → public ~400 分子の paired SE (予測は 0.005 を仮置きしていた)
    a = pm[(pm.set == "J") & (pm.tag == "O")].set_index(["panel", "mid"]).rr
    b = pm[(pm.set == "J") & (pm.tag == "F25_s1")].set_index(["panel", "mid"]).rr
    x = (b - a).dropna()
    for p in ("J-np", "J-alt"):
        v = x.loc[p]
        out["lb_se"][p] = {"n": int(len(v)), "sd": round(float(v.std()), 4), "frac_moved": round(float((v != 0).mean()), 3),
                           "se_400": round(float(v.std() / 20), 4)}
    rp = pd.read_parquet(ROOT / "experiments/evidence/p067-replay/per_molecule.parquet")
    for p, g in rp.groupby("panel"):
        v = g.rr_F25_s1 - g.rr_O
        out["lb_se"][p] = {"n": int(len(v)), "sd": round(float(v.std()), 4), "frac_moved": round(float((v != 0).mean()), 3),
                           "se_400": round(float(v.std() / 20), 4)}
    return out


def main():
    EV.mkdir(parents=True, exist_ok=True)
    out = {"token": token_layers(), "dist": score_dist(), "n0f2_proxy": n0f2_proxy(), "replay": replay_layers(), "extra": extra()}
    (EV / "lbgap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
