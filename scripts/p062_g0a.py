"""PROP-062 G0-1a (CPU): GLACIER の点を式をまたいで使う 9 arm (揃え方 N0/N1/N2 × 形 F1/F2/F3) の ΣΔRR。

    scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p062_g0a.py [--check]

主 (線、p062-prereg で固定): J-alt (PROP-003 の A v2 上位 25 + 同式の GL) の MSG 外で、構造の 2-fold で arm を選び
もう片方で読む手続きの ΣΔRR > 0 (点推定)。補助: 位置の層の得・損、p1/p2・a*・a・a′、攻めの list (点のある候補だけ)。
--check: identity と入力の件数だけを出し、arm の採点はしない (数える前の配線確認用)。
入力: data/processed/p062/g0a/gl_entropy.parquet (scripts/p062_g0a_gl.py)・data/processed/p003/*・p059/p046 の再生
出力: experiments/evidence/p062-g0a/{g0a.json, arms.csv, bands.csv, per_molecule.parquet, check.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier"))
from casmi.metric import official_key, rdkit_version_ok, strip_stereo_smiles  # noqa: E402
import gl_fuse  # noqa: E402  (攻めと同じ rerank_multi・_z)

RDLogger.DisableLog("rdApp.*")
P003 = ROOT / "data/processed/p003"
G0A = ROOT / "data/processed/p062/g0a"
EV = ROOT / "experiments/evidence/p062-g0a"
K = 25
TOP = 10                 # 揃え方の z と F1 の範囲
LAM_F1, DELTA_F2, Q_F3 = 0.5, 1.0, 0.25
RIDGE_ALPHA = 1.0
ALIGNS, FORMS = ("N0", "N1", "N2"), ("F1", "F2", "F3")
ARMS = [(n, f) for n in ALIGNS for f in FORMS]
COST_N = {"N0": 0, "N2": 1, "N1": 2}      # 安い順 (§3.2)
COST_F = {"F3": 0, "F2": 1, "F1": 2}      # 動く範囲の狭い順
TIE_RR = 0.5
N_NULL, SEED = 2000, 62
_UNCH = rdMolStandardize.Uncharger()
_HAL = {"F", "Cl", "Br", "I"}


# ------------------------------------------------------------------------------------------------ 化学 ----------
_chem_cache: dict = {}


def chem(smi: str) -> dict:
    """生の式 (攻めの _form2 と同じ CalcMolFormula)・中性化した式・電荷の残り・組成の特徴。"""
    if smi in _chem_cache:
        return _chem_cache[smi]
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        d = dict(raw=smi, neu=smi, charged=True, feat=None)
    else:
        try:
            u = _UNCH.uncharge(Chem.Mol(m))
        except Exception:
            u = m
        charged = any(a.GetFormalCharge() != 0 for a in u.GetAtoms())
        mh = Chem.AddHs(u)
        cnt = {}
        for a in mh.GetAtoms():
            cnt[a.GetSymbol()] = cnt.get(a.GetSymbol(), 0) + 1
        heavy = sum(v for k, v in cnt.items() if k != "H")
        hal = sum(cnt.get(x, 0) for x in _HAL)
        dbe = cnt.get("C", 0) + 1 + cnt.get("N", 0) / 2 - (cnt.get("H", 0) + hal) / 2
        feat = [heavy, cnt.get("N", 0), cnt.get("O", 0), cnt.get("S", 0) + cnt.get("P", 0), hal, dbe]
        d = dict(raw=CalcMolFormula(m), neu=CalcMolFormula(u), charged=charged, feat=feat)
    _chem_cache[smi] = d
    return d


def fold_of(key: str) -> int:
    return int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2


# ------------------------------------------------------------------------------------------- 揃え方・形 ---------
def zfin(x: np.ndarray) -> np.ndarray:
    """有限の値だけで z (gl_fuse._z と同じ標本 SD)。欠測は NaN のまま (形が欠測として扱う)。"""
    z = np.asarray(gl_fuse._z([v if np.isfinite(v) else None for v in x]), float)
    z[~np.isfinite(x)] = np.nan
    if np.isfinite(x).sum() < 2:
        z[:] = np.nan
    return z


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = RIDGE_ALPHA):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    A = Xs.T @ Xs + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xs.T @ (y - y.mean()))
    return dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), b=float(y.mean()))


def ridge_pred(c: dict, X: np.ndarray) -> np.ndarray:
    return ((X - np.array(c["mu"])) / np.array(c["sd"])) @ np.array(c["w"]) + c["b"]


def apply_form(form, order, score, glt, neu, charged):
    """order: 位置 → 候補 index (同式の GL の後の基準)。score・glt・neu・charged は候補 index で引く配列。
    glt = 揃えた GL (欠測 NaN、電荷つきは呼び出し側で NaN)。新しい order を返す。"""
    o = list(order)
    n = len(o)
    if form == "F1":
        m = min(TOP, n)
        top = o[:m]
        zs = zfin(np.array([score[i] for i in top], float))
        zs = np.nan_to_num(zs, nan=0.0)
        g = np.array([glt[i] for i in top], float)
        c = {i: zs[k] + LAM_F1 * (g[k] if np.isfinite(g[k]) else 0.0) for k, i in enumerate(top)}
        queues: dict = {}
        for i in top:
            queues.setdefault(neu[i], []).append(i)
        new = []
        while len(new) < m:
            heads = [(c[q[0]], -top.index(q[0]), f) for f, q in queues.items() if q]
            _, _, f = max(heads)
            new.append(queues[f].pop(0))
        return new + o[m:]
    if n < 2:
        return o
    t = o[0]
    if charged[t] or not np.isfinite(glt[t]):
        return o
    if form == "F2":
        cands = [(glt[o[k]], -k, k) for k in (1, 2) if k < n and neu[o[k]] != neu[t]
                 and not charged[o[k]] and np.isfinite(glt[o[k]])]
        if not cands:
            return o
        gbest, _, k = max(cands)
        if gbest - glt[t] >= DELTA_F2:
            c = o.pop(k)
            o.insert(0, c)
        return o
    if form == "F3":
        s = o[1]
        if neu[s] == neu[t] or charged[s] or not np.isfinite(glt[s]):
            return o
        if FIRE_F3(t, s) and glt[s] > glt[t]:
            o[0], o[1] = s, t
        return o
    raise ValueError(form)


FIRE_F3 = None   # (top1, top2) → 僅差か (panel ごとに差し替え)


_key_cache: dict = {}


def mkey(s):
    """= dedupe_candidates + rank_of_truth の key (stereo 除去 → official_key)。重いので SMILES ごとに memo。"""
    if s not in _key_cache:
        ss = strip_stereo_smiles(s)
        _key_cache[s] = official_key(ss) if ss else None
    return _key_cache[s]


def _key_raw(s):
    ss = strip_stereo_smiles(s)
    return official_key(ss) if ss else None


def list_rank(smis, tk) -> int:
    """casmi.metric の dedupe_candidates (25 本) → rank_of_truth と同じ順位 (25 位の外は 26)。"""
    seen, r = set(), 0
    for s in smis:
        k = mkey(s)
        if k is None or k in seen:
            continue
        seen.add(k); r += 1
        if k == tk:
            return r
        if r == K:
            break
    return K + 1


def rr_of(rank: int) -> float:
    return 1.0 / rank if 1 <= rank <= K else 0.0


def band(rank: int) -> str:
    return "1" if rank == 1 else "2" if rank == 2 else "3-10" if rank <= 10 else "11-25" if rank <= 25 else "out"


# ------------------------------------------------------------------------------------------------ J-alt ---------
def load_jalt():
    ct = pd.read_parquet(P003 / "cand_table.parquet")
    ct = ct[(ct.panel == "J-alt") & ct.in_rerank].sort_values(["qid", "a_pos"])
    mm = pd.read_parquet(P003 / "mol_msg.parquet").set_index("qid")
    mt = pd.read_parquet(P003 / "mol_table.parquet").set_index("qid")
    gl = pd.read_parquet(G0A / "gl_entropy.parquet")
    gmain = {(q, p): s for q, p, v, s in zip(gl.qid, gl.pidx, gl.variant, gl.sim) if v == "main"}
    gdec = {(q, p): s for q, p, v, s in zip(gl.qid, gl.pidx, gl.variant, gl.sim) if v == "decoy"}
    mols = []
    for qid, g in ct.groupby("qid", sort=True):
        smis = g.smiles.tolist()
        ch = [chem(s) for s in smis]
        truth = g.is_truth.to_numpy()
        tkey = g.key[g.is_truth].iloc[0] if truth.any() else None
        glm = np.array([gmain.get((qid, p), np.nan) for p in g.pidx], float)
        gld = np.array([gdec.get((qid, p), np.nan) if ds == "outside" else np.nan
                        for p, ds in zip(g.pidx, g.decoy_src)], float)
        mols.append(dict(qid=qid, score=g.a_score.to_numpy(float), truth=truth, key=tkey,
                         raw=[c["raw"] for c in ch], neu=[c["neu"] for c in ch],
                         charged=np.array([c["charged"] for c in ch]), feat=[c["feat"] for c in ch],
                         gl=glm, gl_dec=gld, in_msg=bool(mm.at[qid, "in_msg"]), nn_band=str(mm.at[qid, "nn_band"]),
                         rank_p003=int(mt.at[qid, "rank"]),
                         fold=fold_of(tkey if tkey is not None else qid)))
    return mols


def base_order(m) -> list:
    """攻めの状態: A の順に同式の GL (λ 1.0) を当てる (top_n 25)。GL が無い分子は A の順のまま。"""
    n = len(m["score"])
    idx = [str(i) for i in range(n)]
    if not np.isfinite(m["gl"]).any():
        return list(range(n))
    gd = {str(i): (float(v) if np.isfinite(v) else None) for i, v in enumerate(m["gl"])}
    return gl_fuse.rerank_multi(idx, None, list(m["score"]), m["raw"], [gd], [1.0], top_n=K)


def truth_rank(order, truth) -> int:
    for r, i in enumerate(order[:K], 1):
        if truth[i]:
            return r
    return K + 1


def aligned(m, order, align, coef, sigma_pool):
    """候補 index → 揃えた GL (上位 TOP の外・欠測・電荷つきは NaN)。"""
    n = len(m["gl"])
    out = np.full(n, np.nan)
    top = order[:TOP]
    g = m["gl"]
    if align == "N0":
        z = zfin(np.array([g[i] for i in top], float))
    elif align == "N2":
        X = np.array([m["feat"][i] if m["feat"][i] is not None else [np.nan] * 6 for i in top], float)
        ok = np.isfinite(X).all(1)
        pred = np.full(len(top), np.nan)
        if ok.any():
            pred[ok] = ridge_pred(coef, X[ok])
        z = zfin(np.array([g[i] for i in top], float) - pred)
    elif align == "N1":
        mu = {}
        for i in range(n):                         # 同じ式の候補の decoy (list の外) の点の平均
            if np.isfinite(m["gl_dec"][i]):
                mu.setdefault(m["neu"][i], []).append(m["gl_dec"][i])
        z = np.array([(g[i] - np.mean(mu[m["neu"][i]])) / sigma_pool if m["neu"][i] in mu and np.isfinite(g[i])
                      else np.nan for i in top], float)
    else:
        raise ValueError(align)
    for k, i in enumerate(top):
        out[i] = np.nan if m["charged"][i] else z[k]
    return out


def jalt_run(check: bool):
    mols = load_jalt()
    chk = {}
    # identity: A の順の正解の順位 = PROP-003 の mol_table.rank
    mis = [m["qid"] for m in mols if truth_rank(list(range(len(m["score"]))), m["truth"])
           != (m["rank_p003"] if 1 <= m["rank_p003"] <= K else K + 1)]
    chk["jalt_identity_mismatch"] = len(mis)
    chk["jalt_n_mol"] = len(mols)
    reach = [m for m in mols if np.isfinite(m["gl"]).any()]
    chk["jalt_reach"] = len(reach)
    chk["jalt_msg_out"] = sum(not m["in_msg"] for m in mols)
    chk["jalt_msg_out_reach"] = sum(not m["in_msg"] for m in reach)
    chk["frac_gl_finite_in_reach"] = float(np.mean(np.concatenate([np.isfinite(m["gl"]) for m in reach])))
    chk["frac_dec_finite_in_reach"] = float(np.mean(np.concatenate([np.isfinite(m["gl_dec"]) for m in reach])))
    assert len(mis) == 0, f"A の順の正解順位が PROP-003 と不一致: {mis[:5]}"
    assert len(reach) > 500, "GL の届く分子が少なすぎる (読み込み失敗の疑い)"
    for m in mols:
        m["order0"] = base_order(m)
        m["rank0"] = truth_rank(m["order0"], m["truth"])
    # σ_pool (N1): (分子, 式) の decoy の点の SD を式をまたいでプール (正解は見ない)
    num = den = 0.0
    for m in reach:
        byf = {}
        for i, v in enumerate(m["gl_dec"]):
            if np.isfinite(v):
                byf.setdefault(m["neu"][i], []).append(v)
        for vs in byf.values():
            if len(vs) >= 2:
                num += (len(vs) - 1) * np.var(vs, ddof=1); den += len(vs) - 1
    sigma_pool = math.sqrt(num / den) if den > 0 else float("nan")
    chk["sigma_pool"] = sigma_pool
    assert np.isfinite(sigma_pool) and sigma_pool > 0
    # N2 の係数: fold ごとに、もう片方の fold の候補 (上位 25、点が有限) で ridge (正解は見ない)
    coefs = {}
    for f in (0, 1):
        X, y = [], []
        for m in reach:
            if m["fold"] == f:
                continue
            for i, v in enumerate(m["gl"]):
                if np.isfinite(v) and m["feat"][i] is not None:
                    X.append(m["feat"][i]); y.append(v)
        coefs[f] = ridge_fit(np.array(X, float), np.array(y, float))
    Xa, ya = [], []
    for m in reach:
        for i, v in enumerate(m["gl"]):
            if np.isfinite(v) and m["feat"][i] is not None:
                Xa.append(m["feat"][i]); ya.append(v)
    coef_all = ridge_fit(np.array(Xa, float), np.array(ya, float))
    # F3 の僅差の閾値: 届く分子のうち 1-2 位の (中性の) 式が違う分子の score 差の下位 25% (正解は見ない)
    gaps = [m["score"][m["order0"][0]] - m["score"][m["order0"][1]] for m in reach
            if len(m["order0"]) > 1 and m["neu"][m["order0"][0]] != m["neu"][m["order0"][1]]]
    thr = float(np.quantile(gaps, Q_F3))
    chk["f3_gap_threshold"] = thr
    chk["f3_n_diff_formula_top2"] = len(gaps)
    if check:
        return chk, None, None, coef_all
    global FIRE_F3
    rows = []
    for m in mols:
        base = dict(qid=m["qid"], in_msg=m["in_msg"], nn_band=m["nn_band"], fold=m["fold"], rank0=m["rank0"],
                    reach=bool(np.isfinite(m["gl"]).any()))
        sc = m["score"]
        FIRE_F3 = lambda t, s, sc=sc: (sc[t] - sc[s]) <= thr  # noqa: E731
        for a in ALIGNS:
            glt = aligned(m, m["order0"], a, coefs[1 - m["fold"]] if a == "N2" else None, sigma_pool) \
                if base["reach"] else np.full(len(sc), np.nan)
            for f in FORMS:
                o = apply_form(f, m["order0"], sc, glt, m["neu"], m["charged"]) if base["reach"] else m["order0"]
                r = truth_rank(o, m["truth"])
                base[f"{a}{f}"] = rr_of(r) - rr_of(m["rank0"])
                base[f"rank_{a}{f}"] = r
        rows.append(base)
    pm = pd.DataFrame(rows)
    aux = jalt_aux(mols, reach, coefs, sigma_pool, thr)
    return chk, pm, aux, coef_all


def jalt_aux(mols, reach, coefs, sigma_pool, thr):
    """機序の補助 (MSG 外): 形ごとの発火の上限集合 (GL を見ない) の p1・p2・a*、揃え方ごとの a・a′・式またぎ/同式の対の正答率。"""
    out = {}
    msgout = [m for m in reach if not m["in_msg"]]
    for f in FORMS:
        n = n1 = n2 = 0
        for m in msgout:
            o, nu, chg = m["order0"], m["neu"], m["charged"]
            if len(o) < 2 or chg[o[0]]:
                continue
            if f == "F3":
                fire = nu[o[1]] != nu[o[0]] and not chg[o[1]] and (m["score"][o[0]] - m["score"][o[1]]) <= thr
                ch = [1]
            elif f == "F2":
                ch = [k for k in (1, 2) if k < len(o) and nu[o[k]] != nu[o[0]] and not chg[o[k]]]
                fire = bool(ch)
            else:
                ch = [k for k in range(1, min(TOP, len(o))) if nu[o[k]] != nu[o[0]]]
                fire = bool(ch)
            if not fire:
                continue
            n += 1
            n1 += int(m["rank0"] == 1)
            n2 += int(m["rank0"] - 1 in ch)
        p1, p2 = (n1 / n, n2 / n) if n else (float("nan"), float("nan"))
        out[f] = dict(n_fire_superset=n, p1=p1, p2=p2, a_star=p1 / (p1 + p2) if (p1 + p2) > 0 else float("nan"))
    for a in ALIGNS:
        win = tot = winp = totp = cross = crosst = same = samet = 0
        for m in msgout:
            o = m["order0"]
            glt = aligned(m, o, a, coefs[1 - m["fold"]] if a == "N2" else None, sigma_pool)
            r0 = m["rank0"]
            if r0 > TOP:
                continue
            t = o[r0 - 1]
            if not np.isfinite(glt[t]):
                continue
            if r0 in (2, 3) and m["neu"][o[0]] != m["neu"][t] and np.isfinite(glt[o[0]]):
                tot += 1; win += int(glt[t] > glt[o[0]])
            if r0 == 1:
                ch = [glt[o[k]] for k in (1, 2) if k < len(o) and m["neu"][o[k]] != m["neu"][t] and np.isfinite(glt[o[k]])]
                if ch:
                    totp += 1; winp += int(glt[t] > max(ch))
            for i in o[:TOP]:
                if i == t or not np.isfinite(glt[i]):
                    continue
                if m["neu"][i] != m["neu"][t]:
                    crosst += 1; cross += int(glt[t] > glt[i])
                else:
                    samet += 1; same += int(m["gl"][t] > m["gl"][i])
        out[a] = dict(a=win / tot if tot else float("nan"), n_a=tot, a_prime=winp / totp if totp else float("nan"),
                      n_a_prime=totp, pair_acc_cross=cross / crosst if crosst else float("nan"), n_pair_cross=crosst,
                      pair_acc_same_raw=same / samet if samet else float("nan"), n_pair_same=samet)
    return out


# --------------------------------------------------------------------------------------------- 手続き ----------
def procedure(D: np.ndarray, fold: np.ndarray, arms: list) -> tuple[float, list]:
    """D: (分子, arm) の ΔRR。fold で選び、もう片方で読む。返り値: 手続きの ΣΔRR、選んだ arm (fold 0 で選んだもの, fold 1 で選んだもの)。"""
    total, picked = 0.0, []
    for f in (0, 1):
        s = D[fold == f].sum(0)
        best = s.max()
        near = [k for k in range(len(arms)) if best - s[k] < TIE_RR]
        k = min(near, key=lambda k: (COST_N[arms[k][0]], COST_F[arms[k][1]]))
        picked.append(k)
        total += D[fold != f, k].sum()
    return float(total), picked


def jalt_judge(pm: pd.DataFrame) -> dict:
    out = {}
    names = [f"{a}{f}" for a, f in ARMS]
    for layer, msk in (("msg_out", ~pm.in_msg), ("msg_in", pm.in_msg)):
        sub = pm[msk]
        D = sub[names].to_numpy(float)
        fold = sub.fold.to_numpy()
        val, picked = procedure(D, fold, ARMS)
        rng = np.random.default_rng(SEED)
        null = []
        for _ in range(N_NULL):
            s = rng.choice([-1.0, 1.0], size=len(sub))
            null.append(procedure(D * s[:, None], fold, ARMS)[0])
        null = np.array(null)
        arms = {}
        for k, nm in enumerate(names):
            d = D[:, k]
            bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(1000)]
            arms[nm] = dict(sum_drr=float(d.sum()), n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                            sum_up=float(d[d > 0].sum()), sum_down=float(d[d < 0].sum()),
                            ci95_sum=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))])
        out[layer] = dict(n_mol=int(len(sub)), n_reach=int(sub.reach.sum()), mrr_base=float(sub.rank0.map(rr_of).mean()),
                          procedure_sum_drr=val, picked=[names[k] for k in picked],
                          null_pass_rate=float((null > 0).mean()), null_q95=float(np.quantile(null, 0.95)), arms=arms)
    out["line_pass"] = bool(out["msg_out"]["procedure_sum_drr"] > 0)
    return out


def bands_table(pm: pd.DataFrame, names, tag) -> pd.DataFrame:
    rows = []
    for nm in names:
        for b, g in pm.groupby(pm.rank0.map(band)):
            d = g[nm]
            rows.append(dict(set=tag, arm=nm, band=b, n_mol=len(g), sum_up=float(d[d > 0].sum()), n_up=int((d > 0).sum()),
                             sum_down=float(d[d < 0].sum()), n_down=int((d < 0).sum()), sum_drr=float(d.sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- 攻めの list ---------
def fuse2_scores(vs, es, ek, ik_of):
    """cell 19 の fuse2 (PROP-059) を、主 rdkit の key (p059_diag の cand_mi) で再現して {SMILES: 点} と順を返す。"""
    ALPHA, KRR = 0.6, 3.0
    sc, smi_of = {}, {}
    for cands, w in ((vs, 1.0), (es, ALPHA)):
        seen = set()
        for s in cands:
            ik = ik_of.get(s)
            if not ik:
                continue
            k = (ik, comp(s))
            if k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + w / (KRR + len(seen))
            smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:80]
    return [smi_of[k] for k in order], {smi_of[k]: sc[k] for k in order}


_comp_cache: dict = {}


def comp(s):
    if s not in _comp_cache:
        m = Chem.MolFromSmiles(s)
        cnt = {}
        if m is not None:
            for a in m.GetAtoms():
                if a.GetSymbol() != "H":
                    cnt[a.GetSymbol()] = cnt.get(a.GetSymbol(), 0) + 1
        _comp_cache[s] = tuple(sorted(cnt.items())) if m is not None else None
    return _comp_cache[s]


def attack_run(coef_all: dict, check: bool):
    from p047_analyze import is_peptide
    per_ref = pd.read_csv(ROOT / "experiments/evidence/p059-local/per_molecule.csv")
    ref = dict(zip(per_ref.molecule_id, per_ref.rank_mf))
    out_rows, chk = [], {}
    mols = []
    for panel, tdir in (("mb116", "mb116"), ("e180_400", "e180_all1572"), ("e180_rest1172", "e180_all1572")):
        w = ROOT / f"data/processed/p059/local/{panel}/kroot/kaggle/working"
        fin = pd.read_parquet(w / "p059_variants.parquet")
        fin = dict(zip(*fin[fin.variant == "A+p4+q1q2+mf"][["molecule_id", "smiles"]].T.values))
        v4 = pd.read_parquet(ROOT / f"data/processed/p046/replay/{panel}/p046_variants.parquet")
        v4 = dict(zip(*v4[v4.variant == "A+p4:v4"][["molecule_id", "smiles"]].T.values))
        eng = json.load(open(w / "eng_lists.json"))
        diag = pd.read_parquet(w / "p059_diag.parquet").set_index("molecule_id")
        gl = json.load(open(w / "gl_work/gl_out.json"))
        truth = pd.read_parquet(ROOT / f"data/processed/p033/panels/{tdir}/truth.parquet").set_index("molecule_id")
        n_fuse_ok = n_fuse = 0
        for mid, s in fin.items():
            L = [x for x in s.split(";") if x and x != "CCO"]
            d = diag.loc[mid]
            ik_of = dict(zip(d.cands.split(";"), d.cand_mi.split(";")))
            vs = [x for x in str(v4.get(mid, "")).split(";") if x and x != "CCO"]
            e = eng.get(str(mid)) or {}
            fsc = {}
            if e.get("smiles"):
                fl, fsc = fuse2_scores(vs, e["smiles"], e["keys"], ik_of)
                n_fuse += 1
                n_fuse_ok += int(fl == [x for x in str(d.fused_new).split(";") if x])
            g = gl.get(str(mid), {}) or {}
            g = {k: v for k, v in g.items() if v is not None}
            tk = truth.at[mid, "key"]
            pep = is_peptide(Chem.MolFromSmiles(truth.at[mid, "smiles"])) if panel == "mb116" else False
            mols.append(dict(panel="mb116" if panel == "mb116" else "e180", mid=mid, L=L, fsc=fsc, gl=g, tk=tk, pep=pep))
        chk[f"{panel}_fuse2_identity"] = [n_fuse_ok, n_fuse]
        assert n_fuse_ok >= 0.99 * n_fuse, f"{panel}: fuse2 の再現が一致しない {n_fuse_ok}/{n_fuse}"
    # key を並列で先に作る (MB116 のペプチドは tautomer の正規化が重い)。形は同じ SMILES の並べ替えだけ
    import os
    from multiprocessing import Pool
    uniq = sorted({x for m in mols for x in m["L"]} - set(_key_cache))
    with Pool(int(os.environ.get("CASMI_MAX_WORKERS", "8"))) as pool:
        for x, k in zip(uniq, pool.map(_key_raw, uniq, chunksize=64)):
            _key_cache[x] = k
    # 基準の順位の identity
    mis = 0
    for m in mols:
        m["rank0"] = list_rank(m["L"], m["tk"])
        mis += int(m["rank0"] != ref[m["mid"]])
    chk["attack_rank_identity_mismatch"] = mis
    assert mis == 0, f"攻めの基準の順位が p059 per_molecule と {mis} 分子で不一致"
    reach = [m for m in mols if m["gl"]]
    chk["attack_reach"] = {p: sum(m["panel"] == p for m in reach) for p in ("mb116", "e180")}
    thr = {}
    for p in ("mb116", "e180"):
        gaps = []
        for m in reach:
            if m["panel"] != p or len(m["L"]) < 2:
                continue
            a, b = m["L"][0], m["L"][1]
            if chem(a)["neu"] != chem(b)["neu"] and a in m["fsc"] and b in m["fsc"]:
                gaps.append(m["fsc"][a] - m["fsc"][b])
        thr[p] = float(np.quantile(gaps, Q_F3)) if gaps else float("nan")
        chk[f"attack_f3_threshold_{p}"] = [thr[p], len(gaps)]
    if check:
        return chk, None, None
    global FIRE_F3
    for m in mols:
        L = m["L"]
        n = len(L)
        neu = [chem(s)["neu"] for s in L]
        charged = np.array([chem(s)["charged"] for s in L])
        score = np.array([m["fsc"].get(s, np.nan) for s in L], float)
        glr = np.array([m["gl"].get(s, np.nan) for s in L], float)
        row = dict(panel=m["panel"], molecule_id=m["mid"], pep=m["pep"], reach=bool(m["gl"]), rank0=m["rank0"])
        FIRE_F3 = lambda t, s, sc=score, th=thr[m["panel"]]: bool(np.isfinite(sc[t]) and np.isfinite(sc[s]) and sc[t] - sc[s] <= th)  # noqa: E731
        order = list(range(n))
        for a in ("N0", "N2"):
            glt = np.full(n, np.nan)
            if m["gl"]:
                top = order[:TOP]
                gv = np.array([glr[i] for i in top], float)
                if a == "N2":
                    X = np.array([chem(L[i])["feat"] or [np.nan] * 6 for i in top], float)
                    ok = np.isfinite(X).all(1)
                    pr = np.full(len(top), np.nan)
                    if ok.any():
                        pr[ok] = ridge_pred(coef_all, X[ok])
                    gv = gv - pr
                z = zfin(gv)
                for k, i in enumerate(top):
                    glt[i] = np.nan if charged[i] else z[k]
            for f in FORMS:
                if m["gl"]:
                    sc = np.nan_to_num(score, nan=np.nanmin(score) if np.isfinite(score).any() else 0.0)
                    o = apply_form(f, order, sc, glt, neu, charged)
                    r = list_rank([L[i] for i in o], m["tk"])
                else:
                    r = m["rank0"]
                row[f"{a}{f}"] = rr_of(r) - rr_of(m["rank0"])
        out_rows.append(row)
    pa = pd.DataFrame(out_rows)
    names = [f"{a}{f}" for a in ("N0", "N2") for f in FORMS]
    summ = {}
    for tag, msk in (("e180_reach", (pa.panel == "e180") & pa.reach), ("mb116_all", pa.panel == "mb116"),
                     ("mb116_nonpep", (pa.panel == "mb116") & ~pa.pep), ("mb116_pep", (pa.panel == "mb116") & pa.pep)):
        sub = pa[msk]
        summ[tag] = dict(n_mol=int(len(sub)), mrr_base=float(sub.rank0.map(rr_of).mean()),
                         arms={nm: dict(sum_drr=float(sub[nm].sum()), n_up=int((sub[nm] > 0).sum()),
                                        n_down=int((sub[nm] < 0).sum())) for nm in names})
    # p1/p2 (GL を見ない発火の上限集合、点のある候補だけ) は E180 の届く分子と MB116 非ペプチドで
    for tag, msk in (("e180_reach", lambda m: m["panel"] == "e180" and m["gl"]),
                     ("mb116_nonpep", lambda m: m["panel"] == "mb116" and not m["pep"] and m["gl"])):
        res = {}
        for f in FORMS:
            n = n1 = n2 = 0
            for m in mols:
                if not msk(m) or len(m["L"]) < 2:
                    continue
                L = m["L"]
                nu = [chem(s)["neu"] for s in L]
                if f == "F3":
                    a, b = L[0], L[1]
                    fire = nu[1] != nu[0] and a in m["fsc"] and b in m["fsc"] and m["fsc"][a] - m["fsc"][b] <= thr[m["panel"]]
                    ch = [1]
                elif f == "F2":
                    ch = [k for k in (1, 2) if k < len(L) and nu[k] != nu[0]]
                    fire = bool(ch)
                else:
                    ch = [k for k in range(1, min(TOP, len(L))) if nu[k] != nu[0]]
                    fire = bool(ch)
                if not fire:
                    continue
                n += 1; n1 += int(m["rank0"] == 1); n2 += int(m["rank0"] - 1 in ch)
            p1, p2 = (n1 / n, n2 / n) if n else (float("nan"), float("nan"))
            res[f] = dict(n_fire_superset=n, p1=p1, p2=p2, a_star=p1 / (p1 + p2) if (p1 + p2) > 0 else float("nan"))
        summ[f"p1p2_{tag}"] = res
    return chk, pa, summ


# ------------------------------------------------------------------------------------------------ main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    assert rdkit_version_ok()
    EV.mkdir(parents=True, exist_ok=True)
    chk, pm, aux, coef_all = jalt_run(a.check)
    chk2, pa, summ = attack_run(coef_all, a.check)
    chk.update(chk2)
    chk["n2_coef_all"] = coef_all
    json.dump(chk, open(EV / "check.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(chk, ensure_ascii=False, default=float)[:3000])
    if a.check:
        return
    judge = jalt_judge(pm)
    names = [f"{x}{y}" for x, y in ARMS]
    bt = pd.concat([bands_table(pm[~pm.in_msg], names, "jalt_msg_out"),
                    bands_table(pa[(pa.panel == "e180") & pa.reach], [f"{x}{y}" for x in ("N0", "N2") for y in FORMS], "e180_reach"),
                    bands_table(pa[(pa.panel == "mb116") & ~pa.pep], [f"{x}{y}" for x in ("N0", "N2") for y in FORMS], "mb116_nonpep")])
    bt.to_csv(EV / "bands.csv", index=False)
    pm.to_parquet(EV / "per_molecule.parquet", index=False)
    pa.to_parquet(EV / "per_molecule_attack.parquet", index=False)
    rows = [dict(layer=ly, arm=nm, **v) for ly in ("msg_out", "msg_in") for nm, v in judge[ly]["arms"].items()]
    pd.DataFrame(rows).drop(columns=["ci95_sum"]).to_csv(EV / "arms.csv", index=False)
    res = dict(judge=judge, aux_jalt_msg_out=aux, attack=summ, check=chk)
    json.dump(res, open(EV / "g0a.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(line_pass=judge["line_pass"], procedure=judge["msg_out"]["procedure_sum_drr"],
                          picked=judge["msg_out"]["picked"], null_pass=judge["msg_out"]["null_pass_rate"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
