"""PROP-057: test の中の類縁ネットワークで最終 list を並べ直す (正解を使わない部品)。

gate と提出 NB で同じ文字列を使う。依存は numpy と rdkit だけ (NB の主プロセスでは名前 casmi が攻めの engine に
取られているので import しない)。前処理 pp_v1 と adduct の質量表は src/casmi/spectra.py・pool.py の写し。

流れ (p057-prereg で固定):
  1. 分子ごとに spectrum を前処理 (pp_v1 → precursor − 0.5 Da 以下の peak だけ)、中性質量 M = adduct ごとの中央値
  2. 中性質量差が修飾の表 (26 種、符号つき) に合う分子の組を先に選び、同じ mode・同じ adduct の spectrum の組の
     modified cosine (0.02 Da、貪欲割り当て、一致 peak >= 5) の最大を w とする
  3. 辺 = w >= 0.7 の組、1 分子あたり w の大きい順に <= 5 本
  4. 候補 c の S_net = max_j w_ij · max_r π_r · Tanimoto(c, d_jr) · 1[分子式の差 = 修飾の分子式]、
     d_jr = 近傍 j の並べ替え前の上位 3、π = 1, 1/2, 1/3
  5. s' = −log(位置) + λ·S_net (λ = 2)、同点は元の順。1 回だけ (反復しない)
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# ---- 固定値 (p057-prereg) ----
REL_MIN, PREC_MARGIN, TOP_K = 0.01, 2.0, 128     # pp_v1
PREC_CUT = 0.5                                     # precursor − 0.5 Da より上の peak は使わない
FRAG_TOL = 0.02
MIN_MATCH = 5
W_MIN = 0.7
K_MAX = 5
MASS_TOL_DA, MASS_TOL_PPM = 0.005, 10.0
ISO_MIN = 0.5
TOPK_EVID = 3
PIS = (1.0, 1.0 / 2, 1.0 / 3)
LAM = 2.0

PROTON, ELECTRON, H2O = 1.007276467, 0.000548580, 18.010564684
ADDUCT_SHIFT = {
    "[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O, "[M+Na]+": 22.989769 - ELECTRON, "[M+K]+": 38.963707 - ELECTRON,
    "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - H2O, "[M+CH2O2-H]-": 44.998203,
    "[M+Cl]-": 34.968853 + ELECTRON,
}
_MONO = {"C": 12.0, "H": 1.00782503207, "O": 15.99491461956, "N": 14.0030740048, "S": 31.97207100, "P": 30.97376163}
MOD_FORMULAS = ["H2", "CH2", "O", "H2O", "CO", "C2H4", "CH2O", "O2", "C2H2O", "CO2", "C2H4O", "C3H4O", "C5H8",
                "SO3", "HPO3", "C3H2O3", "C5H8O4", "C6H10O4", "C9H6O2", "C7H4O4", "C6H10O5", "C9H6O3",
                "C6H8O6", "C10H8O3", "C12H20O9", "C12H20O10"]
_FTOK = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(f: str) -> Counter:
    f = re.sub(r"[+-]\d*$", "", f or "")
    c = Counter()
    for el, n in _FTOK.findall(f):
        c[el] += int(n) if n else 1
    return c


MODS = [(f, sum(_MONO[e] * n for e, n in parse_formula(f).items()), parse_formula(f)) for f in MOD_FORMULAS]
MOD_MASS = np.array([m for _, m, _ in MODS])


# ---- spectrum ----
def prep_spectrum(mz, it, prec):
    """pp_v1 (相対 1% 未満・precursor + 2 Da 超を除去 → 上位 128 → √強度) → precursor − 0.5 Da 以下だけ。"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    if np.isfinite(prec):
        ok &= mz <= prec + PREC_MARGIN
    mz, it = mz[ok], it[ok]
    if len(it):
        keep = it >= REL_MIN * it.max()
        mz, it = mz[keep], it[keep]
        if len(it) > TOP_K:
            sel = np.argpartition(-it, TOP_K - 1)[:TOP_K]
            mz, it = mz[sel], it[sel]
        o = np.argsort(mz, kind="stable")
        mz, it = mz[o], np.sqrt(it[o])
    return cut_precursor(mz, it, prec)


def cut_precursor(mz, w, prec):
    """前処理済み (pp_v1) の peak から precursor − 0.5 Da より上を除く。"""
    mz = np.asarray(mz, np.float64)
    w = np.asarray(w, np.float64)
    if np.isfinite(prec):
        k = mz <= prec - PREC_CUT
        mz, w = mz[k], w[k]
    return mz, w


def modcos(a, b):
    """a, b = (mz, w, prec)。modified cosine (ずれ = a の precursor − b の precursor も許す)。→ (score, 一致 peak 数)。"""
    (ma, wa, pa), (mb, wb, pb) = a, b
    if len(ma) == 0 or len(mb) == 0:
        return 0.0, 0
    d = ma[:, None] - mb[None, :]
    hit = (np.abs(d) <= FRAG_TOL) | (np.abs(d - (pa - pb)) <= FRAG_TOL)
    i, j = np.nonzero(hit)
    if len(i) == 0:
        return 0.0, 0
    prod = wa[i] * wb[j]
    o = np.argsort(-prod, kind="stable")
    ua, ub, s, n = set(), set(), 0.0, 0
    for k in o:
        x, y = i[k], j[k]
        if x in ua or y in ub:
            continue
        ua.add(x); ub.add(y); s += prod[k]; n += 1
    return float(s / (np.linalg.norm(wa) * np.linalg.norm(wb))), n


def mol_mass(precs, adducts):
    v = [p - ADDUCT_SHIFT[a] for p, a in zip(precs, adducts) if a in ADDUCT_SHIFT and np.isfinite(p)]
    return float(np.median(v)) if v else float("nan")


def pair_w(si, sj):
    """分子 i, j の spectrum の list [(mz, w, prec, adduct, mode)] → 同じ mode・同じ adduct の組の最大 modified cosine
    (一致 peak >= MIN_MATCH の組だけ)。該当なしは 0。"""
    best = 0.0
    for a in si:
        for b in sj:
            if a[3] != b[3] or a[4] != b[4]:
                continue
            s, n = modcos(a[:3], b[:3])
            if n >= MIN_MATCH and s > best:
                best = s
    return best


def mass_matches(Mi, Mj):
    """ΔM = Mi − Mj が表に合う (修飾 idx, 符号) の list。|ΔM| < ISO_MIN は空。"""
    if not (np.isfinite(Mi) and np.isfinite(Mj)):
        return []
    d = Mi - Mj
    if abs(d) < ISO_MIN:
        return []
    tol = max(MASS_TOL_DA, MASS_TOL_PPM * 1e-6 * max(Mi, Mj))
    idx = np.nonzero(np.abs(np.abs(d) - MOD_MASS) <= tol)[0]
    return [(int(m), 1 if d > 0 else -1) for m in idx]


def build_graph(mids, spectra, masses, w_min=W_MIN, k_max=K_MAX, table=True, max_dm=200.0, keep_all_w=False):
    """mids: 分子 id の list、spectra[mid] = [(mz, w, prec, adduct, mode)]、masses[mid] = M。
    table=True: 質量差が表に合う組だけ (主)。table=False: ISO_MIN <= |ΔM| <= max_dm の全組 (C-nomass、分子式の一致なし)。
    返り値: edges[mid] = [(j, w, matches)] (w 降順、<= k_max)、info (組の数など)。keep_all_w なら表に合う全組の w も返す。"""
    n = len(mids)
    M = np.array([masses[m] for m in mids], float)
    cand_pairs = []
    for a in range(n):
        if not np.isfinite(M[a]):
            continue
        d = M[a] - M[a + 1:]
        ok = np.isfinite(d) & (np.abs(d) >= ISO_MIN)
        if table:
            tol = np.maximum(MASS_TOL_DA, MASS_TOL_PPM * 1e-6 * np.maximum(M[a], M[a + 1:]))
            hit = np.abs(np.abs(d)[:, None] - MOD_MASS[None, :]) <= tol[:, None]
            ok &= hit.any(1)
        else:
            ok &= np.abs(d) <= max_dm
        for b in np.nonzero(ok)[0] + a + 1:
            cand_pairs.append((a, int(b)))
    allw = {}
    nbr = {m: [] for m in mids}
    for a, b in cand_pairs:
        w = pair_w(spectra[mids[a]], spectra[mids[b]])
        allw[(mids[a], mids[b])] = w
        if w >= w_min:
            ma = mass_matches(M[a], M[b]) if table else []
            mb = [(m, -s) for m, s in ma]
            nbr[mids[a]].append((mids[b], w, ma))
            nbr[mids[b]].append((mids[a], w, mb))
    edges = {m: sorted(v, key=lambda t: -t[1])[:k_max] for m, v in nbr.items()}
    info = {"n_mol": n, "n_mass_nan": int((~np.isfinite(M)).sum()), "n_pairs_considered": len(cand_pairs),
            "n_pairs_w": int(sum(len(v) for v in nbr.values()) // 2),
            "n_mol_with_edge": int(sum(1 for v in edges.values() if v))}
    return (edges, info, allw) if keep_all_w else (edges, info)


# ---- 候補 ----
_CACHE: dict = {}
_GEN = None


def cand_info(smi):
    """SMILES → (ECFP4 2048 の ExplicitBitVect, 分子式 Counter)。解析できなければ (None, None)。"""
    global _GEN
    if smi in _CACHE:
        return _CACHE[smi]
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smi) if smi else None
    out = (None, None) if m is None else (_GEN.GetFingerprint(m), parse_formula(rdMolDescriptors.CalcMolFormula(m)))
    _CACHE[smi] = out
    return out


def _formula_ok(fc, fd, matches):
    if matches is None:          # 分子式の一致を見ない (C-nomass)
        return True
    if fc is None or fd is None:
        return False
    diff = Counter(fc)
    diff.subtract(fd)
    diff = {k: v for k, v in diff.items() if v}
    for m, s in matches:
        want = {k: s * v for k, v in MODS[m][2].items()}
        if diff == want:
            return True
    return False


def s_net(cands, nbrs, evidence, check_formula=True, k=TOPK_EVID, pis=PIS):
    """cands: i の list (SMILES)。nbrs: [(j, w, matches)]。evidence[j] = j の並べ替え前の list (SMILES)。
    → (S の配列, 候補ごとの主な証拠 j)。"""
    from rdkit import DataStructs
    S = np.zeros(len(cands))
    arg = [None] * len(cands)
    infos = [cand_info(c) for c in cands]
    for j, w, matches in nbrs:
        ev = [e for e in evidence.get(j, [])[:k]]
        for r, d in enumerate(ev):
            fpd, fd = cand_info(d)
            if fpd is None:
                continue
            fps = [x[0] for x in infos]
            ok_idx = [t for t, x in enumerate(infos) if x[0] is not None
                      and _formula_ok(x[1], fd, matches if check_formula else None)]
            if not ok_idx:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fpd, [fps[t] for t in ok_idx])
            pi = pis[r] if r < len(pis) else 0.0
            for t, sim in zip(ok_idx, sims):
                v = w * pi * sim
                if v > S[t]:
                    S[t], arg[t] = v, j
    return S, arg


def rerank_one(cands, S, lam=LAM):
    """s' = −log(位置) + lam·S、同点は元の順。→ 新しい順の index。"""
    if len(cands) <= 1 or not np.any(S > 0):
        return list(range(len(cands)))
    s = -np.log(np.arange(1, len(cands) + 1)) + lam * S
    return sorted(range(len(cands)), key=lambda t: (-s[t], t))


def rerank_all(lists, edges, lam=LAM, evidence=None, check_formula=True, k=TOPK_EVID, pis=PIS, mutual=False):
    """lists[mid] = 並べ替え前の list (SMILES)。edges[mid] = [(j, w, matches)]。evidence 既定 = lists (並べ替え前)。
    mutual=True で相互の衝突の規則 ④ (記述用 arm) を当てる。→ (新しい lists, diag[mid])。"""
    ev = lists if evidence is None else evidence
    out, diag = {}, {}
    for mid, cands in lists.items():
        nb = edges.get(mid, [])
        if not nb or not cands:
            out[mid] = list(cands)
            diag[mid] = {"edge": bool(nb), "S_any": False, "top1_changed": False, "jstar": None}
            continue
        S, arg = s_net(cands, nb, ev, check_formula=check_formula, k=k, pis=pis)
        o = rerank_one(cands, S, lam)
        new = [cands[t] for t in o]
        js = arg[o[0]] if S[o[0]] > 0 else max(nb, key=lambda t: t[1])[0]
        out[mid] = new
        diag[mid] = {"edge": True, "S_any": bool(np.any(S > 0)), "top1_changed": new[:1] != list(cands[:1]),
                     "jstar": js, "order": o, "S": S.tolist()}
    n_mutual = 0
    if mutual:
        rev = []
        for mid, d in diag.items():
            j = d.get("jstar")
            if d["top1_changed"] and j is not None and diag.get(j, {}).get("top1_changed") and diag[j].get("jstar") == mid:
                rev.append(mid)
        for mid in rev:
            out[mid] = list(lists[mid])
            diag[mid]["mutual_reverted"] = True
        n_mutual = len(rev)
    return out, {"mol": diag, "n_mutual_reverted": n_mutual}


def gain_upper(old, new):
    """正解なしの上限: 候補ごとの max(0, 1/新位置 − 1/旧位置) の最大 (正解がその候補だった場合の RR の上がり)。"""
    pos_old = {c: t + 1 for t, c in enumerate(old)}
    best = 0.0
    for t, c in enumerate(new):
        g = 1.0 / (t + 1) - 1.0 / pos_old[c]
        best = max(best, g)
    return best


def loss_upper(old, new):
    """正解なしの下限側: 候補ごとの max(0, 1/旧位置 − 1/新位置) の最大 (正解がその候補だった場合の RR の下がり)。"""
    pos_new = {c: t + 1 for t, c in enumerate(new)}
    return max([1.0 / (t + 1) - 1.0 / pos_new[c] for t, c in enumerate(old)] + [0.0])
