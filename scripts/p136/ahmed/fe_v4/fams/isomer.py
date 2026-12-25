"""F-isomer: candidate-set context for same-formula / same-scaffold discrimination.

97% of the base ranker's top-1 misses lose to a same-formula decoy with a different scaffold, so this family describes
each candidate RELATIVE TO ITS COMPETITORS in the query window (never in absolute "what kind of structure" terms):

  fg_*   formula groups (candidates sharing the formula string): average-tie rank / gap / margin of the A+B f.z inside
         the group, rank + gap of fr_int and ap inside the group, Pareto-dominated share (fz, fr_int, ap), softmax(f.z)
         mass of the formula and the candidate's share of it;
  nb*_*  candidate Tanimoto graph (T >= 0.70 / 0.85, self excluded): neighbour count, best / mean neighbour f.z gap,
         margin over the best neighbour, softmax mass of the neighbourhood;
  dsc_*  best "different-scaffold competitor" (Tanimoto < 0.5): margin of the candidate's f.z over it, over the whole
         window and inside the formula group;
  knn_*  Tanimoto^4-smoothed f.z (denoised model score): gap to the best and rank, candidate f.z minus its smoothed f.z;
  sc_* / gs_*  exact Murcko / generic scaffold groups (chemfeat hashes): group size, f.z rank / gap inside the group,
         softmax mass of the scaffold and its gap to the best scaffold, number of distinct scaffolds in the window;
         sc_fr_best / sc_ap_best: best fr_int / ap of the scaffold group minus the window best (scaffold-level evidence).

Inputs: f.z (v.fz_ab), fr_int, ap (base X columns), formula strings, candidate fingerprints and the chemfeat scaffold
hashes (intrinsic chemistry of the SMILES; pool by pid lookup, generated from smiles with the same function).
No provenance, labels, regime or pid arithmetic. Order invariance is exact: every statistic is computed in a canonical
candidate order (sorted by key / smiles / scores), then mapped back; group ranks use average ties; the candidate
Tanimoto matrix is exact (0/1 fingerprints -> integer inner products).

EMITTED BY DEFAULT (EMIT = 'v4'): only the 8 recommended cross-evidence features V4 = fg_fr_gap, fg_fr_rank, dsc_fr,
lead_fr, sc_fr_best, fg_ap_rank, lead_ap, dsc_ap (fr_int / ap relative to the candidate's f.z competitors: formula
group, f.z leader among the other candidates, best Tanimoto<0.5 competitor, own Murcko scaffold group).

--------------------------------------------------------------------------------------------------------------- NOTES
Decision log (kept here so an interrupted session can resume):
 * attempt 1 (killed): 38 features incl. fg_logn / fg_fz_pos; eval isomer_v1 on 1282 groups: ALL -0.0008 [-0.008,
   +0.006], C2FAM -0.005, np C2FAM -0.030 [-0.051,-0.007] (!), C3FAM +0.035 [+0.003,+0.070]; provenance diag neutral
   (base 0.9845/0.9747 -> new 0.9827/0.9709).
 * attempt 2: removed fg_logn (== log(formula_share) + n_cand: base duplicate) and fg_fz_pos (~ fz_rank * (n-1) when
   one formula dominates, which is the usual case: in a 98-query sample the f.z top had the truth's formula in 100% of
   f.z misses, median Tanimoto(top, truth) 0.82); added fg_dom, sc_fr_best, sc_ap_best. Handles n == 0.
   Provenance probe (probe_isomer_prov.py) measures, per feature, the within-query AUC separating train-derived
   (src 1/3) from COCONUT-only (src 2) DECOYS -- density-type features (group sizes / neighbour counts / smoothed
   scores) are the suspects; see the results + variant decisions below.
 * isomer_v1 (39 feats, 3363 groups, 11:21): ALL -0.0023 [-0.0080, +0.0032], C2FAM -0.0046 [-0.0112, +0.0024],
   C3FAM +0.0118 [-0.0058, +0.0303], np ALL -0.0051; prov base .9845/.9646 -> new .9844/.9660 (COCONUT +.0014).
   Matched provenance probe (c2L, invisible decoys, train relatives vs COCONUT at equal Tanimoto to the truth): base
   f.z itself is skewed (AUC .74: the FP model favours library chemistry); no isomer feature exceeds that (knn_resid
   .746 ~ f.z), density features mild (nb70_cnt .57, sc_logn .55, gs_logn .52). The unmatched probe (all C2FAM decoys)
   is dominated by chan / lib_* (visible = train) and is not informative for this family.
   Gain importance (base + family, all groups): fg_dom 2.0% (top family feature), then diffuse ~0.2-0.6% each.
   Base-miss analysis (869 misses): the winning decoy beats the truth on f.z in 82%, ap 69%, fr_int 34% (truth ahead
   21%) -> the evidence itself favours the decoy; context features can mainly re-weight / de-noise.
 * attempt 2b: added multi-evidence dominance + head-to-head features: dom_n / dom_front / dom_nfront / dom_dsc (Pareto
   dominance on (f.z, fr_int, ap), window-wide / by different-scaffold candidates), lead_fr / lead_ap / lead_tan (vs
   the f.z leader among the other candidates), dsc_fr / dsc_ap (vs the best different-scaffold competitor).
   Per-query cost (1 thread, 240 queries): mean 21 ms (Tanimoto 5 ms), median 5, p95 79, max 774 (RDKit records of
   generated candidates, cached per smiles).
 * isomer_v2 = lean 16 (--only fg_ap_rank,fg_dom,lead_ap,lead_fr,lead_tan,nb70_margin,nb85_sm_mass,knn_resid,
   fg_fr_rank,nb70_mean_gap,gs_sm_mass,dsc_fr,dsc_ap,dsc_f_margin,nb85_margin,dom_n), 4448 groups: seed 0 ALL -0.0045
   [-0.0095,-0.0003], C2FAM -0.0072; seed 1 ALL +0.0001, C2FAM -0.0010 -> LightGBM seed noise (~0.004 on ALL) is as
   large as the effect; the paired bootstrap does not include it. From here: every variant is run with seeds 0,1,2 and
   the rr are averaged per group (scratch seedavg.py) before the bootstrap.
   Fix/keep AUC vs the base OOF (per regime): for C2FAM base misses NO family feature favours the truth over the
   decoys ranked above it (best ~0.53: fg_fr_gap); C3FAM misses: fr head-to-head features favour the truth (dsc_fr .60,
   fg_fr_gap .58, lead_fr .58), density mildly (nb70_cnt .57). -> expected: small C3 / c1 gains, C2 ~0 or slightly
   negative (regime-conflicting cluster features).
 * batch 1 (3 seeds each): v2 (lean16), v3 (all 48), v4 = cross-evidence 8 (fg_fr_gap,fg_fr_rank,dsc_fr,lead_fr,
   sc_fr_best,fg_ap_rank,lead_ap,dsc_ap).
   v2 (3 seeds): ALL -0.0023 [-0.0060,+0.0014], C2FAM -0.0039, C3FAM +0.0040, c1 +0.0019, prov neutral.
   v3 (all 48, seed 0): ALL -0.0066 [-0.0119,-0.0017], C2FAM -0.0089.  v4 (seed 0): ALL -0.0022, C2FAM -0.0033, c1 +.0035.
 * NULL CONTROL (fams/isomer_null.py, never deploy): 16 columns of noise hashed from the candidate key (constant per
   structure -> a structure-ID proxy the ranker can memorise across the several queries of one sid), 3 seeds:
   ALL -0.0096 [-0.0155,-0.0045], C2FAM -0.0117 [-0.0187,-0.0056]. -> at ~4.4k groups the evalfe protocol charges a
   sizeable capacity/overfit cost for extra columns; v2's -0.0023 with 16 columns is ~+0.007 better than 16 noise
   columns, i.e. the isomer features do carry information, but not enough to pay for their columns at this data size.
   iid16 (noise hashed from (key, ug), independent per row) queued as the plain-noise control.
 * 3-seed averages, 4448 groups (d on 'all' [lo90, hi90]; prov delta train / coconut):
     iid16 noise  ALL -0.0024 [-0.0045,-0.0002]  C2FAM -0.0021  C3FAM -0.0085  c1 -0.0012   prov -.0001/-.0013
     key16 noise  ALL -0.0096 [-0.0155,-0.0045]  C2FAM -0.0117  (structure-ID memorisation)
     v2 lean16    ALL -0.0023 [-0.0060,+0.0014]  C2FAM -0.0039  C3FAM +0.0040  c1 +0.0019   prov -.0008/-.0009
     v3 all48     ALL -0.0036 [-0.0080,+0.0001]  C2FAM -0.0058  C3FAM +0.0019  c1 +0.0028   prov -.0011/-.0014
     v4 xev8      ALL -0.0009 [-0.0041,+0.0020]  C2FAM -0.0015  C3FAM +0.0006  c1 +0.0008   prov -.0008/+.0002
                  np: ALL +0.0029, C2FAM +0.0044 [-0.0059,+0.0141]
   Verdict at 4.4k groups: no variant beats the base; relative to plain noise with the same number of columns the
   family is ~neutral on C2FAM and mildly positive on C3FAM / c1. v4 is the least harmful and the cleanest on the
   matched provenance probe (all 8 features within .49-.55 vs f.z .72) -> recommended subset; EMIT = 'v4' makes the
   family emit only these 8 (EMIT = 'all' restores the 48 research features).
 * interim (v4 emitted alone, rebuilt on 242 ctx files, 11346 groups, seeds 0+1 averaged, 12:47): ALL +0.0000
   [-0.0022,+0.0022], C2FAM +0.0002 [-0.0024,+0.0030], C2FAM_wt +0.0003, C3FAM +0.0003, c1 -0.0009, np ALL -0.0005
   [-0.0088,+0.0080]; prov delta train -.0002 / coconut -.0022 (not the suspicious direction). -> exactly neutral.
   Final (full replay): isomer_final / _s1 / _s2 (v4) + isomer_iid16_full (plain-noise control, 1 seed).
 * FULL REPLAY (398 ctx files, 23748 queries, 18465 groups with a truth), v4, seed 0 (isomer_final): ALL -0.0004
   [-0.0027,+0.0021], C2FAM -0.0005 [-0.0033,+0.0024], C2FAM_wt -0.0028, C3FAM +0.0059 [-0.0031,+0.0153], c1 -0.0023;
   np ALL +0.0040 [-0.0043,+0.0134], np C2FAM +0.0049; prov base .9876/.9561 -> new .9870/.9540.
"""
import math

import numpy as np

import chemfeat
from ctxlib import COL, _rank_norm

_S = {}
SENT = 10.0           # sentinel for "no competitor" margins (f.z / 100 units; clip range of all gaps / margins)
TAU = 4.0             # softmax temperature == engine fz_softmax: exp((fz - max) / sqrt(nbits) * 4)

NAMES = sorted(
    ['fg_fz_rank', 'fg_fz_gap', 'fg_fz_margin', 'fg_fr_rank', 'fg_fr_gap', 'fg_ap_rank', 'fg_ap_gap', 'fg_dom',
     'fg_sm_mass', 'fg_sm_share']
    + [f'{nb}_{k}' for nb in ('nb70', 'nb85') for k in ('cnt', 'max_gap', 'mean_gap', 'margin', 'sm_mass')]
    + ['dsc_margin', 'dsc_f_margin', 'knn_gap', 'knn_rank', 'knn_resid']
    + [f'{s}_{k}' for s in ('sc', 'gs') for k in ('logn', 'fz_rank', 'fz_gap', 'sm_mass', 'sm_gap', 'nscaf')]
    + ['sc_fr_best', 'sc_ap_best']
    + ['dom_n', 'dom_front', 'dom_nfront', 'dom_dsc', 'lead_fr', 'lead_ap', 'lead_tan', 'dsc_fr', 'dsc_ap'])
# Recommended subset (variant isomer_v4, "cross-evidence 8"): fr_int / ap of the candidate relative to its f.z
# competitors (formula group, f.z leader, best different-scaffold competitor, own Murcko scaffold group).
V4 = sorted(['fg_fr_gap', 'fg_fr_rank', 'dsc_fr', 'lead_fr', 'sc_fr_best', 'fg_ap_rank', 'lead_ap', 'dsc_ap'])
EMIT = 'v4'           # 'v4' = deployable recommended subset (default); 'all' = every feature above (research)
OUT_NAMES = V4 if EMIT == 'v4' else NAMES


def prepare(res):
    _S['tab'] = chemfeat.Tables()
    _S['sq'] = math.sqrt(res.nbits)


def _tables():
    if 'tab' not in _S:
        _S['tab'] = chemfeat.Tables()
    return _S['tab']


# ------------------------------------------------------------------------------------------------- group helpers
def _labels(keys):
    """Integer group labels (sorted unique -> order-invariant)."""
    u, g = np.unique(np.asarray(keys), return_inverse=True)
    return g.reshape(-1).astype(np.int64), len(u)


def _gmax(g, x, G):
    out = np.full(G, -np.inf); np.maximum.at(out, g, x)
    return out


def _gsum(g, x, G):
    """Group sums with summation in a value-sorted order (exactly order-invariant)."""
    o = np.lexsort((x, g)); xs = x[o]; gs = g[o]
    st = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    out = np.zeros(G); out[gs[st]] = np.add.reduceat(xs, st)
    return out


def _grank(g, x):
    """0-based average-tie position of x (descending) inside its group, and the normalized rank (0 best .. 1 worst)."""
    n = len(x)
    o = np.lexsort((-x, g)); gs = g[o]; xs = x[o]
    newg = np.r_[True, gs[1:] != gs[:-1]]
    newb = newg | np.r_[True, xs[1:] != xs[:-1]]
    pos = np.arange(n)
    gstart = pos[newg][np.cumsum(newg) - 1]
    bst = pos[newb]; bend = np.r_[bst[1:], n]
    bavg = (bst + bend - 1) / 2.0
    p = np.empty(n); p[o] = bavg[np.cumsum(newb) - 1] - gstart
    size = np.bincount(g)[g]
    return p, np.where(size > 1, p / np.maximum(size - 1, 1), 0.0)


def _gmargin(g, x, G):
    """x minus the best OTHER member of its group (SENT*100 when alone); ties at the max give 0."""
    m1 = _gmax(g, x, G)
    atmax = x >= m1[g]
    c1 = np.bincount(g, weights=atmax.astype(np.float64), minlength=G)
    m2 = _gmax(g, np.where(atmax, -np.inf, x), G)
    other = np.where(atmax & (c1[g] < 1.5), m2[g], m1[g])
    return np.where(np.isfinite(other), x - other, SENT * 100.0)


def _clip(x):
    return np.clip(x, -SENT, SENT)


# ------------------------------------------------------------------------------------------------- family
def compute(v):
    n = v.n
    if n == 0:
        return {k: np.zeros(0, np.float32) for k in OUT_NAMES}
    X = v.X
    fz0 = v.fz_ab.astype(np.float64)
    fr0 = X[:, COL['fr_int']].astype(np.float64)
    ap0 = X[:, COL['ap']].astype(np.float64)
    # canonical candidate order (independent of the row order); rows equal in every sort key are interchangeable
    c = np.array(sorted(range(n), key=lambda i: (str(v.key[i]), str(v.smiles[i]), fz0[i], fr0[i], ap0[i])), np.int64)
    inv = np.empty(n, np.int64); inv[c] = np.arange(n)
    fz = fz0[c]; fr = fr0[c]; ap = ap0[c]
    form = [str(v.formula[i]) for i in c]
    T = np.asarray(v.cand_tanimoto())[np.ix_(c, c)].astype(np.float64)
    rec = _tables().cand(v)[c]
    out = {}
    fzmax = fz.max()
    sq = _S.get('sq') or math.sqrt(v.res.nbits)
    e = np.exp((fz - fzmax) / sq * TAU)
    sm = e / math.fsum(np.sort(e))

    # ---------------- formula groups
    g, G = _labels(form)
    size = np.bincount(g, minlength=G).astype(np.float64)
    out['fg_fz_rank'] = _grank(g, fz)[1]
    out['fg_fz_gap'] = _clip((fz - _gmax(g, fz, G)[g]) / 100.0)
    out['fg_fz_margin'] = _clip(_gmargin(g, fz, G) / 100.0)
    for nm, x in (('fr', fr), ('ap', ap)):
        out[f'fg_{nm}_rank'] = _grank(g, x)[1]
        out[f'fg_{nm}_gap'] = x - _gmax(g, x, G)[g]
    same = g[:, None] == g[None, :]
    ge = (fz[None, :] >= fz[:, None]) & (fr[None, :] >= fr[:, None]) & (ap[None, :] >= ap[:, None])
    gt = (fz[None, :] > fz[:, None]) | (fr[None, :] > fr[:, None]) | (ap[None, :] > ap[:, None])
    dom = (same & ge & gt).sum(1)                                   # same-formula rows dominating row i (j != i by gt)
    out['fg_dom'] = np.where(size[g] > 1, dom / np.maximum(size[g] - 1, 1), 0.0)
    fmass = _gsum(g, sm, G)
    out['fg_sm_mass'] = fmass[g]
    out['fg_sm_share'] = sm / np.maximum(fmass[g], 1e-300)

    # ---------------- Tanimoto graph
    off = ~np.eye(n, dtype=bool)
    fzb = np.broadcast_to(fz[None, :], (n, n))
    for t, nm in ((0.70, 'nb70'), (0.85, 'nb85')):
        M = (T >= t) & off
        cnt = M.sum(1)
        has = cnt > 0
        nbmax = np.where(M, fzb, -np.inf).max(1)
        nbmean = np.where(M, fzb, 0.0).sum(1) / np.maximum(cnt, 1)
        out[f'{nm}_cnt'] = np.log1p(cnt)
        out[f'{nm}_max_gap'] = np.where(has, _clip((nbmax - fzmax) / 100.0), -SENT)
        out[f'{nm}_mean_gap'] = np.where(has, _clip((nbmean - fzmax) / 100.0), -SENT)
        out[f'{nm}_margin'] = np.where(has, _clip((fz - nbmax) / 100.0), SENT)
        out[f'{nm}_sm_mass'] = sm + np.where(M, np.broadcast_to(sm[None, :], (n, n)), 0.0).sum(1)
    # best different-scaffold competitor (Tanimoto < 0.5), whole window and inside the formula group
    D = (T < 0.5) & off
    dmax = np.where(D, fzb, -np.inf).max(1)
    out['dsc_margin'] = np.where(np.isfinite(dmax), _clip((fz - dmax) / 100.0), SENT)
    dfmax = np.where(D & same, fzb, -np.inf).max(1)
    out['dsc_f_margin'] = np.where(np.isfinite(dfmax), _clip((fz - dfmax) / 100.0), SENT)
    # head-to-head vs the best different-scaffold competitor(s) (ties at the max f.z averaged -> order-invariant)
    dlead = D & (fzb >= dmax[:, None]) & np.isfinite(dmax)[:, None]
    nd = dlead.sum(1)
    out['dsc_fr'] = np.where(nd > 0, fr - (dlead * fr[None, :]).sum(1) / np.maximum(nd, 1), 0.0)
    out['dsc_ap'] = np.where(nd > 0, ap - (dlead * ap[None, :]).sum(1) / np.maximum(nd, 1), 0.0)
    # head-to-head vs the f.z leader among the OTHER candidates (the top candidate's leader is the runner-up)
    omax = np.where(off, fzb, -np.inf).max(1)
    lead = off & (fzb >= omax[:, None]) & np.isfinite(omax)[:, None]
    nl = lead.sum(1)
    out['lead_fr'] = np.where(nl > 0, fr - (lead * fr[None, :]).sum(1) / np.maximum(nl, 1), 0.0)
    out['lead_ap'] = np.where(nl > 0, ap - (lead * ap[None, :]).sum(1) / np.maximum(nl, 1), 0.0)
    out['lead_tan'] = np.where(nl > 0, (lead * T).sum(1) / np.maximum(nl, 1), 1.0)
    # Pareto dominance on (f.z, fr_int, ap) over the whole window; by different-scaffold candidates only
    domM = ge & gt
    dn = domM.sum(1)
    out['dom_n'] = np.log1p(dn)
    out['dom_front'] = (dn == 0).astype(np.float64)
    out['dom_nfront'] = np.full(n, math.log(max(int((dn == 0).sum()), 1)))
    out['dom_dsc'] = np.log1p((domM & D).sum(1))
    # Tanimoto^4-smoothed f.z (self weight 1)
    W = T ** 4
    knn = (W * fzb).sum(1) / np.maximum(W.sum(1), 1e-12)
    out['knn_gap'] = _clip((knn - knn.max()) / 100.0)
    out['knn_rank'] = _rank_norm(knn)
    out['knn_resid'] = _clip((fz - knn) / 100.0)

    # ---------------- scaffold groups (exact Murcko, generic)
    for nm, gen in (('sc', False), ('gs', True)):
        sk = chemfeat.scaf_key(rec, generic=gen)
        gg, GG = _labels(sk)
        sz = np.bincount(gg, minlength=GG).astype(np.float64)
        out[f'{nm}_logn'] = np.log(sz[gg])
        out[f'{nm}_fz_rank'] = _grank(gg, fz)[1]
        out[f'{nm}_fz_gap'] = _clip((fz - _gmax(gg, fz, GG)[gg]) / 100.0)
        smass = _gsum(gg, sm, GG)
        out[f'{nm}_sm_mass'] = smass[gg]
        out[f'{nm}_sm_gap'] = smass[gg] - smass.max()
        out[f'{nm}_nscaf'] = np.full(n, math.log(GG))
        if not gen:
            out['sc_fr_best'] = _gmax(gg, fr, GG)[gg] - fr.max()
            out['sc_ap_best'] = _gmax(gg, ap, GG)[gg] - ap.max()

    assert sorted(out) == NAMES, sorted(set(out) ^ set(NAMES))
    return {k: np.asarray(out[k], np.float64)[inv].astype(np.float32) for k in OUT_NAMES}
