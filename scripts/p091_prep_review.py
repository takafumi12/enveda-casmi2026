"""PROP-091 設計レビュー 1 巡目の反映の数え上げ (p091-prep-review、info、保存物のみ)。
  B1  D(f) の得を e_adj = 0.788·ΔE180_MH + 0.212·ΔE180_noMH (noMH は発火 0) で、損は MB116 の 1 分子あたり (MB116 の [M+H]+ あり 97/116)
      を test の 0.788 に合わせて × 0.788 / (97/116) で置き直す。LB の中心・SE・95% 帯・通過確率 (線 Δ1 ≥ +0.003) を出し直す
  R2  Q1 を GL の点のある分子 (src > 0) に限って数え直す (R0s と条件をそろえる)
  R4  得を E180 兄弟なしの層 (MH 273) の ΔMRR で置いた悲観の行
  R7  ① cell 29 の群の大きさ別の C5 (z(RRF) の差が勝つ) の率 (機序の文の検査) ② 群の GL の重み w ∈ {1, 2, 3} の記述
      (再生の f80 を w で並べ替え → XF → rank2 → 採点、w = 1 は本線の r_r2 と一致を確かめる。この中から選ばない)
  m3  発火で正解が 1 つ下がる型 (どちらも誤り・正解が 2 位〜) の件数
出力: experiments/evidence/p091-prep/review.json
"""
import json, math, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NI = os.path.join(ROOT, 'data/processed/next-ideas')
FUN = os.path.join(ROOT, 'data/processed/arch_funnel/p086_rank')
GLA = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-glacier')
OUT = os.path.join(ROOT, 'experiments/evidence/p091-prep')
PQ = os.path.join(ROOT, 'data/processed/p091/prep')
sys.path.insert(0, NI); sys.path.insert(0, GLA)
from ni_keys import load_gl1, load_gl2, PANELS  # noqa: E402
import gl_fuse  # noqa: E402

FS = (0.25, 0.40, 0.52)
W_MH = 0.788
S = {}
G = pd.read_parquet(os.path.join(NI, 'per_glarb.parquet')); G['molecule_id'] = G.molecule_id.astype(str)
L91 = json.load(open(os.path.join(OUT, 'layers.json')))
P = json.load(open(os.path.join(OUT, 'prep.json')))
mb_mh = 97 / 116
k_mb = W_MH / mb_mh

# ---------------------------------------------------------------- B1・R4: D(f) と LB
gainR0s = P['rules']['R0s_sameform_gl']['E180_MH']['dmrr']; gainR1 = P['rules']['R1_z1']['E180_MH']['dmrr']
ex2_R0s = P['rules']['R0s_sameform_gl']['E180_MH']['ex2']; ex2_R1 = P['rules']['R1_z1']['E180_MH']['ex2']
gain_sibless = L91['R0s']['E180_MH_sibless']['dmrr']
r, r_hi = 12 / 116, P['loss_side']['assumption']['rate_bsame_hi']
p = {'R0s': (19 / 81, 0.335), 'R1': (1 / 81, 0.0562)}
loss_obs_R0s = P['rules']['R0s_sameform_gl']['MB116']['dmrr']
rows = {
    'R0s|obs (楽観: 点の欠け)': (gainR0s, loss_obs_R0s, ex2_R0s),
    'R0s|sym_central': (gainR0s, -0.5 * r * p['R0s'][0], ex2_R0s),
    'R0s|sym_pess': (gainR0s, -0.5 * r_hi * p['R0s'][1], ex2_R0s),
    'R0s|sibless_gain+sym_central': (gain_sibless, -0.5 * r * p['R0s'][0], ex2_R0s * gain_sibless / gainR0s),
    'R0s|sibless_gain+sym_pess': (gain_sibless, -0.5 * r_hi * p['R0s'][1], ex2_R0s * gain_sibless / gainR0s),
    'R1|sym_central': (gainR1, -0.5 * r * p['R1'][0], ex2_R1),
    'R1|sym_pess': (gainR1, -0.5 * r_hi * p['R1'][1], ex2_R1),
}
D = {}
for k, (g, l, ex2) in rows.items():
    ge, le = W_MH * g, k_mb * l
    blk = dict(G_eadj=round(ge, 5), L_adj=round(le, 5), D={str(f): round(ge * f + le * (1 - f), 5) for f in FS})
    # LB: 中心 = D(0.40) × 伝わり。SE は分子ごとの ΔRR の 2 乗の平均から (n_public 400)。損の側の E[d²] = 0.25 × 発火率
    for t in (0.1, 0.3, 0.6):
        c = blk['D']['0.4'] * t
        e2 = t * (0.4 * W_MH * ex2 + 0.6 * k_mb * 0.25 * abs(l) / 0.5)
        se = math.sqrt(max(e2 - c * c, 0) / 400)
        sig = math.sqrt(se ** 2 + 0.01 ** 2)
        Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))  # noqa: E731
        blk[f'lb_t{t}'] = dict(center=round(c, 4), se=round(se, 4), band95=round(1.96 * sig, 4),
                               pass_tau=round(Phi((c - 0.003) / sig), 3), pass_se=round(Phi((c - 0.003) / se), 3) if se > 0 else None,
                               pass_if_zero_se=round(Phi(-0.003 / se), 3) if se > 0 else None)
    D[k] = blk
S['B1_D'] = D
S['B1_note'] = f'G = 0.788 × ΔE180_MH (noMH は発火 0)、L = 損 (MB116 の 1 分子あたり) × 0.788 / {mb_mh:.3f} = × {k_mb:.3f}'

# ---------------------------------------------------------------- R2: Q1 を点のある分子に限る
d = {}
for nm, sel in (('R0s', G.prefer_a & G.same_form), ('Q_scored', G.same_form & (G.src > 0)), ('Q_all', G.same_form)):
    blk = {}
    for gname, n in (('E180_MH', 408), ('MB116', 116)):
        x = G[sel & (G.grp == gname)]
        blk[gname] = dict(dmrr=round(float(x.d_new.sum() / n), 5), fire=int(len(x)), up=int((x.d_new > 0).sum()), down=int((x.d_new < 0).sum()))
    blk['D_eadj'] = {str(f): round(W_MH * blk['E180_MH']['dmrr'] * f + k_mb * blk['MB116']['dmrr'] * (1 - f), 5) for f in FS}
    d[nm] = blk
d['Q1_R0s_minus_Qscored'] = {str(f): round(d['R0s']['D_eadj'][str(f)] - d['Q_scored']['D_eadj'][str(f)], 5) for f in FS}
# R0s 側を対称モデルの L で置いた場合
Lc = k_mb * (-0.5 * r * p['R0s'][0])
d['Q1_R0s_sym_minus_Qscored'] = {str(f): round(W_MH * gainR0s * f + Lc * (1 - f) - d['Q_scored']['D_eadj'][str(f)], 5) for f in FS}
S['R2_Q1'] = d

# ---------------------------------------------------------------- m3: 発火で正解が下がる型
x = G[G.prefer_a & G.same_form & ~G.a_correct & ~G.b_correct]
S['m3_neither_fire'] = {g: dict(fire=int((x.grp == g).sum()), truth_in_list=int(x[x.grp == g].r_post.notna().sum()),
                                down=int((x[x.grp == g].d_new < 0).sum())) for g in ('E180_MH', 'MB116')}

# ---------------------------------------------------------------- R7 ①: 群の大きさ別の C5 の率
M = pd.read_parquet(os.path.join(PQ, 'mech.parquet'))
e = M[(M.grp == 'E180_MH') & M.a_correct & M.cat.isin(['C5_rrf_gap_wins', 'C3_gl1_prefers_b'])]
bins = [(0, 20), (21, 40), (41, 70)]
S['R7_c5_by_size'] = {f'{lo}-{hi}': dict(n=int(((e.grp_size >= lo) & (e.grp_size <= hi)).sum()),
                                           c5=int(((e.grp_size >= lo) & (e.grp_size <= hi) & (e.cat == 'C5_rrf_gap_wins')).sum()),
                                           zr_med=round(float(e[(e.grp_size >= lo) & (e.grp_size <= hi)].zr_ab.median()), 3) if ((e.grp_size >= lo) & (e.grp_size <= hi)).any() else None,
                                           zg_med=round(float(e[(e.grp_size >= lo) & (e.grp_size <= hi)].zg_ab.median()), 3) if ((e.grp_size >= lo) & (e.grp_size <= hi)).any() else None)
                       for lo, hi in bins}
c5 = M[(M.grp == 'E180_MH') & M.a_correct & (M.cat == 'C5_rrf_gap_wins')]
S['R7_c5_z'] = dict(n=int(len(c5)), zr_med=round(float(c5.zr_ab.median()), 3), zg_med=round(float(c5.zg_ab.median()), 3),
                    w_needed_med=round(float((-c5.zr_ab / c5.zg_ab).median()), 2), w_needed_q=[round(float(q), 2) for q in (-c5.zr_ab / c5.zg_ab).quantile([.25, .75])])

# ---------------------------------------------------------------- R7 ②: w ∈ {1,2,3} の記述
T = pd.read_parquet(os.path.join(NI, 'tok.parquet'))
KEY = dict(zip(T.smiles, T.key)); FORM = dict(zip(T.smiles, T.form)); CHG = dict(zip(T.smiles, T.charged))
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402
RDLogger.DisableLog('rdApp.*')
_rawc = {}


def raw(s):
    if s not in _rawc:
        m = Chem.MolFromSmiles(s)
        _rawc[s] = CalcMolFormula(m) if m is not None else s
    return _rawc[s]


def hv(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    c = {}
    for a in m.GetAtoms():
        if a.GetSymbol() != 'H':
            c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(c.items()))


_hvc = {}


def mid_(s):
    k = KEY.get(s)
    if not k:
        return None
    if s not in _hvc:
        _hvc[s] = hv(s)
    return (k, _hvc[s])


def fuse2(vs, es, n=80):
    sc, smi_of = {}, {}
    for cands, wt in ((vs, 1.0), (es, 0.6)):
        seen = set()
        for s in cands:
            k = mid_(s)
            if k is None or k in seen:
                continue
            seen.add(k); sc[k] = sc.get(k, 0.0) + wt / (3.0 + len(seen)); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], [sc[k] for k in order]


def zf(vals):
    return gl_fuse._z(vals)


def xf(L, g, top=10, delta=1.0, ks=(1, 2)):        # ni_count.xf と同じ (= cell 35 の p62_f2)
    n = len(L)
    if n < 2:
        return L
    Ti = list(range(min(top, n)))
    v = [g.get(L[i]) for i in Ti]
    fin = [x is not None and math.isfinite(x) for x in v]
    if sum(fin) < 2:
        return L
    z = zf([x if f else None for x, f in zip(v, fin)])
    nc = [((FORM.get(L[i]) or L[i]), (CHG.get(L[i], True) if FORM.get(L[i]) else True)) for i in Ti]
    gt = [z[k] if fin[k] and not nc[k][1] else None for k in range(len(Ti))]
    if gt[0] is None:
        return L
    best = [(gt[k], -k, k) for k in ks if k < len(Ti) and nc[k][0] != nc[0][0] and gt[k] is not None]
    if not best:
        return L
    gb, _, k = max(best)
    return [L[k]] + L[:k] + L[k + 1:] if gb - gt[0] >= delta else L


def rank2(toks, x1):
    kx = KEY.get(x1) if x1 else None
    if kx is None or (toks and kx == KEY.get(toks[0])):
        return toks
    seen, out = set(), []
    for t in toks[:1] + [x1] + toks[1:]:
        k = KEY.get(t) or t
        if k not in seen:
            seen.add(k); out.append(t)
    return out[:25]


def rank(toks, tk):
    seen, n = set(), 0
    for s in toks:
        k = KEY.get(s)
        if k is None or k in seen:
            continue
        seen.add(k); n += 1
        if k == tk:
            return n
        if n == 25:
            return None
    return None


truth = {}
for dd in ('e180_all1572', 'mb116'):
    t = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', dd, 'truth.parquet'))
    truth.update(dict(zip(t.molecule_id.astype(str), t.key)))
rr_ = {w: {} for w in (1.0, 2.0, 3.0)}
grp = {}
idn = dict(n=0, same=0)
for p_ in PANELS:
    Ls = pd.read_parquet(os.path.join(FUN, p_, 'lists.parquet'))
    LS = {(v, m): [x for x in s.split(';') if x and x != 'CCO'] for v, m, s in zip(Ls.variant, Ls.molecule_id.astype(str), Ls.smiles.astype(str))}
    per = pd.read_parquet(os.path.join(FUN, p_, 'per.parquet'))
    GL1, GL2 = load_gl1(p_), load_gl2(p_)
    for m, has_mh in zip(per.molecule_id.astype(str), per.has_mh):
        grp[m] = 'MB116' if p_ == 'mb116' else ('E180_MH' if has_mh else 'E180_noMH')
        v4, eng, c19 = LS[('v4', m)], LS[('eng', m)], LS[('c19', m)]
        g1 = {c: x for c, x in (GL1.get(m) or {}).items() if x is not None}
        x1 = eng[0] if eng else None
        for w in rr_:
            if g1 and eng and v4:
                fsm, fsc = fuse2(v4, eng)
                o = gl_fuse.rerank_multi(fsm, [KEY.get(x) for x in fsm], fsc, [raw(x) for x in fsm], [g1], [w], top_n=len(fsm))
                cw = [fsm[i] for i in o][:25]
            else:
                cw = c19
            elig = bool(has_mh) and bool(g1) and len(cw) >= 2
            g = {c: x for c, x in (GL2.get(m) or {}).items() if x is not None and c in set(cw[:10])} if elig else {}
            L2 = xf(cw, g) if g else cw
            L3 = rank2(L2[:25], x1)
            r_ = rank(L3, truth[m])
            rr_[w][m] = 0.0 if r_ is None else 1.0 / r_
            if w == 1.0:
                idn['n'] += 1; idn['same'] += int(L3 == LS[('r2', m)])
gs = pd.Series(grp)
wd = {}
for w in (2.0, 3.0):
    dlt = pd.Series(rr_[w]) - pd.Series(rr_[1.0])
    blk = {}
    for gname, n in (('E180_MH', 408), ('MB116', 116), ('E180_noMH', 1164)):
        v = dlt[gs[dlt.index] == gname]
        blk[gname] = dict(n=int(len(v)), dmrr=round(float(v.mean()), 5), up=int((v > 1e-12).sum()), down=int((v < -1e-12).sum()))
    blk['D_eadj'] = {str(f): round(W_MH * blk['E180_MH']['dmrr'] * f + k_mb * blk['MB116']['dmrr'] * (1 - f), 5) for f in FS}
    wd[f'w{w:g}_minus_w1'] = blk
wd['identity_w1_vs_r2'] = f"{idn['same']}/{idn['n']}"
S['R7_w_grid_descriptive'] = wd
json.dump(S, open(os.path.join(OUT, 'review.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(S, ensure_ascii=False, indent=1))
