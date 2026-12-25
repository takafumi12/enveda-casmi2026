"""PROP-091 起案の数え上げ (p091-prep、info、保存物のみ。GPU・提出なし)。

本線 p086 の再生 (data/processed/arch_funnel/p086_rank の list) と next-ideas の調停の表 (per_glarb.parquet) から:
  M  機序: E180 MH で v4 の 1 位が正解なのに最終で落ちた 74 分子について、cell 29 の群の中の GL 並べ替え (fuse2 の 80 本、
     raw の分子式の群、z(RRF) + 1.0 z(GL1)) がなぜ a (v4 の 1 位) を b (最終 1 位) の上に戻さないかを分類する。
     identity: fuse2 の再計算が f80 の順と一致する分子数、rerank_multi の再計算が c19 の順と一致する分子数を記録
  Q  panel の癖の gate: 癖のモデル (同じ分子式なら a を選ぶ、GL を見ない) と GL の規則 (R0 / R0s / R1) の
     panel をまたぐ尤度比・ΔMRR・D(f)、panel の中の対比 (E180 MH 同式: a 正解 vs どちらも誤り)、
     panel の区別だけで分ける対照 (質量の AUC)、GL の同式の対の正答率を panel ごとに (正解 vs c19 上位 10 本の同式の誤答)
  L  損の側: 同式で b が正解の分子を panel・ペプチドごとに数え、損の項の仮定の幅 (Jeffreys) を作る
  H  GL の被覆: 調停の対象 (a ≠ b) のうち a・b 両方に GL2 / GL1 の点がある率、a が c19 上位 10 本 (GL2 の点付けの範囲) にいる率
規則 R0 / R1 / R0s / R0 式違いは data/processed/next-ideas/ni_count.py の docstring で数える前に固定されたもの (再定義しない)。
癖のモデル Q はこの script で足す (結果を見て規則を足さない: Q は「分子式が同じかだけ」の 1 本だけ)。
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p091_prep.py
"""
import json, math, os, sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # data/ は main の実体へのリンク
NI = os.path.join(ROOT, 'data/processed/next-ideas')
FUN = os.path.join(ROOT, 'data/processed/arch_funnel/p086_rank')
GLA = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-glacier')
OUT = os.path.join(ROOT, 'experiments/evidence/p091-prep')
PQ = os.path.join(ROOT, 'data/processed/p091/prep')     # 分子ごとの表は git の外 (rules §7)
sys.path.insert(0, NI); sys.path.insert(0, GLA); sys.path.insert(0, os.path.join(ROOT, 'src'))
from ni_keys import load_gl1, load_gl2, PANELS  # noqa: E402
import gl_fuse  # noqa: E402

ALPHA, KRR, GL_LAM = 0.6, 3.0, 1.0     # cell 29 (fuse2) と同じ
FS = (0.25, 0.40, 0.52)
os.makedirs(OUT, exist_ok=True); os.makedirs(PQ, exist_ok=True)


def _raw(s):
    """cell 29 の _form2 (中性化しない CalcMolFormula、parse 不能は s) とペプチド (アミド 3 本以上、PROP-047) と重原子組成"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    if m is None:
        return s, s, False, None
    pat = Chem.MolFromSmarts('[CX3](=O)[NX3]')
    hv = {}
    for a in m.GetAtoms():
        if a.GetSymbol() != 'H':
            hv[a.GetSymbol()] = hv.get(a.GetSymbol(), 0) + 1
    return s, CalcMolFormula(m), len(m.GetSubstructMatches(pat)) >= 3, tuple(sorted(hv.items()))


def rr(r):
    return 0.0 if r is None or (isinstance(r, float) and math.isnan(r)) else 1.0 / r


def main():
    import rdkit
    assert rdkit.__version__ == '2026.03.3', rdkit.__version__
    T = pd.read_parquet(os.path.join(NI, 'tok.parquet'))
    KEY = dict(zip(T.smiles, T.key)); FORM = dict(zip(T.smiles, T.form))
    LS, GL1, GL2, PER = {}, {}, {}, []
    for p in PANELS:
        L = pd.read_parquet(os.path.join(FUN, p, 'lists.parquet'))
        for v, g in L.groupby('variant'):
            for m, s in zip(g.molecule_id.astype(str), g.smiles.astype(str)):
                LS[(v, m)] = [x for x in s.split(';') if x and x != 'CCO']
        GL1.update(load_gl1(p)); GL2.update(load_gl2(p))
        PER.append(pd.read_parquet(os.path.join(FUN, p, 'per.parquet')).assign(panel=p))
    PER = pd.concat(PER); PER['molecule_id'] = PER.molecule_id.astype(str)
    MASS = dict(zip(PER.molecule_id, PER.target))
    truth = {}
    for d in ('e180_all1572', 'mb116'):
        t = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', d, 'truth.parquet'))
        truth.update(dict(zip(t.molecule_id.astype(str), t.key)))
        if 'smiles' in t.columns:
            pass
    G = pd.read_parquet(os.path.join(NI, 'per_glarb.parquet'))
    G['molecule_id'] = G.molecule_id.astype(str)
    S = {}

    toks = set()
    for (v, m), L in LS.items():
        if v in ('v4', 'eng', 'f80', 'c19', 'post'):
            toks.update(L)
    toks = sorted(toks)
    w = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    with Pool(w) as P:
        rows = P.map(_raw, toks, chunksize=256)
    RAW = {s: f for s, f, _, _ in rows}; PEP = {s: p for s, _, p, _ in rows}; HV = {s: h for s, _, _, h in rows}
    nokey = [s for s in toks if s not in KEY]
    if nokey:
        from casmi.metric import metric_key
        for s in nokey:
            try:
                KEY[s] = metric_key(s)
            except Exception:
                KEY[s] = None
    S['n_tokens'] = len(toks); S['n_tokens_key_added'] = len(nokey)

    def mid_(s):                                  # cell 29 の metric_identity = (ik14, 重原子組成)
        k = KEY.get(s)
        return (k, HV.get(s)) if k else None

    def fuse2(vs, es, n=80):
        sc, smi_of = {}, {}
        for cands, wt in ((vs, 1.0), (es, ALPHA)):
            seen = set()
            for s in cands:
                k = mid_(s)
                if k is None or k in seen:
                    continue
                seen.add(k)
                sc[k] = sc.get(k, 0.0) + wt / (KRR + len(seen))
                smi_of.setdefault(k, s)
        order = sorted(sc, key=lambda k: -sc[k])[:n]
        return [smi_of[k] for k in order], [sc[k] for k in order]

    # ------------------------------------------------------------ M: 機序 (cell 29 の群の中の GL 並べ替え)
    idn = dict(f80_same=0, f80_n=0, c19_same=0, c19_n=0)
    mech = []
    pmh = PER[PER.has_mh.astype(bool)]
    for m in pmh.molecule_id:
        v4, eng, f80, c19 = (LS.get((s, m), []) for s in ('v4', 'eng', 'f80', 'c19'))
        if not v4:
            continue
        fsm, fsc = fuse2(v4, eng) if eng else (v4, None)
        idn['f80_n'] += 1; idn['f80_same'] += int(fsm == f80)
        g1 = {c: x for c, x in (GL1.get(m) or {}).items() if x is not None}
        if fsc is None or not g1:
            continue
        o = gl_fuse.rerank_multi(fsm, [KEY.get(x) for x in fsm], fsc, [RAW.get(x, x) for x in fsm], [{}, g1], [0.0, GL_LAM], top_n=len(fsm))
        re19 = [fsm[i] for i in o][:25]
        idn['c19_n'] += 1; idn['c19_same'] += int(re19 == c19[:25])
        row = G[(G.molecule_id == m)]
        if row.empty:
            continue
        r = row.iloc[0]
        if not (r.a_correct or r.b_correct):
            continue
        a, b = v4[0], LS[('post', m)][0]
        ka = {mid_(x): i for i, x in enumerate(fsm)}
        ia, ib = ka.get(mid_(a)), ka.get(mid_(b))
        fa, fb = RAW.get(a, a), RAW.get(b, b)
        grp = [i for i, x in enumerate(fsm) if RAW.get(x, x) == fa] if ia is not None else []
        ga, gb = g1.get(a), g1.get(b)
        if ga is None and KEY.get(a):
            ga = next((x for c, x in g1.items() if KEY.get(c) == KEY.get(a)), None)
        if gb is None and KEY.get(b):
            gb = next((x for c, x in g1.items() if KEY.get(c) == KEY.get(b)), None)
        zr = zg = None
        if ia is not None and ib is not None and fa == fb:
            gv = [g1.get(fsm[i]) for i in grp]
            zr_l = gl_fuse._z([fsc[i] for i in grp]); zg_l = gl_fuse._z(gv)
            pa, pb = grp.index(ia), grp.index(ib)
            zr = zr_l[pa] - zr_l[pb]; zg = zg_l[pa] - zg_l[pb]
        if ia is None or ib is None:
            cat = 'C0_not_in_f80'
        elif fa != fb:
            cat = 'C1_raw_formula_differs'
        elif ga is None or gb is None:
            cat = 'C2_gl1_missing'
        elif not ga > gb:
            cat = 'C3_gl1_prefers_b'
        elif len(grp) == 2:
            cat = 'C4_two_member_tie'
        elif zr is not None and zr + GL_LAM * zg <= 0:
            cat = 'C5_rrf_gap_wins'
        else:
            cat = 'C6_other'
        mech.append(dict(molecule_id=m, grp=r.grp, a_correct=bool(r.a_correct), b_correct=bool(r.b_correct), cat=cat, ia=ia, ib=ib,
                         grp_size=len(grp), zr_ab=zr, zg_ab=zg, gl1_prefers_a=(ga is not None and gb is not None and ga > gb),
                         gl2_prefers_a=bool(r.prefer_a) if r.src == 2 else None, a_eng=any(mid_(x) == mid_(a) for x in eng),
                         b_eng=any(mid_(x) == mid_(b) for x in eng), b_eng_rank=next((j + 1 for j, x in enumerate(eng) if mid_(x) == mid_(b)), None),
                         a_c19_pos=next((j + 1 for j, x in enumerate(c19) if mid_(x) == mid_(a)), None)))
    M = pd.DataFrame(mech)
    S['identity'] = idn
    S['mechanism'] = {}
    for gname, sub in (('E180_MH_a_correct', M[(M.grp == 'E180_MH') & M.a_correct]), ('MB116_b_correct', M[(M.grp == 'MB116') & M.b_correct]),
                       ('E180_MH_b_correct', M[(M.grp == 'E180_MH') & M.b_correct])):
        S['mechanism'][gname] = dict(n=int(len(sub)), cat=sub.cat.value_counts().to_dict(),
                                     grp_size=sub.grp_size.value_counts().sort_index().to_dict(),
                                     a_in_eng=int(sub.a_eng.sum()), b_in_eng=int(sub.b_eng.sum()),
                                     b_eng_rank=sub.b_eng_rank.value_counts(dropna=False).sort_index().head(10).to_dict(),
                                     zr_ab_median=None if sub.zr_ab.isna().all() else round(float(sub.zr_ab.median()), 3),
                                     zg_ab_median=None if sub.zg_ab.isna().all() else round(float(sub.zg_ab.median()), 3),
                                     a_c19_top10=int((sub.a_c19_pos.fillna(99) <= 10).sum()),
                                     gl1_gl2_agree=int(((sub.gl1_prefers_a == sub.gl2_prefers_a) & sub.gl2_prefers_a.notna()).sum()),
                                     gl2_scored=int(sub.gl2_prefers_a.notna().sum()))
    M.to_parquet(os.path.join(PQ, 'mech.parquet'), index=False)

    # ------------------------------------------------------------ Q: panel の癖
    G['mass'] = G.molecule_id.map(MASS)
    e = G[(G.grp == 'E180_MH') & G.a_correct]; mb = G[(G.grp == 'MB116') & G.b_correct]

    def lr(tp, tn_, fp, fn_):
        return dict(TPR=f'{tp}/{tn_}', FPR=f'{fp}/{fn_}', LR_add0p5=round(((tp + .5) / (tn_ + 1)) / ((fp + .5) / (fn_ + 1)), 2))
    rules = {'Q_sameform': lambda d: d.same_form, 'R0_gl': lambda d: d.prefer_a, 'R0s_sameform_gl': lambda d: d.prefer_a & d.same_form,
             'R1_z1': lambda d: d.zdiff.fillna(-9) >= 1.0}
    S['quirk'] = dict(cross_panel_LR={k: lr(int(f(e).sum()), len(e), int(f(mb).sum()), len(mb)) for k, f in rules.items()})

    def auc(pos, neg):
        pos, neg = np.asarray(pos, float), np.asarray(neg, float)
        if len(pos) == 0 or len(neg) == 0:
            return None
        gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        return round(float(gt / (len(pos) * len(neg))), 3)
    S['quirk']['panel_id_AUC'] = dict(
        mass_low_is_E180=auc(-e.mass, -mb.mass), sameform=auc(e.same_form.astype(float), mb.same_form.astype(float)),
        gl_zdiff=auc(e.zdiff.dropna(), mb.zdiff.dropna()),
        gl_zdiff_within_sameform=auc(e[e.same_form].zdiff.dropna(), mb[mb.same_form].zdiff.dropna()),
        mass_E180_median=round(float(e.mass.median()), 1), mass_MB116_median=round(float(mb.mass.median()), 1))
    # panel の中の対比 (同じ panel・同じ分子式の a ≠ b): a 正解 vs どちらも誤り
    from scipy.stats import fisher_exact, mannwhitneyu
    inp = {}
    for gname in ('E180_MH', 'MB116'):
        x = G[(G.grp == gname) & G.same_form & (G.src > 0)]
        A, N, B = x[x.a_correct], x[~x.a_correct & ~x.b_correct], x[x.b_correct]
        tab = [[int(A.prefer_a.sum()), int((~A.prefer_a).sum())], [int(N.prefer_a.sum()), int((~N.prefer_a).sum())]]
        inp[gname] = dict(a_correct=f'{tab[0][0]}/{len(A)}', neither=f'{tab[1][0]}/{len(N)}', b_correct=f'{int(B.prefer_a.sum())}/{len(B)}',
                          fisher_p_a_vs_neither=(round(float(fisher_exact(tab)[1]), 5) if len(A) and len(N) else None),
                          zdiff_AUC_a_vs_neither=auc(A.zdiff.dropna(), N.zdiff.dropna()),
                          mwu_p=(round(float(mannwhitneyu(A.zdiff.dropna(), N.zdiff.dropna()).pvalue), 5) if len(A) > 1 and len(N) > 1 else None))
    S['quirk']['in_panel_sameform'] = inp

    # GL の同式の対の正答率 (panel ごと、正解 vs c19 上位 10 本の同じ中性化式の誤答、GL2 が両方にあれば GL2、無ければ GL1)
    def glv(m, s, src):
        d = (GL2 if src == 2 else GL1).get(m) or {}
        v = d.get(s)
        if v is None and KEY.get(s):
            v = next((x for c, x in d.items() if x is not None and KEY.get(c) == KEY.get(s)), None)
        return v if (v is not None and math.isfinite(v)) else None
    pair = []
    for m, panel, has_mh in zip(PER.molecule_id, PER.panel, PER.has_mh):
        if not has_mh:
            continue
        L = LS.get(('c19', m), [])[:10]
        tk = truth[m]
        t = next((x for x in L if KEY.get(x) == tk), None)
        if t is None:
            continue
        ft = FORM.get(t)
        for d in L:
            if KEY.get(d) == tk or KEY.get(d) is None or FORM.get(d) != ft:
                continue
            for src in (2, 1):
                vt, vd = glv(m, t, src), glv(m, d, src)
                if vt is not None and vd is not None:
                    pair.append(dict(molecule_id=m, panel=('MB116' if panel == 'mb116' else 'E180_MH'), pep=PEP.get(t, False), src=src,
                                     win=float(vt > vd) + 0.5 * float(vt == vd)))
                    break
    PP = pd.DataFrame(pair)
    mol = PP.groupby(['panel', 'molecule_id']).agg(acc=('win', 'mean'), pep=('pep', 'first')).reset_index()
    rng = np.random.default_rng(0)

    def boot(x):
        x = np.asarray(x, float)
        if len(x) < 2:
            return None
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return [round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]
    pa = {}
    for lab, sel in (('E180_MH', mol.panel == 'E180_MH'), ('MB116', mol.panel == 'MB116'), ('MB116_nonpep', (mol.panel == 'MB116') & ~mol.pep),
                     ('MB116_pep', (mol.panel == 'MB116') & mol.pep)):
        x = mol[sel]
        pa[lab] = dict(n_mol=int(len(x)), n_pairs=int(PP[PP.molecule_id.isin(x.molecule_id)].shape[0]),
                       acc_mol_mean=round(float(x.acc.mean()), 3) if len(x) else None, ci=boot(x.acc))
    S['quirk']['gl_sameform_pair_acc'] = pa
    PP.to_parquet(os.path.join(PQ, 'pairs.parquet'), index=False)

    # 規則ごとの ΔMRR と D(f) (Q を足す。R0・R0s・R1 は ni_count と同じ d_new)
    pm = PER[['molecule_id', 'panel', 'has_mh']].copy()
    pm['grp'] = np.where(pm.panel == 'mb116', 'MB116', np.where(pm.has_mh, 'E180_MH', 'E180_noMH'))
    rd = {}
    for k, f in [('none', lambda d: d.same_form & False)] + list(rules.items()):
        sel = f(G)
        dd = pd.Series(0.0, index=pm.molecule_id.values)
        x = G[sel]
        dd.loc[x.molecule_id.values] = x.d_new.values
        blk = {}
        for gname in ('E180_MH', 'MB116'):
            v = dd[pm.grp.values == gname]
            blk[gname] = dict(n=int(len(v)), dmrr=round(float(v.mean()), 5), se=round(float(v.std(ddof=1) / math.sqrt(len(v))), 5),
                              n_up=int((v > 1e-12).sum()), n_down=int((v < -1e-12).sum()), n_fire=int(x.grp.eq(gname).sum()),
                              ex2=round(float((v ** 2).mean()), 5))
        blk['D'] = {str(fv): round(blk['E180_MH']['dmrr'] * fv + blk['MB116']['dmrr'] * (1 - fv), 5) for fv in FS}
        mbx = G[sel & (G.grp == 'MB116')]
        blk['MB116_down_pep'] = int(sum(PEP.get(LS[('post', m)][0], False) for m, dn in zip(mbx.molecule_id, mbx.d_new) if dn < 0))
        rd[k] = blk
    S['rules'] = rd

    # ------------------------------------------------------------ L: 損の側
    from scipy.stats import beta
    los = {}
    for gname in ('E180_MH', 'MB116'):
        x = G[(G.grp == gname) & G.b_correct]
        xs = x[x.same_form]
        btok = {m: LS[('post', m)][0] for m in xs.molecule_id}
        los[gname] = dict(b_correct=int(len(x)), b_correct_sameform=int(len(xs)), sameform_scored=int((xs.src > 0).sum()),
                          sameform_prefer_a=int(xs.prefer_a.sum()), sameform_z1=int((xs.zdiff.fillna(-9) >= 1).sum()),
                          sameform_nonpep=int(sum(not PEP.get(btok[m], False) for m in xs.molecule_id)),
                          sameform_nonpep_prefer_a=int(sum((not PEP.get(btok[m], False)) and p for m, p in zip(xs.molecule_id, xs.prefer_a))))
    k_, n_ = los['MB116']['sameform_prefer_a'], los['MB116']['sameform_scored']
    q_hi = float(beta.ppf(0.975, k_ + .5, n_ - k_ + .5))
    rate = los['MB116']['b_correct_sameform'] / 116
    rate_hi = float(beta.ppf(0.975, los['MB116']['b_correct_sameform'] + .5, 116 - los['MB116']['b_correct_sameform'] + .5))
    los['assumption'] = dict(p_prefer_a_given_bsame=round(k_ / n_, 3), p_prefer_a_hi=round(q_hi, 3), rate_bsame=round(rate, 4), rate_bsame_hi=round(rate_hi, 4),
                             loss_per_fire=-0.5, loss_point=round(-0.5 * rate * k_ / n_ * (n_ / los['MB116']['b_correct_sameform']), 5),
                             loss_hi=round(-0.5 * rate_hi * q_hi, 5))
    gain = rd['R0s_sameform_gl']['E180_MH']['dmrr']
    los['D_R0s'] = {str(fv): dict(point=round(gain * fv + los['assumption']['loss_point'] * (1 - fv), 5),
                                 pess=round(gain * fv + los['assumption']['loss_hi'] * (1 - fv), 5)) for fv in FS}
    S['loss_side'] = los

    # ------------------------------------------------------------ H: GL の被覆 (調停の対象 a ≠ b)
    cov = {}
    for gname in ('E180_MH', 'MB116', 'E180_noMH'):
        x = G[G.grp == gname]
        a_pos = []
        for m in x.molecule_id:
            a = LS[('v4', m)][0]
            a_pos.append(next((j + 1 for j, y in enumerate(LS[('c19', m)]) if mid_(y) == mid_(a)), None))
        a_pos = pd.Series(a_pos, dtype=float)
        cov[gname] = dict(n_disagree=int(len(x)), both_gl2=int((x.gl2_a & x.gl2_b).sum()), both_gl1=int((x.gl1_a & x.gl1_b).sum()),
                          scored_any=int((x.src > 0).sum()), a_in_c19_top10=int((a_pos <= 10).sum()))
    S['coverage'] = cov

    # ------------------------------------------------------------ LB の帯の材料 (R0s / R1、f 0.40、伝わり 0.3 / 1.0、n_public 400)
    lb = {}
    for k in ('R0s_sameform_gl', 'R1_z1'):
        b = rd[k]
        for t in (0.3, 1.0):
            d40 = b['D']['0.4'] * t
            ex2 = t * (0.4 * b['E180_MH']['ex2'] + 0.6 * b['MB116']['ex2'])
            se = math.sqrt(max(ex2 - d40 ** 2, 0) / 400)
            band = 1.96 * math.sqrt(se ** 2 + 0.01 ** 2)
            lb[f'{k}|t{t}'] = dict(center=round(d40, 4), se=round(se, 4), band_95=round(band, 4))
    S['lb_band'] = lb
    json.dump(S, open(os.path.join(OUT, 'prep.json'), 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps(S, ensure_ascii=False, default=str, indent=1))


if __name__ == '__main__':
    main()
