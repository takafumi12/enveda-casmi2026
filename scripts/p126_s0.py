"""PROP-126 段 0 (.venv、CPU): C (β″_abs・δ) が正しい候補を覆す原因の切り分け。規則は experiments/evidence/p126-rule/rules.json (値を見る前に凍結)。
  (a) C の失敗を e1 × library の 4 群 (正解が e1 の 1 位か × lib の 1 位か) に分けて損・正味の寄与 (J-c1np・J-c1x・MM2-A、D3 の cell も)
  (b) A が正解を C の勝者より上に置く (A_right) 損の割合 a_right
  (c) 列群 (A・e1・GL/ICE・lib + 記述の 4 群) の TreeSHAP を引いた flip の割合 f_G と、決定の対 (C の 1 位 vs 正解) の raw の差の列群への分解
  (d) e1 の 1 位の守りの gate 0 (θ の格子に 0、crc32(molecule_id) % 2 で選ぶ半分 / 読む半分、目的 D3_tt)
  (e) 学習 (h ∪ h_c1″) の E1 (合意 ∧ 正解 ∧ 強い別候補)・E1n (合意して誤り)・E2 (np 型) の数・合意の正解率・水準
学習: p123_fit の h_table・train・rel・aprime_swap と p123-rule/trees.json の木の数で 2 腕 × 8 seed を学び直す (H0 = p123/pred/ranks.pkl と全分子一致)。
基準: J = v5_J−′ (p124/v5jp)、MM2-A・9 lane = v5 (p119/s1_per_mol_final の base)。p124_s0 の bases・truth_info・boot_share を流用。
出力: experiments/evidence/p126-s0/{identity.json, s0.json} (集計だけ)・data/processed/p126/s0/ (分子ごとの表、git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p126_s0.py
       (smoke: P126_S0_SEEDS=7 P126_S0_EV=<scratch> P126_S0_OUT=<scratch>)
"""
import json, os, pickle, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p123_fit as P  # noqa: E402
import p120_fit as FT  # noqa: E402
import p124_s0 as S4  # noqa: E402
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_J = _p132_load('judge')

PR = P.PR
EV = os.environ.get('P126_S0_EV', os.path.join(ROOT, 'experiments/evidence/p126-s0'))
OUT = os.environ.get('P126_S0_OUT', os.path.join(PR, 'p126/s0'))
SEEDS = [int(x) for x in os.environ.get('P126_S0_SEEDS', '').split(',') if x] or P.SEEDS8
NS = len(SEEDS)
RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p126-rule/rules.json')))
GRP = {'b2_abs': RULES['c_group_flip']['groups_b2_abs'], 'c_rel': RULES['c_group_flip']['groups_c_rel']}
MAIN4 = ['A', 'e1', 'glice', 'lib']
SHAP_LANES = ['j_c1np', 'j_c1x', 'mm2a_0', 'mm2a_1', 'mm2a_2']
MM2A = ['mm2a_0', 'mm2a_1', 'mm2a_2']
THETA = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf]
TH_LBL = ['0', '0.25', '0.5', '1', '2', '4', 'inf']
G4 = ['both', 'e1only', 'libonly', 'neither', 'cover']
NB, BSEED = 2000, 20261103
T0 = time.time()
for _p in ('p123/', 'p122/', 'p120/', 'p124/'):
    assert not OUT.startswith(os.path.join(PR, _p)), '他の PROP の保存物に書かない'


def log(*a):
    print(f'[p126 s0 {time.time()-T0:.0f}s]', *a, flush=True)


def ranked(F, prob, raw):
    """FT.ranks と同じ規則で並べ、metric key の重複を除いた表 (pos は上限なし)"""
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=prob, r=raw, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                          y=F.y.values, e1top=(F.e1_rank == 1).values, i=np.arange(len(F))))
    D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
    D['pos'] = D.groupby('m').cumcount() + 1
    return D


def tpos(D):
    return D[D.y].groupby('m').pos.min()


cap_rr = _J.cap_rr   # PROP-132 R1 (src/casmi/judge.py)


def load_lanes():
    L9 = P.lanes9()
    FL = {}
    for l in L9 + ['j_c1np', 'j_c1x']:
        if l == 'j_c1np':
            F = pd.read_parquet(P.JC1NP)
        elif l == 'j_c1x':
            F = pd.read_parquet(P.JC1X)
        else:
            F = pd.read_parquet(os.path.join(P.FEAT120, f'{l}.parquet'))
            F['molecule_id'] = F.molecule_id.astype(str)
            if l != 'jnp_c1':
                F, _ = P.aprime_swap(F, l)
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), (l, '正解の行が 0')
        FL[l] = P.rel(F, 'molecule_id').reset_index(drop=True)
    return FL


def mol_info(F):
    """truth_info + 合意の旗 (e1 の 1 位の key と lib の 1 位の key が同じ)・4 群"""
    t = S4.truth_info(F)
    k = F.mkey.fillna('#' + F.key)
    e1k = pd.Series(k[F.e1_rank == 1].values, index=F.molecule_id[F.e1_rank == 1].values).groupby(level=0).agg(set)
    lbk = pd.Series(k[(F.lib_rank == 1) & (F.lib > 0)].values, index=F.molecule_id[(F.lib_rank == 1) & (F.lib > 0)].values).groupby(level=0).agg(set)
    t['agree'] = [bool(e1k.get(m, set()) & lbk.get(m, set())) for m in t.index]
    g = np.where(~t.in_set, 'cover', np.where(t.truth_e1top & t.truth_libtop, 'both', np.where(t.truth_e1top, 'e1only',
                 np.where(t.truth_libtop, 'libonly', 'neither'))))
    t['g4'] = g
    t['agree_wrong'] = t.agree & (t.g4 != 'both')
    return t


def per_lane(a, sd, l, F, bst, feats, shap):
    """1 腕 × 1 seed × 1 lane の分子ごとの行"""
    Xf = F[feats]
    prob = bst.predict(Xf); raw = bst.predict(Xf, raw_score=True)
    D = ranked(F, prob, raw)
    tp = tpos(D)
    top = D[D.pos == 1].set_index('m')
    # e1 の守り: e = e1 の 1 位の行のうち点が最大の key (重複除去後の代表の行)、w = 1 位
    E = D[D.e1top].groupby('m').head(1).set_index('m')
    mids = sorted(F.molecule_id.unique())
    rec = pd.DataFrame(index=mids)
    rec['tpos'] = tp.reindex(mids).fillna(0).astype(int).values           # 0 = 正解が集合に居ない
    rec['r_c'] = np.where((rec.tpos >= 1) & (rec.tpos <= 25), rec.tpos, 0)
    rec['top_i'] = top.i.reindex(mids).values
    rec['e_pos'] = E.pos.reindex(mids).fillna(0).astype(int).values
    rec['gap_we'] = (top.r.reindex(mids) - E.r.reindex(mids)).values
    ti = F.A_a_rank.values
    rec['top_a_rank'] = ti[rec.top_i.values.astype(int)]
    out = dict(rec=rec, extra={})
    if shap:
        ct = bst.predict(Xf, pred_contrib=True)
        h2 = float(np.abs(ct.sum(1) - raw).max())
        # 決定の対: 正解の最良の行 (C の点で最大の正解の行)
        Yb = D[D.y].groupby('m').head(1).set_index('m')
        it = Yb.i.reindex(mids)
        for G, cols in GRP[a].items():
            idx = [feats.index(c) for c in cols]
            sG = raw - ct[:, idx].sum(1)
            DG = ranked(F, sG, sG)   # raw で並べる (p124 の flip と同じ、sigmoid の飽和の同点を避ける)
            rec[f'r_{G}'] = tpos(DG).reindex(mids).fillna(0).astype(int).values
            phi = ct[:, idx].sum(1)
            ok = it.notna().values
            mG = np.full(len(mids), np.nan)
            mG[ok] = phi[rec.top_i.values[ok].astype(int)] - phi[it.values[ok].astype(int)]
            rec[f'm_{G}'] = mG
        ok = it.notna().values
        mt = np.full(len(mids), np.nan)
        mt[ok] = raw[rec.top_i.values[ok].astype(int)] - raw[it.values[ok].astype(int)]
        rec['m_tot'] = mt
        rec['m_sumG'] = rec[[f'm_{G}' for G in GRP[a]]].sum(axis=1, min_count=1) + 0.0
        # 列群に入らない列の寄与 (b2_abs は 28 列全部が群に入る、c_rel も 20 列全部)
        allc = sum(GRP[a].values(), [])
        assert sorted(allc) == sorted(feats), (a, '列群が特徴の全部を覆わない', set(feats) - set(allc))
        out['extra']['H2'] = h2
    # 守りの θ ごとの正解の位置
    tpv, epv, gap = rec.tpos.values, rec.e_pos.values, rec.gap_we.values
    for th, lb in zip(THETA, TH_LBL):
        prot = (epv > 1) & (gap < th)
        npos = np.where(~prot | (tpv == 0), tpv, np.where(tpv == epv, 1, np.where(tpv < epv, tpv + 1, tpv)))
        rec[f'g_{lb}'] = np.where((npos >= 1) & (npos <= 25), npos, 0)
        rec[f'gp_{lb}'] = prot
    w_fl = [S4.winner_flag(F, int(i)) for i in rec.top_i.values]
    rec['winner'] = [w for w, _ in w_fl]
    rec['top_is_truth'] = F.y.values[rec.top_i.values.astype(int)]
    rec.index.name = 'molecule_id'
    return out


def train_all(T, FL, TR_):
    rk123 = pickle.load(open(os.path.join(PR, 'p123/pred/ranks.pkl'), 'rb'))
    rows, H0, H2 = [], {}, {}
    for a, feats in (('b2_abs', P.F_ABS), ('c_rel', P.F_REL)):
        n = TR_['arms'][a]['n_trees']
        for sd in SEEDS:
            bst = P.train(T, feats, sd, n)
            assert bst.current_iteration() == n
            for l, F in FL.items():
                o = per_lane(a, sd, l, F, bst, feats, l in SHAP_LANES)
                rec = o['rec']
                ref = rk123[(a, sd)]
                H0[f'{a}|{l}|{sd}'] = int(sum(int(r) != int(ref.get((l, m), 0)) for m, r in rec.r_c.items()))
                if 'H2' in o['extra']:
                    H2[f'{a}|{l}|{sd}'] = o['extra']['H2']
                rows.append(rec.reset_index().assign(arm=a, lane=l, seed=sd))
            log(a, sd, 'done', 'H0 不一致', sum(v for k, v in H0.items() if k.startswith(f'{a}|') and k.endswith(f'|{sd}')))
    C = pd.concat(rows, ignore_index=True)
    idn = dict(H0=dict(n_mismatch=int(sum(H0.values())), by={k: v for k, v in H0.items() if v}, n_cells=len(H0), pass_=bool(sum(H0.values()) == 0)),
               H2=dict(max_abs=float(max(H2.values())), pass_=bool(max(H2.values()) < 1e-6)))
    return C, idn


# ---------------- 集計 ----------------
def share_ci(num_by_mol, den_by_mol):
    return S4.boot_share(num_by_mol, den_by_mol)


def cell_frame(C, a, l, base_rr, MI):
    """分子 × seed の表に基準・d1・群を足す"""
    D = C[(C.arm == a) & (C.lane == l)].copy()
    D = D[D.molecule_id.isin(base_rr.index)]
    D['rr_c'] = cap_rr(D.r_c)
    D['rr_b'] = base_rr.reindex(D.molecule_id).values
    assert D.rr_b.notna().all()
    D['d1'] = D.rr_c - D.rr_b
    mi = MI[l].reindex(D.molecule_id)
    for c in ('g4', 'agree', 'agree_wrong', 'np', 'a_rank', 'in_set', 'msg'):
        if c in mi.columns:
            D[c] = mi[c].values
    D['A_right'] = D.a_rank.values < D.top_a_rank.values
    D['A_top'] = D.a_rank.values == 1
    D['top1_loss'] = (D.d1 < 0) & (D.rr_b == 1.0)
    return D


def four_groups(D):
    mids = sorted(D.molecule_id.unique())
    L = D[D.d1 < 0]; Gn = D[D.d1 > 0]
    loss_tot = L.d1.sum() / NS
    out = dict(n_mol=len(mids), d1_total=float(D.d1.sum() / NS), loss_total=float(loss_tot), gain_total=float(Gn.d1.sum() / NS),
               top1_loss_total=float(L[L.top1_loss].d1.sum() / NS), groups={})
    Mloss = L.groupby(['molecule_id', 'g4']).d1.sum().unstack(fill_value=0.0).reindex(mids, fill_value=0.0)
    den = Mloss.sum(axis=1).values
    net_tot = D.d1.sum() / NS
    for g in G4:
        x = D[D.g4 == g]
        lo = x[x.d1 < 0]; ga = x[x.d1 > 0]
        r = dict(n_mol=int(x.molecule_id.nunique()), loss=float(lo.d1.sum() / NS), gain=float(ga.d1.sum() / NS), net=float(x.d1.sum() / NS),
                 top1_loss=float(lo[lo.top1_loss].d1.sum() / NS), n_loss_mol=int(lo.molecule_id.nunique()))
        r['loss_share'] = share_ci(Mloss[g].values if g in Mloss.columns else np.zeros(len(mids)), den) if loss_tot else None
        r['net_share_of_total'] = float(r['net'] / net_tot) if net_tot else None
        if g == 'neither':
            for fl in (True, False):
                y = x[x.agree_wrong == fl]
                r[f'agree_wrong_{fl}'] = dict(n_mol=int(y.molecule_id.nunique()), loss=float(y[y.d1 < 0].d1.sum() / NS), net=float(y.d1.sum() / NS))
        # C の 1 位の相手 (損)
        r['winner_loss'] = {k: float(v / NS) for k, v in lo.groupby('winner').d1.sum().items()}
        # A の向き (損)
        r['A_right_loss'] = float(lo[lo.A_right].d1.sum() / NS)
        r['A_top_loss'] = float(lo[lo.A_top].d1.sum() / NS)
        if 'np' in x.columns:
            r['np_loss'] = float(lo[lo.np.astype(bool)].d1.sum() / NS)
        out['groups'][g] = r
    out['H1'] = dict(diff=float(abs(sum(out['groups'][g]['net'] for g in G4) - out['d1_total'])))
    out['H1']['pass_'] = bool(out['H1']['diff'] < 1e-9)
    return out


def a_right(D):
    mids = sorted(D.molecule_id.unique())
    L = D[D.d1 < 0]
    M = L.groupby('molecule_id').apply(lambda x: pd.Series(dict(tot=x.d1.sum(), ar=x.d1[x.A_right].sum(), atop=x.d1[x.A_top].sum()))).reindex(mids, fill_value=0.0)
    nl = D[D.d1 >= 0].drop_duplicates('molecule_id')
    return dict(a_right=share_ci(M.ar.values, M.tot.values), a_top=share_ci(M.atop.values, M.tot.values),
                n_cases=int(len(L)), n_cases_A_right=int(L.A_right.sum()), n_cases_A_top=int(L.A_top.sum()),
                amount_A_right=float(L[L.A_right].d1.sum() / NS), amount_total=float(L.d1.sum() / NS),
                no_loss_mol_A_top_frac=float(nl.A_top.mean()) if len(nl) else None)


def group_flip(D, a):
    mids = sorted(D.molecule_id.unique())
    L = D[D.d1 < 0].copy()
    out = {}
    for G in GRP[a]:
        L['fl'] = cap_rr(L[f'r_{G}'].values) >= L.rr_b.values
        M = L.groupby('molecule_id').apply(lambda x: pd.Series(dict(tot=x.d1.sum(), f=x.d1[x.fl].sum()))).reindex(mids, fill_value=0.0)
        out[G] = dict(f=share_ci(M.f.values, M.tot.values), n_cases=int(L.fl.sum()), main4=G in MAIN4)
    # 決定の対の差の分解
    Lm = L[L.m_tot.notna()]
    H4 = float(np.abs(Lm.m_tot - Lm.m_sumG).max()) if len(Lm) else 0.0
    mt = Lm.m_tot.sum()
    marg = {G: dict(net_share=float(Lm[f'm_{G}'].sum() / mt) if mt else None,
                    mean=float(Lm[f'm_{G}'].mean())) for G in GRP[a]}
    big = Lm[[f'm_{G}' for G in GRP[a]]].idxmax(axis=1).str[2:].value_counts().to_dict()
    # 損の量で重みをつけた分解 (1 位の入れ替わりだけ = rr_b 1)
    T1 = Lm[Lm.top1_loss]
    mt1 = T1.m_tot.sum()
    marg_t1 = {G: float(T1[f'm_{G}'].sum() / mt1) if mt1 else None for G in GRP[a]}
    return dict(flip=out, margin=dict(n_cases=int(len(Lm)), mean_total=float(Lm.m_tot.mean()) if len(Lm) else None, by_group=marg,
                                      largest_group_cases=big, top1_loss_net_share=marg_t1), H4=dict(max_abs=H4, pass_=bool(H4 < 1e-6)))


def plan(res):
    m = res['main']
    g = m['four']['groups']
    sh = {k: (g[k]['loss_share']['point'] if g[k]['loss_share'] else 0.0) for k in G4}
    ci = {k: g[k]['loss_share'] for k in G4}
    ar = m['A_right']['a_right']
    fl = {G: m['flip']['flip'][G]['f']['point'] for G in MAIN4}
    E1c1 = res['e']['train']['by_layer']['C1']['E1']
    hits, border = [], []
    if ar['point'] < 0.5 and max(fl, key=fl.get) == 'A':
        hits.append('P1_Hprime')
    if ar['lo'] < 0.5 < ar['hi']:
        border.append('a_right の CI が 0.5 を跨ぐ')
    if sh['both'] >= 0.30 and E1c1 >= 30:
        hits.append('P2_agree_feat')
    if sh['both'] >= 0.30 and E1c1 < 30:
        hits.append('P3_Bprime_noex')
    if ci['both'] and ci['both']['lo'] < 0.30 < ci['both']['hi']:
        border.append('ℓ_both の CI が 0.30 を跨ぐ')
    if sh['both'] < 0.30 and sh['e1only'] >= 0.30:
        hits.append('P4_e1only')
    if ci['e1only'] and ci['e1only']['lo'] < 0.30 < ci['e1only']['hi']:
        border.append('ℓ_e1only の CI が 0.30 を跨ぐ')
    four = {k: sh[k] for k in ('both', 'e1only', 'libonly', 'neither')}
    if sh['both'] < 0.30 and max(four, key=four.get) == 'libonly':
        hits.append('P5_libonly')
    if not hits:
        hits.append('P6_neither')
    lev = res['e'].get('level_gap_e1raw')
    add = []
    if lev is not None and lev > 0.5 and any(h in ('P2_agree_feat', 'P4_e1only') for h in hits):
        add.append('B′ を併記 (E1・E2 の正解の e1_raw の水準の差 > 0.5)')
    return dict(main=hits[0], also=hits[1:], border=border, add=add, inputs=dict(loss_share=sh, a_right=ar['point'], flip=fl, E1_C1=E1c1),
                guard_option=bool(res['d']['pass']))


# ---------------- (d) e1 の守り ----------------
def guard(C, bases_j, S1):
    import p119_score as PS
    B = C[C.arm == 'b2_abs']
    half = lambda m: zlib.crc32(str(m).encode()) % 2
    # 分子ごとの 8 seed の RR の平均 (θ ごと)
    agg = {}
    for lb in TH_LBL:
        x = B.assign(rr=cap_rr(B[f'g_{lb}'].values)).groupby(['lane', 'molecule_id']).rr.mean()
        agg[lb] = x
    rr_c = B.assign(rr=cap_rr(B.r_c.values)).groupby(['lane', 'molecule_id']).rr.mean()
    assert np.allclose(rr_c.values, agg['0'].reindex(rr_c.index).values), 'θ = 0 が C と違う'
    S = S1.copy()
    S['h'] = S.molecule_id.map(half)
    cells = {c: PS.cell_mask(S, c) for c in ('C1', 'C2a', 'C2b')}
    J = {}
    for l in ('j_c1np', 'j_c1x'):
        b = bases_j[l]
        b = b[b.index.isin(set(B.molecule_id[B.lane == l]))]   # C の表に居る分子だけ (cell_frame と同じ)
        J[l] = pd.DataFrame(dict(molecule_id=b.index, base=b.values, h=[half(m) for m in b.index]))
    rng = np.random.default_rng(BSEED)

    def cell_d(lb, ref, hs):
        """cell ごとの (Δ の平均, Δ の配列)。ref = 'C' か 'base'"""
        o = {}
        for c, mk in cells.items():
            s = S[mk & S.h.isin(hs)]
            key = list(zip(s.lane, s.molecule_id))
            v = agg[lb].reindex(key).values
            assert not np.isnan(v).any(), (c, '守りの RR が無い分子')
            r = rr_c.reindex(key).values if ref == 'C' else s.base.values
            o[c] = v - r
        for l in ('j_c1np', 'j_c1x'):
            s = J[l][J[l].h.isin(hs)]
            key = [(l, m) for m in s.molecule_id]
            v = agg[lb].reindex(key).values
            assert not np.isnan(v).any()
            r = rr_c.reindex(key).values if ref == 'C' else s.base.values
            o[l] = v - r
        return o

    def summ(o, boot=False):
        m = {k: float(v.mean()) for k, v in o.items()}
        m['C1_np'] = (m['j_c1np'] + m['j_c1x']) / 2
        m['D3_tt'] = 0.2 * m['C1_np'] + 0.3 * m['C2a'] + 0.3 * m['C2b']
        m['D3'] = 0.2 * m['C1'] + 0.3 * m['C2a'] + 0.3 * m['C2b']
        m['G_C1'] = m['C1']
        if boot:
            bs = {k: np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)]) for k, v in o.items()}
            c1np = (bs['j_c1np'] + bs['j_c1x']) / 2
            dtt = 0.2 * c1np + 0.3 * bs['C2a'] + 0.3 * bs['C2b']
            d3 = 0.2 * bs['C1'] + 0.3 * bs['C2a'] + 0.3 * bs['C2b']
            for k, b in (('D3_tt', dtt), ('D3', d3), ('j_c1np', bs['j_c1np']), ('j_c1x', bs['j_c1x']), ('G_C1', bs['C1'])):
                m[f'{k}_ci'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        m['n'] = {k: int(len(v)) for k, v in o.items()}
        return m
    curve = {lb: dict(choose=summ(cell_d(lb, 'C', [0])), read=summ(cell_d(lb, 'C', [1])), both=summ(cell_d(lb, 'C', [0, 1])))
             for lb in TH_LBL}
    ch = {lb: curve[lb]['choose']['D3_tt'] for lb in TH_LBL}
    best = max(ch.values())
    sel = next(lb for lb in TH_LBL if ch[lb] >= best - 1e-12)
    rd = summ(cell_d(sel, 'C', [1]), boot=True)
    rd_base = summ(cell_d(sel, 'base', [1]), boot=True)
    c_base = summ(cell_d('0', 'base', [1]))
    passed = bool(sel != '0' and rd['D3_tt'] > 0 and rd['G_C1'] >= -0.006)
    # 守りで動いた分子の割合 (θ ごと、J-c1np・全 lane)
    moved = {lb: dict(j_c1np=float(B[B.lane == 'j_c1np'][f'gp_{lb}'].mean()), all=float(B[f'gp_{lb}'].mean())) for lb in TH_LBL}
    return dict(theta_sel=sel, choose_D3_tt=ch, read_vs_C=rd, read_vs_base=rd_base, read_C_vs_base=c_base, curve=curve,
                moved_frac=moved, pass_=passed, rule=RULES['d_e1_guard']['pass'])


# ---------------- (e) 学習の事例 ----------------
def case_counts(F, gcol):
    """問い (gcol) ごとに E1・E1n・E2・合意・水準"""
    k = F.mkey.fillna('#' + F.key)
    X = F.assign(k=k)
    rows = []
    for q, x in X.groupby(gcol, sort=False):
        y = x[x.y]
        if not len(y):
            continue
        tk = set(y.k)
        e1k = set(x.k[x.e1_rank == 1]); lbk = set(x.k[(x.lib_rank == 1) & (x.lib > 0)])
        ag = e1k & lbk
        agree = bool(ag)
        agree_true = bool(ag & tk)
        oth = x[~x.k.isin(tk)]
        strong = oth[(oth.A_a_rank == 1) | (oth.pc_rank == 1) | (oth.rank_fz == 1) | (oth.gl_rank == 1) | (oth.ice_rank == 1)]
        t1 = y.sort_values('lib_rank').iloc[0]
        e2 = bool((t1.lib_rank == 1) and (t1.lib > 0) and (np.nan_to_num(y.e1_raw.max(), nan=-np.inf) < 1) and not (y.e1_rank == 1).any())
        rows.append(dict(q=q, agree=agree, agree_true=agree_true, E1=agree_true and len(strong) > 0, E1n=agree and not agree_true, E2=e2,
                         t_e1raw=float(y.e1_raw.max()) if y.e1_raw.notna().any() else np.nan, t_lib=float(y.lib.max()) if y.lib.notna().any() else np.nan,
                         strong_Aa=float(strong.A_a.max()) if len(strong) else np.nan))
    return pd.DataFrame(rows)


def e_stage(T, FL, S1):
    out = dict(train=dict(by_layer={}), panels={})
    nq = T.drop_duplicates('qid').groupby('layer').size().to_dict()
    tot_w = {}
    for ly in ('C1', 'C2a', 'C2b'):
        Q = case_counts(T[T.layer == ly], 'qid')
        w = P.BASE_W[ly] / nq[ly]
        r = dict(n=int(len(Q)), weight_per_q=float(w), E1=int(Q.E1.sum()), E1n=int(Q.E1n.sum()), E2=int(Q.E2.sum()),
                 agree_frac=float(Q.agree.mean()), agree_prec=float(Q.agree_true.sum() / Q.agree.sum()) if Q.agree.any() else None,
                 n_agree=int(Q.agree.sum()))
        tot_w[ly] = (Q, w)
        out['train']['by_layer'][ly] = r
        if ly == 'C1':
            QC1 = Q
    # C が見る重みでの合意の正解率 (層を混ぜた)
    num = sum(Q.agree_true.sum() * w for Q, w in tot_w.values()); den = sum(Q.agree.sum() * w for Q, w in tot_w.values())
    out['train']['agree_prec_weighted'] = float(num / den) if den else None
    out['train']['agree_true_weight_share_C1'] = float(tot_w['C1'][0].agree_true.sum() * tot_w['C1'][1] / num) if num else None
    out['train']['agree_wrong_weight_share_by_layer'] = {ly: float((Q.agree & ~Q.agree_true).sum() * w / max(sum(((q.agree & ~q.agree_true).sum() * ww) for q, ww in tot_w.values()), 1e-12))
                                                       for ly, (Q, w) in tot_w.items()}
    import p119_score as PS
    c1 = S1[PS.cell_mask(S1, 'C1')]
    pans = {'j_c1np': FL['j_c1np'], 'j_c1x': FL['j_c1x'],
            'mm2a': pd.concat([FL[l][FL[l].molecule_id.isin(set(c1.molecule_id[c1.lane == l]))].assign(molecule_id=lambda d, l=l: l + ':' + d.molecule_id) for l in MM2A])}
    QP = {}
    for p, F in pans.items():
        Q = case_counts(F, 'molecule_id')
        QP[p] = Q
        out['panels'][p] = dict(n=int(len(Q)), E1=int(Q.E1.sum()), E1n=int(Q.E1n.sum()), E2=int(Q.E2.sum()), agree_frac=float(Q.agree.mean()),
                                agree_prec=float(Q.agree_true.sum() / Q.agree.sum()) if Q.agree.any() else None, n_agree=int(Q.agree.sum()))
    # 水準 (中央値)
    lev = {}
    for nm, Q in (('train_C1', QC1), ('j_c1np', QP['j_c1np']), ('j_c1x', QP['j_c1x']), ('mm2a', QP['mm2a'])):
        lev[nm] = {c: {k: (float(Q[Q[c]][v].median()) if Q[c].any() else None) for k, v in (('t_e1raw', 't_e1raw'), ('t_lib', 't_lib'), ('strong_Aa', 'strong_Aa'))}
                   for c in ('E1', 'E2')}
    out['level'] = lev
    gaps = [abs(lev['train_C1'][c]['t_e1raw'] - lev['j_c1np'][c]['t_e1raw']) for c in ('E1', 'E2')
            if lev['train_C1'][c]['t_e1raw'] is not None and lev['j_c1np'][c]['t_e1raw'] is not None]
    out['level_gap_e1raw'] = float(max(gaps)) if gaps else None
    return out


def main():
    import lightgbm as lgb  # noqa: F401
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    TR_ = json.load(open(os.path.join(P.EVR, 'trees.json')))
    X, base, cnt = P.h_table()
    R123 = P.load_rules()
    assert cnt == R123['train']['queries']['counts'], ('学習の問いが p123 の rules と違う', cnt)
    T = X[base].reset_index(drop=True)
    FL = load_lanes()
    log('lanes')
    MI = {l: mol_info(F) for l, F in FL.items()}
    import p123_v5j_score as VSC
    import p124_v5jp_spec as JP  # noqa: F401
    import p114_spec as SP
    MK = os.path.join(PR, 'p126/msg_keys.pkl')   # MSG の metric key (RDKit で ~10 分、版は rdkit 2026.03.3 固定なので使い回す)
    if os.path.exists(MK):
        MSG = pickle.load(open(MK, 'rb'))
    else:
        MSG = VSC.msg_keys()
        os.makedirs(os.path.dirname(MK), exist_ok=True); pickle.dump(MSG, open(MK, 'wb'))
    log('MSG', len(MSG))
    for l in ('j_c1np', 'j_c1x'):
        t = pd.read_parquet(os.path.join(SP.spec('v5jm_' + l)['comp'], 'truth.parquet'))
        T_ = dict(zip(t.molecule_id.astype(str), t.key))
        MI[l]['msg'] = [T_.get(m) in MSG for m in MI[l].index]
    CP = os.path.join(OUT, 'rows.parquet')
    if os.environ.get('P126_S0_REUSE') == '1':
        C = pd.read_parquet(CP); idn = json.load(open(os.path.join(EV, 'identity.json')))
        log('cache から', CP)
    else:
        C, idn = train_all(T, FL, TR_)
        C.to_parquet(CP, index=False)
        json.dump(idn, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('identity', json.dumps({k: v.get('n_mismatch', v.get('max_abs')) for k, v in idn.items()}))
    assert idn['H0']['pass_'] and idn['H2']['pass_'], ('H0/H2', idn)
    B = S4.bases()
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    res = dict(rules='experiments/evidence/p126-rule/rules.json', n_seed=NS, cells={})
    # (a)(b)(c) J と MM2-A
    for a in ('b2_abs', 'c_rel'):
        for l in ('j_c1np', 'j_c1x'):
            D = cell_frame(C, a, l, B[(l, 'v5jp')], MI)
            res['cells'][f'{a}|{l}|v5jp'] = dict(four=four_groups(D), A_right=a_right(D), flip=group_flip(D, a),
                                                  by_msg={str(v): four_groups(D[D.msg == v])['groups'] for v in (True, False)} if l.startswith('j_') else None)
        Dm = pd.concat([cell_frame(C, a, l, B[(l, 'v5')], MI).assign(molecule_id=lambda d, l=l: l + ':' + d.molecule_id) for l in MM2A])
        res['cells'][f'{a}|mm2a|v5'] = dict(four=four_groups(Dm), A_right=a_right(Dm), flip=group_flip(Dm, a))
        log(a, 'J・MM2-A 済み')
    # D3 の cell の 4 群 (β″_abs − v5、8 seed)
    import p119_score as PS
    d3c = {}
    for c in ('C1', 'C2a', 'C2b'):
        s = S1[PS.cell_mask(S1, c)]
        parts = []
        for l in s.lane.unique():
            br = pd.Series(s.base[s.lane == l].values, index=s.molecule_id[s.lane == l].values)
            parts.append(cell_frame(C, 'b2_abs', l, br, MI).assign(molecule_id=lambda d, l=l: l + ':' + d.molecule_id))
        Dc = pd.concat(parts)
        d3c[c] = four_groups(Dc)
    res['d3_cells_b2_abs'] = d3c
    res['main'] = res['cells']['b2_abs|j_c1np|v5jp']
    # H3: PROP-124 の数の再現
    s124 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p124-s0/s0.json')))['cells']['b2_abs|j_c1np|v5jp']
    f4 = res['main']['four']
    T1 = cell_frame(C, 'b2_abs', 'j_c1np', B[('j_c1np', 'v5jp')], MI)
    T1 = T1[T1.top1_loss]
    e1t = MI['j_c1np'].truth_e1top.reindex(T1.molecule_id).values
    H3 = dict(loss=[f4['loss_total'], s124['loss_total']], top1=[f4['top1_loss_total'], s124['top1_loss_total']],
              top1_e1=[float(T1.d1[e1t].sum() / NS), s124['base_top1_truth_flag']['e1top']])
    H3['pass_'] = bool(all(abs(x - y) < 0.05 for x, y in H3.values())) if NS == 8 else None
    res['H3'] = H3
    res['H1_all_pass'] = bool(all(v['four']['H1']['pass_'] for v in res['cells'].values()) and all(v['H1']['pass_'] for v in d3c.values()))
    res['H4_all_pass'] = bool(all(v['flip']['H4']['pass_'] for v in res['cells'].values()))
    # (d)
    bj = {l: B[(l, 'v5jp')] for l in ('j_c1np', 'j_c1x')}
    res['d'] = guard(C, bj, S1)
    res['d']['pass'] = res['d']['pass_']
    log('guard', res['d']['theta_sel'], res['d']['pass_'])
    # (e)
    res['e'] = e_stage(T, FL, S1)
    log('e', json.dumps(res['e']['train']['by_layer'], ensure_ascii=False, default=float))
    res['plan'] = plan(res)
    json.dump(res, open(os.path.join(EV, 's0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('plan', json.dumps(res['plan'], ensure_ascii=False, default=float))
    log('H1', res['H1_all_pass'], 'H3', H3, 'H4', res['H4_all_pass'])
    assert res['H1_all_pass'] and res['H4_all_pass'], 'H1/H4'
    if NS == 8:
        assert H3['pass_'], ('H3', H3)
    log('DONE')


_p132_guard(__name__, {'cap_rr'})   # NS は外から書かれる (凍結の側) ので元に残す

if __name__ == '__main__':
    main()
