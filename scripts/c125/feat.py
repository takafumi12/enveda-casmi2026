"""C の特徴・相対化・まとめた C の点・並べ方 (pandas だけ、NB と手元で同じ関数)。
key の関数 mk(smiles) -> str | None は呼ぶ側が渡す (NB = cell 32 の canonicalize_smiles_to_ik14、手元 = 同じ式)。
"""
import math

import numpy as np
import pandas as pd

A_FEATS = ['fz_z', 'fz_gap', 'rank_fz', 'fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']
F_HP = ['A_a', 'A_a_rank', 'A_a_gap']
F_GLICE = ['gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'frag_z', 'frag_gap']
F_PATH = ['e1_raw', 'e1_rank', 'e1_gap', 'pc_z', 'pc_rank']
F_ALLOW = A_FEATS + F_HP + F_GLICE + F_PATH                                   # β′ (p122_fit bp_allow) 28 列
F_REL = ['fz_z', 'fz_gap', 'rank_fz', 'lib_r', 'lib_rank', 'lib_gap_r', 'nq03_r', 'nq07_r', 'nref_r', 'A_a_rank', 'A_a_gap',
         'gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'frag_gap', 'e1_rank', 'e1_gap', 'pc_zd', 'pc_rank']   # δ (p123_fit c_rel) 20 列
ARMS = {'bp_allow': F_ALLOW, 'c_rel': F_REL}
NTREES = {'bp_allow': 195, 'c_rel': 175}
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
RATIO_FLOOR = 0.05
PC_POP_W = 0.25
TOPK = 25
_FC = {}


def fin(v):
    return v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def formula(s):
    """A′ の smiles → 分子式 (rules_add1: NB は A′ の smiles の formula)。作れなければ None"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    if not isinstance(s, str) or not s:
        return None
    if s not in _FC:
        m = Chem.MolFromSmiles(s)
        _FC[s] = CalcMolFormula(m) if m is not None else None
    return _FC[s]


# ---------------------------------------------------------------- 集合
def load_set(A, mk):
    """A = A のセルの A.parquet (A′)。集合 (A_a_inB) の行を (molecule_id, A_a_rank) で並べ、mkey・formula・A_a_gap を付ける (p120_feat.load_set)"""
    a = A[A.A_a_inB.astype(bool)].copy()
    a['molecule_id'] = a.molecule_id.astype(str)
    a = a.sort_values(['molecule_id', 'A_a_rank'], kind='stable').reset_index(drop=True)
    a['mkey'] = [mk(s) if isinstance(s, str) and s else None for s in a.smiles.values]
    a['formula'] = [formula(s) for s in a.smiles.values]
    a['A_a_gap'] = a.A_a - a.groupby('molecule_id').A_a.transform('max')
    return a


def long_scores(D, nm, mk):
    """{mid: {smiles: 点}} → 有限の行の long 表 (分子, mkey) の先勝ち (p120_feat.glice_long)"""
    rows = [(str(m), s, float(v)) for m, d in D.items() for s, v in (d or {}).items() if fin(v)]
    T = pd.DataFrame(rows, columns=['molecule_id', 'smiles', nm])
    T['mkey'] = [mk(s) for s in T.smiles.values]
    return T.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')


def merge_first(base, add):
    """先勝ちの合わせ (base の有限の点を残し、無い所だけ add の有限の点を足す)。p120_feat.glice_long の 9 lane と同じ"""
    out = {str(m): dict(d or {}) for m, d in base.items()}
    for m, d in add.items():
        tg = out.setdefault(str(m), {})
        for c, v in (d or {}).items():
            if not fin(tg.get(c)) and fin(v):
                tg[c] = v
    return out


def e1_long(E1, mk):
    """E1 = {mid: (窓の smiles (pop の並べ替えの後の順), ranker の生の点)} → e1_raw・e1_rank・e1_gap (p120_feat.e1_long)"""
    rows = [(str(m), s, float(z), i + 1) for m, (smis, raw) in E1.items() for i, (s, z) in enumerate(zip(smis, raw))]
    E = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'e1_raw', 'e1_rank'])
    E['mkey'] = [mk(s) for s in E.smiles.values]
    E = E.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    E['e1_gap'] = E.e1_raw - E.groupby('molecule_id').e1_raw.transform('max')
    return E


def pc_long(PC5, pop_of, mk):
    """PC5 = pc_lists_v5.json ({mid: {pc, pc_fz, target}})、pop_of(target, smiles 列) -> 知名度の列 (窓に無ければ None)。
    pass 2 の上位 25 に pc_z = S − 0.25·知名度・pc_rank (p120_feat.pc_long の 9 lane)。戻り (表, 窓に無くて飛ばした数)"""
    rows, miss = [], 0
    for m, p in PC5.items():
        p = p or {}
        smis = list(p.get('pc') or [])[:25]
        if not smis:
            continue
        fz = list(p.get('pc_fz') or [])[:25]
        pops = pop_of(float(p['target']), smis)
        for i, (s, S, pv) in enumerate(zip(smis, fz, pops)):
            if pv is None:
                miss += 1; continue
            rows.append((str(m), s, float(S) - PC_POP_W * float(pv), i + 1))
    P = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'pc_z', 'pc_rank'])
    P['mkey'] = [mk(s) for s in P.smiles.values]
    return P.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first'), miss


# ---------------------------------------------------------------- 表
def grp_z(a, col):
    """同じ分子式の群 (分子 × formula) の中で有限が 2 本以上のときの z (ddof=1、SD 0 は 0) と降順の順位 (p120_feat.grp_z)"""
    g = a.formula.fillna(pd.Series('__none__' + a.index.astype(str), index=a.index))
    keys = [a.molecule_id, g]
    x = a[col]
    n = x.groupby(keys).transform('count')
    mu = x.groupby(keys).transform('mean'); sd = x.groupby(keys).transform('std')
    z = np.where(sd > 0, (x - mu) / sd, 0.0)
    z = np.where((n >= 2) & x.notna(), z, np.nan)
    rk = x.groupby(keys).rank(ascending=False, method='min')
    rk = np.where((n >= 2) & x.notna(), rk, np.nan)
    return z.astype(np.float32), rk.astype(np.float32)


def rel(F, grp='molecule_id'):
    """分子の中の相対の列 (p123_fit.rel)。欠けは欠けのまま、最大は欠けでない候補で取る"""
    g = F.groupby(grp, sort=False)
    out = F.copy()
    mx = {c: g[c].transform('max') for c in ('lib', 'nq03', 'nq07', 'nref', 'pc_z')}
    lm = mx['lib']
    ok = lm >= RATIO_FLOOR
    out['lib_r'] = np.where(ok, F.lib / lm.where(ok, 1.0), np.nan)
    out['lib_gap_r'] = np.where(ok, F.lib_gap / lm.where(ok, 1.0), np.nan)
    for c in ('nq03', 'nq07', 'nref'):
        m = mx[c]
        out[f'{c}_r'] = np.where(m > 0, F[c] / m.where(m > 0, 1.0), 0.0)
    out['pc_zd'] = F.pc_z - mx['pc_z']
    return out


def build(S, GL, ICE, FRAG, E, P):
    """S = load_set の表、GL・ICE・FRAG = long_scores の表、E = e1_long、P = pc_long → C の表 (p120_feat.build の式 + rel)"""
    a = S
    n0 = len(a)
    for nm, T in (('gl', GL), ('ice', ICE), ('frag', FRAG)):
        a = a.merge(T[['molecule_id', 'mkey', nm]], on=['molecule_id', 'mkey'], how='left')
    a['gl_z'], a['gl_rank'] = grp_z(a, 'gl')
    a['ice_z'], a['ice_rank'] = grp_z(a, 'ice')
    a['frag_z'], _ = grp_z(a, 'frag')
    a['frag_gap'] = (a.frag - a.groupby('molecule_id').frag.transform('max')).astype(np.float32)
    a = a.merge(E[['molecule_id', 'mkey', 'e1_raw', 'e1_rank', 'e1_gap']], on=['molecule_id', 'mkey'], how='left')
    a = a.merge(P[['molecule_id', 'mkey', 'pc_z', 'pc_rank']], on=['molecule_id', 'mkey'], how='left')
    assert len(a) == n0, ('[c125] 突き合わせで行が増えた', len(a), n0)
    return rel(a)


def wiring_check(F):
    """配線型の健全性: A の列・H′ の点に全欠け / 全ゼロが無い、gl_z・ice_z・e1・PC が全欠けでない (p120_feat.build の H3)"""
    bad = []
    for c in A_FEATS + F_HP:
        if not (F[c].notna().any() and (F[c] != 0).any()):
            bad.append(f'{c} が全欠け・全ゼロ')
    for c in ('gl_z', 'ice_z', 'e1_raw', 'pc_z'):
        if not F[c].notna().any():
            bad.append(f'{c} が全欠け (配線切れ)')
    return bad


# ---------------------------------------------------------------- まとめた C と並べ方
def check_boosters(B):
    """B = {arm: [Booster × 8]}。木の数と特徴の名前・順が腕の定義どおりか"""
    for arm, bs in B.items():
        assert len(bs) == len(SEEDS), (arm, len(bs))
        for b in bs:
            assert b.feature_name() == ARMS[arm], ('[c125] 重みの特徴が腕の定義と違う', arm, b.feature_name()[:5])
            assert b.current_iteration() == NTREES[arm], ('[c125] 木の数が違う', arm, b.current_iteration())


def predict_agg(bs, F, feats):
    """8 seed の点 (Booster.predict の既定 = 確率) の算術平均 (rules.json aggregate)"""
    X = F[feats]
    return np.mean([b.predict(X) for b in bs], axis=0)


def n_nosmiles(F):
    """order が並べる前に除く smiles の無い行の数 (rules_add4 m3)"""
    return int((~F.smiles.map(lambda x: isinstance(x, str) and len(x) > 0)).sum())


def order(F, score, n=TOPK):
    """分子ごとに点の降順 (同点は A_a_rank の昇順、次に表の順)、mkey (無ければ '#' + key) の重複除去、上位 n 本の smiles (p120_fit.ranks)。
    smiles の無い行は list に出せないので並べる前に除く"""
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=np.asarray(score, float), a=F.A_a_rank.values,
                          k=F.mkey.fillna('#' + F.key.astype(str)).values, smi=F.smiles.values))
    D = D[D.smi.map(lambda x: isinstance(x, str) and len(x) > 0)]
    D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable')
    D = D.drop_duplicates(['m', 'k'], keep='first')
    D['pos'] = D.groupby('m').cumcount() + 1
    D = D[D.pos <= n]
    return {m: list(g.smi.values) for m, g in D.groupby('m', sort=False)}


def fill_short(lst, alpha, mk, n=TOPK):
    """集合の重複除去後が n 本未満なら α_d の list を順に足し、key の重複を除いて n 本まで (rules.json aggregate.short_set)"""
    out = list(lst)
    if len(out) >= n:
        return out[:n], 0
    seen = {mk(s) or ('#' + s) for s in out}
    k0 = len(out)
    for s in alpha:
        k = mk(s) or ('#' + s)
        if k in seen:
            continue
        seen.add(k); out.append(s)
        if len(out) >= n:
            break
    return out, len(out) - k0
