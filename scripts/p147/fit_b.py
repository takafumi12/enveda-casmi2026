"""PROP-147 段 0〜1: B の器 = hx の行を NPX@R の腕 (scripts/p136/fit_xr.py VAR=R → scripts/p137/fit_x.py の stage_arm) の学習に足す。

腕の名前は <集合>_<r>_h<h> (run_arms の prefix)。集合 (§2.3、PROP-133 の arms.pkl の問いと wq をそのまま):
  A0    : hx 0 行 (器の identity。保存の NPX@R = data/processed/p136/fit_xr/R/arms と pred・oof が全桁一致を stage ident で)
  B1    : + hx の NP の C2 (C_a の c2a 2,885・c2b 1,190、t なし)                       … 主
  B1h   : + B1 の hx の半分 (塊 cluster の単位、sha256('p147h|' + cluster) の偶数側)    … 傾き
  B1e   : + B1 + enveda-180 の C2b (D_T の e180c2b 1,971、t = {'C2b': FA.T_E180})       … 採れる形の候補
  B1all : hx の全部 = D_T の hx (c1q 515・c2a・c2b・e180c1・e180c2b) + c1s 515 (9,244 問い、t = D_T の t) … 記述
  B1ns  : B1 − H′ の兄弟の hx の問い (hprime_fold の 486 問い、3,589 問い) … 記述 (司令の決定 11-14、addenda p147-rule-b1ns)
hx の行の e1 の 126 列は R_m の注入の表 (data/processed/p147/feat_r/hx.parquet、scripts/p147/tab_r_hx.py) に差し替え (stage prep_hx)。
割りと兄弟外し (§2.1 の表): hx の行は f = −1 (検証に入れない、検証の行 = H と np = A と同じ)。割り k の学習 (早期停止の 5 割り・OOF) からは
H の割り k の正解の構造と key・roles の塊・ECFP4 Tc ≥ 0.85 で当たる hx の構造の行を外す (列 sib0〜sib4、stage sib が数える = K-θ)。

  --stage sib      : K-θ (割りごとに外す hx の構造の数) と H′ の兄弟の SMD (hx の正解の行の A_a、兄弟あり − なし)
  --stage split    : B の割り (H ∪ hx ∪ R_m の構造、塊 ∪ Tc ≥ 0.85 の連結、sha256、成分 ≤ 30%・釣り合い・H の割りと独立を assert)
  --stage kpop     : K-pop (hx と H の正解の知名度 log pop の層ごとの KS) と H の C1 の負イオンだけの問いの割合 (negion.json に足す)
  --stage prep_hx  : hx の行の表 (注入の後)
  --stage arm --arm <集合>_<r>_h<h> [--nseed 8]
  --stage ident    : A0 の 10 本が保存の NPX@R と全桁一致
  --stage score    : 段 1 の主 (B1+守り − A+守り の D_EV1^x) と併記の対 → experiments/evidence/p147-s1/score.json
usage: PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage ...
"""
import argparse, hashlib, json, os, pickle, sys, time
os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX, GD, S2 = XR.FX, XR.GD, XR.S2
FA, R = FX.FA, FX.R
MAIN = XR.MAIN
ARMS_A = os.path.join(XR.OUTD, 'arms')                      # 保存の NPX@R (A)
OUTB = os.path.join(MAIN, 'processed/p147/fit_b')
EV0 = os.path.join(ROOT, 'experiments/evidence/p147-s0')
EV1D = os.path.join(ROOT, 'experiments/evidence/p147-s1')
FEAT_HX = os.path.join(MAIN, 'processed/p147/feat_r')       # hx.parquet
HXROWS = os.path.join(OUTB, 'hx_rows.parquet')
SIBF = os.path.join(OUTB, 'sib.json')
HPFOLD = os.path.join(OUTB, 'hprime_fold.parquet')       # §2.1 の H′ の兄弟の差し替え (scripts/p147/hprime_fold.py)
P133T = os.path.join(XR.P133_REAL, 'train.parquet')
HXP = os.path.join(MAIN, 'processed/p133/hx/panel')
SPL = list(XR.SPL)
SETS = ('A0', 'B1', 'B1h', 'B1e', 'B1all', 'B1ns', 'B2', 'B2a', 'B2b', 'B2e', 'B3', 'B2z', 'B3mn', 'B3me', 'B3mc')
# 段 2 (§2.4): 学習の問いの集合は段 1 の集合のまま、列を足す。stk = R_m の ranker の e1_raw の窓の行の中の順位の分位 (窓の外は欠け)、
# stka = e1_all の分子の中の z (rule.json の addenda p147-rule-b2a)。学習の H・hx の行は B の割りの OOF の ranker_m_b{k} (p147/e1w_b・p147/e1all)、
# np の行と予測の lane (EV1・守りの組) は全部の ranker_m (p136/e1_up1_m・p147/e1all)
# B2z (G3′ の z の形の記述、addenda p147-rule-g3p): stkz = 窓の行の中の e1_raw の分子の中の z (ddof 0、SD 0 は 0)、窓の外は欠け。seed 7 だけ・木の数は B2 のまま (scripts/p147/s2_side.py --stage g3p)
BASE2 = {'B2': 'B1', 'B2a': 'B1', 'B2b': 'B1', 'B2e': 'B1e', 'B3': 'B1all', 'B2z': 'B1', 'B3mn': 'B1', 'B3me': 'B1', 'B3mc': 'B1'}
EXTRA = {'B2': ['stk'], 'B2a': ['stka'], 'B2b': ['stk', 'stka'], 'B2e': ['stk'], 'B3': ['stk'], 'B2z': ['stkz'],
         'B3mn': ['stk'], 'B3me': ['stk'], 'B3mc': ['stk']}
# 段 3 (§2.5、addenda p147-rule-s3fc): 段 2 の形 B2 (B1 の hx の集合 + stk) に lane rm の群を足す。行の表 = scripts/p147/rm_rows.py の rm_rows.parquet
#   B3mn = + rm の天然物の C2 (rmc2an・rmc2bn)、B3me = B3mn + rm の enveda-180 の C2b (rmc2be、t C2b = T_E180)、B3mc = B3me + rm の C1 (rmc1n・rmc1e、t C1 = T_E180)
RMSET = {'B3mn': ('rmc2an', 'rmc2bn'), 'B3me': ('rmc2an', 'rmc2bn', 'rmc2be'), 'B3mc': ('rmc2an', 'rmc2bn', 'rmc2be', 'rmc1n', 'rmc1e')}
RMK = ('rmc1n', 'rmc1e', 'rmc2an', 'rmc2bn', 'rmc2be')
RMROWS = os.path.join(OUTB, 'rm_rows.parquet')
EV3D = os.path.join(ROOT, 'experiments/evidence/p147-s3')
E1W_B = os.path.join(MAIN, 'processed/p147/e1w_b')
E1ALL = os.path.join(MAIN, 'processed/p147/e1all')
EV2D = os.path.join(ROOT, 'experiments/evidence/p147-s2')
HXK = ('c1q', 'c1s', 'c2a', 'c2b', 'e180c1', 'e180c2b')
T0 = time.time()


def log(*a):
    print(f'[p147 fit_b {time.time()-T0:.0f}s]', *a, flush=True)


def sha_int(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], 'big')


def arm_def(st):
    """集合 → (qids の set, wq の dict, t)。H の問いは A′ と同じ (wq 1)、hx は 133 の arms.pkl の wq"""
    if st in BASE2:
        return arm_def(BASE2[st])
    A = pickle.load(open(os.path.join(XR.P133_REAL, 'arms.pkl'), 'rb'))
    U = pd.read_parquet(P133T, columns=['qid', 'kind', 'cluster']).drop_duplicates('qid').set_index('qid')
    if st == 'A0':
        return set(), {}, {}
    ca, dt = A['C_a'], A['D_T']
    hx_ca = {q for q in ca['qids'] if U.kind[q] != 'H'}
    if st == 'B1':
        q, wq, t = hx_ca, ca['wq'], {}
    elif st == 'B1h':
        cl = U.cluster.reindex(sorted(hx_ca))
        q, wq, t = {x for x, c in cl.items() if sha_int(f'p147h|{c}') % 2 == 0}, ca['wq'], {}
    elif st == 'B1e':
        e = {x for x in dt['qids'] if U.kind[x] == 'e180c2b'}
        assert all(abs(ca['wq'][x] - dt['wq'][x]) < 1e-12 for x in hx_ca), 'C_a と D_T の hx の wq が違う'
        q, wq, t = hx_ca | e, dt['wq'], {'C2b': FA.T_E180}
    elif st == 'B1ns':
        # 記述の腕 (司令の決定 11-14、rule.json の addenda p147-rule-b1ns): B1 から H′ の兄弟の hx の問い (hprime_fold の 571 分子のうち B1 に居る 486) を外す
        hs = set(pd.read_parquet(HPFOLD, columns=['qid']).qid)
        q, wq, t = hx_ca - hs, ca['wq'], {}
        assert len(hx_ca & hs) == 486 and len(q) == 3589, (len(hx_ca & hs), len(q))
    elif st == 'B1all':
        # §2 の表「A + hx の全部 (C1 込み、~10.4k)」= D_T の hx (8,729) + 構造ごとの側の C1 (c1s 515、wq は C_b の、wq は種類の中で平均 1 の正規化で腕に依らない)
        #   = 9,244 問い + A 1,137 = 10,381。c1q の残り 32 は PROP-133 の間引き (515 に) で wq が無く、どの腕にも入らない
        cb = A['C_b']
        s1 = {x for x in cb['qids'] if U.kind[x] == 'c1s'}
        q = {x for x in dt['qids'] if U.kind[x] != 'H'} | s1
        wq = {**{x: dt['wq'][x] for x in q - s1}, **{x: cb['wq'][x] for x in s1}}
        assert len(s1) == 515 and len(q) == 9244, (len(s1), len(q))
        t = dict(dt['t'])
    else:
        raise ValueError(st)
    assert {U.kind[x] for x in q} <= set(HXK)
    return q, {x: float(wq[x]) for x in q}, t


# ---------------------------------------------------------------- 兄弟 (K-θ)
def h_truth_by_fold():
    TT = pd.read_parquet(P133T, columns=['molecule_id', 'kind', 'f'])
    fh = TT[TT.kind == 'H'].assign(molecule_id=lambda d: d.molecule_id.astype(str)).groupby('molecule_id').f.agg(['first', 'nunique'])
    assert (fh['nunique'] == 1).all()
    tr = pd.read_parquet(os.path.join(FX.PR, 'p096/panels/h/truth.parquet'), columns=['molecule_id', 'key', 'smiles'])
    tr['molecule_id'] = tr.molecule_id.astype(str)
    tr = tr[tr.molecule_id.isin(fh.index)].copy()
    assert set(tr.molecule_id) == set(fh.index)
    tr['f'] = tr.molecule_id.map(fh['first']).astype(int)
    return tr


def stage_sib():
    from rdkit import DataStructs
    from casmi import metric
    assert metric.rdkit_version_ok()
    os.makedirs(OUTB, exist_ok=True)
    st = R._all_structs()
    cl_of = dict(zip(st.key, st.cluster))
    tr = h_truth_by_fold()
    TT = pd.read_parquet(P133T, columns=['qid', 'molecule_id', 'kind', 'layer', 'key', 'y_mk', 'A_a', 'cluster'])
    hx = TT[TT.kind.isin(HXK)].copy(); hx['molecule_id'] = hx.molecule_id.astype(str)
    trx = pd.read_parquet(os.path.join(HXP, 'truth.parquet')); trx['molecule_id'] = trx.molecule_id.astype(str)
    trx = trx[trx.molecule_id.isin(set(hx.molecule_id))].drop_duplicates('key')
    fx = R._fps(trx.smiles.astype(str).tolist()); fh = R._fps(tr.smiles.astype(str).tolist())
    hcl = hx.drop_duplicates('molecule_id').set_index('molecule_id').cluster      # 問いの塊 (train.parquet、正解の構造の塊)
    tkm = trx.set_index('key')
    mol_key = pd.read_parquet(os.path.join(HXP, 'truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str)) \
        .groupby('molecule_id').key.apply(set)
    sib, why = {}, {}
    for k in range(5):
        hk = tr[tr.f == k]
        ks, cs = set(hk.key), {c for c in (cl_of.get(x) for x in hk.key) if isinstance(c, str)}
        ref = [fh[i] for i in np.flatnonzero(tr.f.values == k)]
        tc = {key: max(DataStructs.BulkTanimotoSimilarity(f, ref), default=0.0) >= R.TC_SIB for key, f in zip(trx.key, fx)}
        bad_k = {key for key in trx.key if key in ks or cl_of.get(key) in cs or tc[key]}
        mols = sorted(m for m in hcl.index if (mol_key.get(m, set()) & bad_k) or hcl[m] in cs)
        sib[k] = mols
        why[k] = dict(h_mols=int(hk.molecule_id.nunique()), hx_structs_hit=len(bad_k), by_key=len(set(trx.key) & ks),
                      by_cluster=int(sum(cl_of.get(x) in cs for x in trx.key)), by_tc=int(sum(tc.values())), hx_mols_excl=len(mols),
                      hx_q_excl=int(hx[hx.molecule_id.isin(set(mols))].qid.nunique()),
                      hx_q_excl_by_kind=hx[hx.molecule_id.isin(set(mols))].drop_duplicates('qid').kind.value_counts().to_dict())
        log('sib', k, why[k])
    # H′ の兄弟の SMD: hx の正解の行の A_a。兄弟 = どれかの割りの H の構造に当たる (H′ は全部の H で学んだ点)
    anys = set().union(*map(set, sib.values()))
    pos = hx[hx.y_mk.astype(bool)].copy()
    pos['sibH'] = pos.molecule_id.isin(anys)
    smd = {}
    for lay, g in [('all', pos)] + list(pos.groupby('layer')):
        a, b = g.A_a[g.sibH].astype(float), g.A_a[~g.sibH].astype(float)
        sp = np.sqrt((a.var() + b.var()) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        smd[lay] = dict(n_sib=int(len(a)), n_nosib=int(len(b)), mean_sib=float(a.mean()) if len(a) else None,
                        mean_nosib=float(b.mean()), smd=float((a.mean() - b.mean()) / sp) if sp and np.isfinite(sp) else None)
    big = any(v['smd'] is not None and abs(v['smd']) >= 0.2 and v['n_sib'] >= 20 for v in smd.values())
    res = dict(prop='PROP-147', id='p147-s0 K-θ', rule='割り k の学習 (早期停止の 5 割り・OOF) から、H の割り k の正解の構造と key・roles の塊・'
               'ECFP4 Tc ≥ 0.85 で当たる hx の構造の分子 (と同じ塊の hx の問い) の行を外す。hx の行は検証に入れない',
               folds=why, n_hx_mols=int(hx.molecule_id.nunique()), n_hx_mols_sib_any=len(anys),
               hprime_smd=smd, smd_line=0.2, smd_hit=bool(big),
               smd_note='SMD ≥ 0.2 (n_sib ≥ 20 の層) なら割りごとの H′ を学び直す (§2.1)。A_a は p133/fit/train.parquet の列 (hx は v_hprime_hx の全部の H の点)')
    json.dump(dict(sib={k: v for k, v in sib.items()}, **res), open(SIBF, 'w'), indent=1, ensure_ascii=False)
    json.dump(res, open(os.path.join(EV0, 'k_theta.json'), 'w'), indent=1, ensure_ascii=False)
    log('SMD', smd, 'hit', big)


# ---------------------------------------------------------------- B の割り (段 2 の ranker_m_b{k})
def stage_split():
    from rdkit import DataStructs
    from casmi import metric
    assert metric.rdkit_version_ok()
    st = R._all_structs().drop_duplicates('key').set_index('key')
    tr = h_truth_by_fold()
    trx = pd.read_parquet(os.path.join(HXP, 'truth.parquet'))
    hxq = pd.read_parquet(P133T, columns=['molecule_id', 'kind'])
    trx = trx[trx.molecule_id.astype(str).isin(set(hxq.molecule_id[hxq.kind.isin(HXK)].astype(str)))]
    sq = pd.read_parquet(os.path.join(MAIN, 'processed/p136/tab_m/sim_m/queries.parquet'))
    assert len(sq) == 5350
    smi = {}
    for k, s in zip(tr.key, tr.smiles):
        smi.setdefault(k, s)
    for k, s in zip(trx.key, trx.smiles):
        smi.setdefault(k, s)
    for k in sq.key:
        if k not in smi:
            smi[k] = st.smiles_orig[k]
    src = {k: set() for k in smi}
    for k in tr.key: src[k].add('H')
    for k in trx.key: src[k].add('hx')
    for k in sq.key: src[k].add('rm')
    keys = sorted(smi)
    n = len(keys)
    cl = [st.cluster.get(k) if k in st.index else None for k in keys]
    par = list(range(n))

    def fd(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i

    def un(a, b):
        a, b = fd(a), fd(b)
        if a != b:
            par[max(a, b)] = min(a, b)
    first = {}
    for i, c in enumerate(cl):
        if isinstance(c, str):
            if c in first:
                un(i, first[c])
            else:
                first[c] = i
    fps = R._fps([smi[k] for k in keys])
    ntc = 0
    for i in range(n - 1):
        s = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
        for j in np.flatnonzero(s >= R.TC_SIB):
            un(i, i + 1 + j); ntc += 1
    root = [fd(i) for i in range(n)]
    comp = pd.Series(root, index=keys)
    cname = {r: keys[r] for r in set(root)}                     # 成分の名 = 成分の最小の key (par は小さい方へ)
    sz = comp.value_counts()
    mx = float(sz.max() / n)
    mode = 'cluster_tc'
    if mx > 0.30:                                               # 成分を塊の単位に割り直す (Tc の辺を外す、m2)
        mode = 'cluster_only'
        par = list(range(n)); first = {}
        for i, c in enumerate(cl):
            if isinstance(c, str):
                if c in first: un(i, first[c])
                else: first[c] = i
        root = [fd(i) for i in range(n)]; comp = pd.Series(root, index=keys); cname = {r: keys[r] for r in set(root)}
        sz = comp.value_counts(); mx = float(sz.max() / n)
    assert mx <= 0.30, ('最大の成分が 30% を超える', mx)
    fold = comp.map(lambda r: sha_int(f'p147b|{cname[r]}') % 5)
    share = fold.value_counts(normalize=True).sort_index()
    assert share.min() >= 0.12 and share.max() <= 0.28, ('5 割りが釣り合わない', share.to_dict())
    # 既存の H の割り (C の割り f = p133 train の f = oof_m/folds.json の割り) との独立 (crc32 の連動の型を避ける)
    hb = pd.DataFrame(dict(f=tr.f.values, b=tr.key.map(fold).values))
    ct = pd.crosstab(hb.f, hb.b)
    from scipy.stats import chi2_contingency
    chi = chi2_contingency(ct.values)
    cv = float(np.sqrt(chi[0] / (ct.values.sum() * 4)))
    rowmax = float((ct.max(1) / ct.sum(1)).max())
    assert cv < 0.2 and rowmax < 0.5, ('B の割りが H の割りと連動', cv, rowmax)
    # 2×2 (偶奇): crc32 の型の連動を直に
    t22 = pd.crosstab(hb.f % 2, hb.b % 2)
    p22 = float(chi2_contingency(t22.values)[1])
    os.makedirs(OUTB, exist_ok=True)
    pd.DataFrame(dict(key=keys, comp=[cname[r] for r in comp.values], fold=fold.values,
                      src=['|'.join(sorted(src[k])) for k in keys])).to_parquet(os.path.join(OUTB, 'b_split.parquet'), index=False)
    res = dict(prop='PROP-147', id='p147-s0 B の割り', rule="H ∪ hx ∪ R_m の構造を roles の塊 ∪ ECFP4 Tc ≥ 0.85 の連結で成分に、"
               "fold = sha256('p147b|' + 成分の最小の key) の先頭 8 byte % 5", mode=mode, n_structs=n,
               n_by_src={s: int(sum(s in v for v in src.values())) for s in ('H', 'hx', 'rm')}, n_tc_edges=ntc,
               n_comp=int(len(sz)), max_comp_share=round(mx, 4), max_comp_size=int(sz.max()), fold_share=share.round(4).to_dict(),
               indep=dict(cramers_v=round(cv, 4), rowmax_share=round(rowmax, 4), chi2_p=float(chi[1]), parity_2x2=t22.values.tolist(),
                          parity_p=p22, ct=ct.values.tolist()),
               out=os.path.relpath(os.path.join(OUTB, 'b_split.parquet'), MAIN))
    json.dump(res, open(os.path.join(EV0, 'b_split.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    log('split', res)


# ---------------------------------------------------------------- K-pop と H の C1 の負イオン
def stage_kpop():
    from scipy.stats import ks_2samp
    from casmi.popularity import PopLookup
    from casmi.pubchem import PubChemIndex
    P = os.path.join(MAIN, 'processed')
    pl = PopLookup(PubChemIndex(os.path.join(P, 'pubchem_idx')), np.load(os.path.join(P, 'pubchem_pop/pop.npy'), mmap_mode='r'))
    TT = pd.read_parquet(P133T, columns=['qid', 'molecule_id', 'kind', 'layer'])
    U = TT.drop_duplicates('qid'); U = U.assign(molecule_id=U.molecule_id.astype(str))
    trh = pd.read_parquet(os.path.join(P, 'p096/panels/h/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str))
    trx = pd.read_parquet(os.path.join(HXP, 'truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str))
    tru = pd.concat([trh[['molecule_id', 'smiles']], trx[['molecule_id', 'smiles']]]).drop_duplicates('molecule_id').set_index('molecule_id').smiles
    U = U[U.molecule_id.isin(tru.index)].copy()
    U['smiles'] = U.molecule_id.map(tru)
    pop = pl.many(list(U.smiles))
    U['lpop'] = np.log10(1 + np.nan_to_num(np.asarray(pop, float), nan=0.0))
    U['hit'] = np.isfinite(np.asarray(pop, float))
    grp = {'H': U.kind == 'H', 'hx_np_c2': U.kind.isin(['c2a', 'c2b']), 'hx_e180c2b': U.kind == 'e180c2b',
           'hx_c1': U.kind.isin(['c1q', 'c1s']), 'hx_e180c1': U.kind == 'e180c1'}
    out = {}
    for lay in ('C1', 'C2a', 'C2b'):
        h = U[grp['H'] & (U.layer == lay)]['lpop'].values
        for g, m in grp.items():
            if g == 'H':
                continue
            x = U[m & (U.layer == lay)]['lpop'].values
            if len(x) < 20:
                continue
            ks = ks_2samp(x, h)
            out[f'{lay}|{g}_vs_H'] = dict(n=int(len(x)), n_H=int(len(h)), D=round(float(ks.statistic), 4), p=float(f'{ks.pvalue:.3g}'),
                                          med=round(float(np.median(x)), 3), med_H=round(float(np.median(h)), 3),
                                          over_line=bool(ks.statistic > 0.076))
    res = dict(prop='PROP-147', id='p147-s0 K-pop', var='log10(1 + PubChem pop) の正解 (引けない = 0)', line='p133-k7pre の 0.056〜0.076 (越えたら §6 の論点、止めない)',
               hit_frac={g: round(float(U[m].hit.mean()), 3) for g, m in grp.items()}, ks=out)
    json.dump(res, open(os.path.join(EV0, 'k_pop.json'), 'w'), indent=1, ensure_ascii=False)
    log('kpop', out)
    # H の C1 の負イオンだけの問い (negion.json に並べる)
    te = pd.read_parquet(os.path.join(P, 'p096/panels/h/test.parquet'), columns=['molecule_id', 'ionization_mode'])
    te['molecule_id'] = te.molecule_id.astype(str)
    md = te.groupby('molecule_id').ionization_mode.apply(lambda s: ','.join(sorted(set(map(str, s)))))
    hq = U[U.kind == 'H']
    nj = json.load(open(os.path.join(EV0, 'negion.json')))
    nj['H_by_layer'] = {}
    for lay, g in hq.groupby('layer'):
        m = g.molecule_id.map(md)
        assert m.notna().all(), 'H の問いに spectrum が無い'
        neg = m.map(lambda s: all(x.lower().startswith('neg') or x == '-1' for x in s.split(',')))
        nj['H_by_layer'][lay] = dict(n=int(len(g)), neg_only=float(neg.mean()), modes=m.value_counts().to_dict())
    nj['H_note'] = 'H = A′ の 1,137 問い (p133/fit/train.parquet の kind H)、問いの spectra = p096/panels/h/test.parquet の ionization_mode'
    json.dump(nj, open(os.path.join(EV0, 'negion.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    log('negion H', nj['H_by_layer'])


# ---------------------------------------------------------------- hx の行の表 (注入の後)
def stage_prep_hx():
    os.makedirs(OUTB, exist_ok=True)
    TT = pd.read_parquet(P133T)
    hx = TT[TT.kind.isin(HXK)].reset_index(drop=True)
    assert (hx.lane == 'hx').all()
    # §2.1 の H′ の行: K-θ の SMD が線を越えた → H′ の兄弟の行の A の頭の 3 列を兄弟を学んでいない H′ の点に (scripts/p147/hprime_fold.py)
    hpf = pd.read_parquet(HPFOLD)
    j = hx[['qid', 'key']].merge(hpf[['qid', 'key', 'A_a', 'A_a_rank', 'A_a_gap']], on=['qid', 'key'], how='left', validate='1:1')
    msk = j.A_a.notna().values
    assert int(msk.sum()) == len(hpf), ('H′ の差し替えの行が hx の行と合わない', int(msk.sum()), len(hpf))
    for c in ('A_a', 'A_a_rank', 'A_a_gap'):
        hx.loc[msk, c] = j.loc[msk, c].values.astype(hx[c].dtype)
    hp_rep = dict(rows=int(msk.sum()), mols=int(hx.molecule_id[msk].nunique()), sha=FX.file_sha(HPFOLD))
    Hc = pd.read_parquet(os.path.join(FX.P133, 'train.parquet')).columns.tolist()     # R の H の表の列 (155 列 + 層の列)
    T2 = XR.swap(hx, hx.lane.values, FEAT_HX, XR.E1C)
    for c in [c for c in hx.columns if not c.startswith('e1__')]:
        assert XR._same(T2[c], hx[c]), ('e1 以外の列が変わった', c)
    miss = [c for c in Hc if c not in T2.columns]
    assert not miss, miss
    T2 = T2[Hc]
    rep = dict(n_rows=int(len(T2)), n_q=int(T2.qid.nunique()), by_kind=T2.drop_duplicates('qid').kind.value_counts().to_dict())
    rep['hprime_fold'] = hp_rep
    v = {c: float(np.nanvar(T2[c].values.astype(float))) for c in XR.EL}
    assert all(x > 0 for x in v.values()), ('元素 5 列の分散 0', v)
    allnan = [c for c in XR.E1C if T2[c].isna().all()]
    assert not allnan, ('全欠けの e1 の列', allnan)
    rep['const_cols'] = [c for c in XR.COLS['features'] if np.nan_to_num(T2[c].values.astype(float)).std() == 0]
    ch = {c: float(np.mean(np.nan_to_num(T2[c].values.astype(float)) != np.nan_to_num(hx[c].values.astype(float)))) for c in XR.E1C if c in hx.columns}
    rep['e1_changed_frac'] = dict(n_cols_changed=int(sum(x > 0 for x in ch.values())), median=float(np.median(list(ch.values()))))
    T2.to_parquet(HXROWS, index=False)
    rep['sha'] = FX.file_sha(HXROWS)
    os.makedirs(EV1D, exist_ok=True)
    json.dump(rep, open(os.path.join(EV1D, 'prep_hx.json'), 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('prep_hx', rep)


# ---------------------------------------------------------------- 腕 (fit_x.stage_arm を束縛し直して呼ぶ)
_build0, _seal0, _train0 = FX.build_T, FX.seal_check, FA.train


def parse(name):
    if name.endswith('_full'):       # 段 4: 提出用の C (final_train、H + 形の学習の集合 + np 241 の全部、NP_full の器)
        st = name[:-len('_full')]
        assert st in FINAL_SETS_X, name
        return st, 'NP_full'
    st, r, h = name.split('_')
    assert st in SETS and r in SPL and h in ('h0', 'h1'), name
    return st, f'NPX_{r}_{h}'


def build_T_b(name):
    st, base = parse(name)
    T, C, info = _build0(base)
    q, wq, t = arm_def(st)
    for k in range(5):
        T[f'sib{k}'] = False
    info.update(set=st, base=base)
    if not q:
        return attach_extra(T, st, info), C, info
    sb = json.load(open(SIBF))['sib']
    Hx = pd.read_parquet(HXROWS)
    Hx = Hx[Hx.qid.isin(q)].reset_index(drop=True)
    assert Hx.qid.nunique() == len(q), ('hx の行の表に無い問い', len(q) - Hx.qid.nunique())
    Hx['wq'] = Hx.qid.map(wq).astype(float)
    Hx['f0'] = Hx.f
    Hx['f'] = -1
    mid = Hx.molecule_id.astype(str)
    for k in range(5):
        Hx[f'sib{k}'] = mid.isin(set(sb[str(k)])).values
    T = pd.concat([T, Hx[list(T.columns)]], ignore_index=True)
    info.update(n_hx_q=int(Hx.qid.nunique()), n_hx_rows=int(len(Hx)), t_layer=t,
                n_hx_q_by_kind=Hx.drop_duplicates('qid').kind.value_counts().to_dict(),
                n_hx_q_excl_by_fold={k: int(Hx.qid[Hx[f'sib{k}']].nunique()) for k in range(5)})
    if st in RMSET:
        Rr = pd.read_parquet(RMROWS)
        Rr = Rr[Rr.kind.isin(RMSET[st])].reset_index(drop=True)
        assert set(Rr.kind) == set(RMSET[st]) and (Rr.f == -1).all() and Rr.wq.notna().all(), st
        assert not (set(Rr.qid) & set(T.qid)), 'rm の qid が他の行と重なる'
        T = pd.concat([T, Rr[list(T.columns)]], ignore_index=True)
        t = dict(t)
        if 'rmc2be' in RMSET[st]:
            t['C2b'] = FA.T_E180
        if 'rmc1e' in RMSET[st]:
            t['C1'] = FA.T_E180
        info.update(t_layer=t, n_rm_q=int(Rr.qid.nunique()), n_rm_rows=int(len(Rr)), rm_rows_sha=FX.file_sha(RMROWS),
                    n_rm_q_by_kind=Rr.drop_duplicates('qid').kind.value_counts().to_dict(),
                    n_rm_q_excl_by_fold={k: int(Rr.qid[Rr[f'sib{k}']].nunique()) for k in range(5)})
    return attach_extra(T, st, info), C, info


# ---------------------------------------------------------------- 段 2 の列 (stk・stka)
def stk_q(Wd):
    """窓の表 (molecule_id・key・e1_raw・e1_rank) → 窓の行の中の順位 (降順・min) / 窓の行の数。窓の外は欠け (scripts/p147/gmech.py の win と同じ式)"""
    ok = Wd.e1_raw.notna()
    nw = Wd[ok].groupby('molecule_id').size()
    rk = Wd.groupby('molecule_id').e1_raw.rank(ascending=False, method='min')
    q = np.where(ok, rk / Wd.molecule_id.map(nw).fillna(1).values, np.nan)
    assert (q[ok.values] > 0).all() and (q[ok.values] <= 1).all() and np.isnan(q[~ok.values]).all()
    assert (Wd.e1_rank.notna() == ok).all(), '順位と点の欠けが揃わない'
    return q


_SRC = {}


def stkz_q(Wd):
    """窓の表 → 窓の行の中の e1_raw の分子の中の z (平均と SD は ddof 0、SD 0 の分子は 0)。窓の外は欠け (addenda p147-rule-g3p の z の形)"""
    ok = Wd.e1_raw.notna()
    g = Wd.e1_raw.where(ok).groupby(Wd.molecule_id)
    mu, sd = g.transform('mean'), g.transform(lambda x: x.std(ddof=0))
    z = np.where(ok, np.where(sd.values > 1e-12, (Wd.e1_raw.values - mu.values) / np.where(sd.values > 1e-12, sd.values, 1.0), 0.0), np.nan)
    assert np.isfinite(z[ok.values]).all() and np.isnan(z[~ok.values]).all()
    return z


def src_tab(kind, lane):
    """kind = stk|stkz|stka、lane = h|h_c1|hx (学習の行、B の割りの OOF) か ev1・守りの組 (全部の ranker_m) → (表, path)"""
    k = (kind, lane)
    if k not in _SRC:
        if kind in ('stk', 'stkz'):
            p = os.path.join(E1W_B if lane in ('h', 'h_c1', 'hx', 'rm') else XR.E1W_R, f'{lane}_w.parquet')
            Wd = pd.read_parquet(p); Wd['molecule_id'] = Wd.molecule_id.astype(str)
            Wd['v'] = stk_q(Wd) if kind == 'stk' else stkz_q(Wd)
        else:
            p = os.path.join(E1ALL, f'{lane}.parquet')
            Wd = pd.read_parquet(p); Wd['molecule_id'] = Wd.molecule_id.astype(str)
            Wd['v'] = Wd.stka.values
        _SRC[k] = (Wd, p)
    return _SRC[k]


def attach_extra(T, st, info):
    ex = EXTRA.get(st, [])
    if not ex:
        return T
    T = T.copy()
    ln = np.where(T.kind.values == 'np', 'ev1', T.lane.values.astype(object))
    assert set(ln) <= {'h', 'h_c1', 'hx', 'ev1', 'rm'}, set(ln)
    srcs = {}
    for c in ex:
        out = np.full(len(T), np.nan)
        for l in sorted(set(ln)):
            m = ln == l
            Wd, p = src_tab(c, l)
            ix = pd.Series(np.arange(len(Wd)), index=pd.MultiIndex.from_arrays([Wd.molecule_id.values, Wd.key.values]))
            assert ix.index.is_unique, (c, l)
            j = ix.reindex(pd.MultiIndex.from_arrays([T.molecule_id.astype(str).values[m], T.key.values[m]])).values
            assert not np.isnan(j).any(), (c, l, '源の表に無い学習の行', int(np.isnan(j).sum()))
            j = j.astype(int)
            if c in ('stk', 'stkz') and l != 'ev1':
                assert (Wd.bfold.values[j] >= 0).all(), (l, 'B の割りの無い学習の行 (OOF の ranker の点でない)')
            out[m] = Wd.v.values[j]
            srcs[f'{c}|{l}'] = dict(path=os.path.relpath(p, MAIN), sha=FX.file_sha(p), present=round(float(np.isfinite(out[m]).mean()), 4))
        assert np.isfinite(out).mean() > 0.1 and float(np.nanstd(out)) > 0, (c, '列が退化')
        T[c] = out
    info['extra'] = dict(cols=ex, src=srcs)
    return T


_fm0, _lf0 = None, None


def lane_frames_b(feats):
    """FA.lane_frames の包み: stk・stka が feats に無ければ元の関数そのまま (既定の経路は不変)"""
    ex = [c for c in feats if c in ('stk', 'stkz', 'stka')]
    if not ex:
        return _lf0(feats)
    FL = _lf0([c for c in feats if c not in ex])
    for l, F in FL.items():
        K = pd.read_parquet(os.path.join(FX.F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key'])
        for c in ex:
            Wd, _ = src_tab(c, l)
            assert len(Wd) == len(F) == len(K) and (Wd.molecule_id.values == K.molecule_id.astype(str).values).all() and (Wd.key.values == K.key.values).all(), (c, l, '行の順')
            F[c] = Wd.v.values
        FL[l] = F[feats]
    return FL


def seal_b(T, C, name):
    rep = _seal0(T[T.kind.isin(['H', 'np'])], C, name)
    hm = set(T.molecule_id[T.kind.isin(HXK)].astype(str))
    if hm:
        trx = pd.read_parquet(os.path.join(HXP, 'truth.parquet')); trx = trx[trx.molecule_id.astype(str).isin(hm)]
        assert trx.molecule_id.astype(str).nunique() == len(hm)
        rep['hx_seal'] = R.assert_sealed_queries(list(trx.key), where=f'p147 fit_b {name} の hx の問い', smiles=dict(zip(trx.key, trx.smiles)))
    rmm = set(T.molecule_id[T.kind.isin(RMK)].astype(str))
    if rmm:
        trr = pd.read_parquet(os.path.join(MAIN, 'processed/p147/rm/panel/truth.parquet')); trr = trr[trr.molecule_id.astype(str).isin(rmm)]
        assert trr.molecule_id.astype(str).nunique() == len(rmm)
        rep['rm_seal'] = R.assert_sealed_queries(list(trr.key), where=f'p147 fit_b {name} の rm の問い', smiles=dict(zip(trr.key, trr.smiles)))
    return rep


def train_b(T, feats, mv, seed, n, t_layer, V=None, **kw):
    if V is not None:
        ks = set(V.f.unique())
        assert len(ks) == 1 and min(ks) >= 0 and not V.kind.isin(HXK + RMK).any(), ks
        k = ks.pop()
        if f'sib{k}' in T.columns:
            T = T[~T[f'sib{k}'].values.astype(bool)]
    return _train0(T, feats, mv, seed, n, t_layer, V=V, **kw)


def bind(st=None, out=None, ev=None):
    global _fm0, _lf0
    out = out or OUTB
    FX.OUT = out; FX.EV = ev or (EV3D if st in RMSET else EV2D if st in EXTRA else EV1D)
    if _fm0 is None:
        _fm0, _lf0 = FA.feats_mono, FA.lane_frames
    ex = EXTRA.get(st, [])
    FA.feats_mono = (lambda: (list(_fm0()[0]) + ex, list(_fm0()[1]) + [0] * len(ex))) if ex else _fm0
    FA.lane_frames = lane_frames_b
    os.makedirs(out, exist_ok=True)                   # build_T は OUT に np_rows.parquet が無いと p137 の O の表に落ちる → R の np の表へ張る
    src = os.path.realpath(os.path.join(XR.PREPD, 'np_rows.parquet')); dst = os.path.join(out, 'np_rows.parquet')
    if not os.path.lexists(dst):
        os.symlink(src, dst)
    assert os.path.realpath(dst) == src, dst
    FX.build_T = build_T_b; FX.seal_check = seal_b; FA.train = train_b


def stage_arm(name, nseed):
    st, _ = parse(name)
    bind(st)
    q, wq, t = arm_def(st)
    if t:     # stage_arm は info['t_layer'] を学習の t に使う (build_T_b が入れる)
        pass
    FX.stage_arm(name, nseed, True)


# ---------------------------------------------------------------- 段 4 (§2.6): 提出用の C (final_train) と θ
FINAL_SETS = ('B2', 'B3mn', 'B3mc')
FINAL_SETS_X = FINAL_SETS + ('B3me',)     # B3me_full は 11-18 の追加 (addenda p147-rule-bshape)。final_theta は FINAL_SETS のまま (θ は scripts/p147/bshape.py が同じ規則で出す)
OUTF = os.path.join(OUTB, 'final')
EV4D = os.path.join(ROOT, 'experiments/evidence/p147-s4')
TH_DR = 2.241464683384064                    # δ_R の提出の C (NP_full@R) の θ (p136-s3 の s3_5.json、casmi26-p136d-c の features.json)
OOF_DR = os.path.join(XR.OUTD, 'arms', 'NP_full', 'oof.pkl')
W145 = 0.15


def stage_final(name):
    """<集合>_full を 16 seed で学ぶ (fit_x.stage_arm の final の経路 = δ_R の NP_full と同じ: 木の数は seed 7 の 5 割りの早期停止の中央、OOF は先頭 8 seed)。
    重みは roles の台帳に final_train で足す (meta の prop は PROP-147)。出力 data/processed/p147/fit_b/final/arms/<name>/、evidence p147-s4/arms/<name>.json"""
    st, base = parse(name)
    assert base == 'NP_full', name
    bind(st, out=OUTF, ev=EV4D)
    FX.TRY = False
    _reg0 = R.register_weight

    def _reg(mp, kind, **kw):
        assert kind == 'final_train', kind
        kw['meta'] = dict(kw.get('meta') or {}, prop='PROP-147', arm=name, fit='scripts/p147/fit_b.py --stage final',
                          e1='R_m (feat_r)、stk = 窓の行の e1_raw の順位の分位 (H・hx・rm = B の割りの OOF の ranker_m_b、np = 全部の ranker_m)')
        return _reg0(mp, kind, **kw)
    R.register_weight = _reg
    try:
        FX.stage_arm(name, 16, True)
    finally:
        R.register_weight = _reg0
    js = json.load(open(os.path.join(EV4D, 'arms', f'{name}.json')))
    for fn in js['models']:
        assert R.weight_kind(os.path.join(OUTF, 'arms', name, 'models', fn))[0] == 'final_train', fn
    log(name, 'final 済み', js['n_trees'], len(js['models']))


def stage_final_theta():
    """提出用の C の θ (守りの相手 R_m、fit_x.theta_of = 自分の H の OOF の gap の q50 の規則、fit_xr の stage_final_theta と同じ手順) と、
    「今の C + pop」(δ_R の NP_full@R の raw に w·pop0、PROP-145 §8(1) の (c)) の θ_off。δ_R の OOF で θ が s3_5.json の値に戻ることを先に assert (identity)"""
    pj = os.path.join(EV4D, 'final_theta.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    res = dict(prop='PROP-147', id='p147-s4-final', procedure='fit_x.theta_of (H の OOF の gap の格子 0・q25・q50・q75・q90・inf、守りの相手 R_m)', arms={})
    S2.set_partner(XR.E1W_R)
    th0 = FX.theta_of(OOF_DR)
    assert th0['theta_sel'] == 'q50' and th0['theta_value'] == TH_DR and not th0['theta_fallback'], ('identity: δ_R の θ と違う', th0)
    res['identity_dR'] = dict(oof=os.path.relpath(OOF_DR, MAIN), theta_sel=th0['theta_sel'], theta_value=th0['theta_value'], expect=TH_DR, pass_=True)
    for st in FINAL_SETS:
        nm = f'{st}_full'
        AD = os.path.join(OUTF, 'arms', nm)
        js = json.load(open(os.path.join(EV4D, 'arms', f'{nm}.json')))
        S2.set_partner(XR.E1W_R)
        th = FX.theta_of(os.path.join(AD, 'oof.pkl'))
        cross = []
        for r in SPL:
            for h in ('h0', 'h1'):
                cp = os.path.join(OUTB, 'arms', f'{st}_{r}_{h}', 'oof.pkl')
                if os.path.exists(cp):
                    S2.set_partner(XR.E1W_R)
                    cross.append(float(FX.theta_of(cp)['theta_value']))
        res['arms'][nm] = dict(theta_sel=th['theta_sel'], theta=th['theta_value'], theta_rule_value=th['theta_rule_value'], theta_q50=th['theta_q50'],
                               fallback=th['theta_fallback'], n_trees=js['n_trees'], n_trees_by_fold=js['n_trees_by_fold'], models=js['models'],
                               cross_theta=dict(n=len(cross), median=float(np.median(cross)) if cross else None,
                                                min=float(min(cross)) if cross else None, max=float(max(cross)) if cross else None))
        log('θ', nm, th['theta_sel'], th['theta_value'], 'fb', th['theta_fallback'], '交差の θ の中央', res['arms'][nm]['cross_theta']['median'])
    # 今の C + pop (PROP-145 の off、w 0.15): δ_R の OOF の raw に w·pop0 (feat_r の pop、欠けは 0) を足して θ を選び直す (scripts/p145/nb_theta.py の R 版)
    o = pickle.load(open(OOF_DR, 'rb'))
    assert sorted(o['oof']) == [7, 17, 27, 37, 47, 57, 67, 77], sorted(o['oof'])
    TT = pd.read_parquet(os.path.join(FX.P133, 'train.parquet'), columns=['qid', 'key', 'kind', 'lane', 'molecule_id'])
    ix = pd.Series(np.arange(len(TT)), index=pd.MultiIndex.from_arrays([TT.qid.values, TT.key.values]))
    assert ix.index.is_unique
    j = ix.reindex(pd.MultiIndex.from_arrays([np.asarray(o['qid']), np.asarray(o['key'])])).values
    assert not np.isnan(j).any(), 'OOF の行が train.parquet に無い'
    T = TT.iloc[j.astype(int)].reset_index(drop=True)
    assert set(T.kind) == {'H'} and (T.molecule_id.astype(str).values == np.asarray(o['molecule_id']).astype(str)).all()
    pop = np.full(len(T), np.nan)
    for l in sorted(set(T.lane)):
        m = T.lane.values == l
        F = pd.read_parquet(os.path.join(XR.FEAT_R, f'{l}.parquet'), columns=['molecule_id', 'key', 'pop'])
        fx = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_arrays([F.molecule_id.astype(str).values, F.key.values]))
        assert fx.index.is_unique, l
        jj = fx.reindex(pd.MultiIndex.from_arrays([T.molecule_id.astype(str).values[m], T.key.values[m]])).values
        assert not np.isnan(jj).any(), (l, 'feat_r に無い OOF の行')
        pop[m] = F['pop'].values[jj.astype(int)]
    assert np.isfinite(pop).mean() > 0.5 and np.nanstd(pop) > 0, '知名度の列が退化'
    p0 = np.nan_to_num(pop, nan=0.0)

    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))
    for s, (p_, r_) in o['oof'].items():
        assert float(np.max(np.abs(sig(r_) - p_))) < 1e-6, ('OOF の確率が sigmoid(raw) でない', s)
    oo = dict(o, oof={s: (sig(r + W145 * p0), r + W145 * p0) for s, (_, r) in o['oof'].items()})
    os.makedirs(OUTF, exist_ok=True)
    op = os.path.join(OUTF, 'oof_dR_pop.pkl')
    pickle.dump(oo, open(op, 'wb'))
    S2.set_partner(XR.E1W_R)
    th1 = FX.theta_of(op)
    res['Apop'] = dict(w=W145, oof=os.path.relpath(OOF_DR, MAIN), pop=dict(rows=int(len(pop)), na=float(np.isnan(pop).mean()),
                                                                          src='p136/feat_r の pop (lane h・h_c1)、欠けは 0'),
                       theta_sel=th1['theta_sel'], theta=th1['theta_value'], fallback=th1['theta_fallback'], theta_dR=TH_DR)
    log('θ Apop', th1['theta_sel'], th1['theta_value'], 'fb', th1['theta_fallback'])
    os.makedirs(EV4D, exist_ok=True)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('final_theta.json 書いた')


def stage_ident():
    rep = {}
    for r in SPL:
        for h in (0, 1):
            a = pickle.load(open(os.path.join(OUTB, 'arms', f'A0_{r}_h{h}', 'pred.pkl'), 'rb'))
            b = pickle.load(open(os.path.join(ARMS_A, f'NPX_{r}_h{h}', 'pred.pkl'), 'rb'))
            assert a['n_trees'] == b['n_trees'], (r, h, a['n_trees'], b['n_trees'])
            mx = max(float(np.abs(a['pred'][l][s][k] - b['pred'][l][s][k]).max()) for l in a['pred'] for s in a['seeds'] for k in (0, 1))
            oa = pickle.load(open(os.path.join(OUTB, 'arms', f'A0_{r}_h{h}', 'oof.pkl'), 'rb'))
            ob = pickle.load(open(os.path.join(ARMS_A, f'NPX_{r}_h{h}', 'oof.pkl'), 'rb'))
            mo = max(float(np.abs(oa['oof'][s][k] - ob['oof'][s][k]).max()) for s in oa['oof'] for k in (0, 1))
            rep[f'{r}_h{h}'] = dict(n_trees=a['n_trees'], pred_maxabs=mx, oof_maxabs=mo)
    ok = all(v['pred_maxabs'] == 0 and v['oof_maxabs'] == 0 for v in rep.values())
    # 分子ごとの RR (採点の器を通した XB) も
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame()
    _, _, XA, _ = XR.run_arms(E, ke, ARMS_A)
    _, _, X0, _ = XR.run_arms(E, ke, os.path.join(OUTB, 'arms'), prefix='A0')
    rr = {v: float(np.abs(XA[v] - X0[v]).max()) for v in XA}
    res = dict(prop='PROP-147', id='p147-s0 A_0', arms=rep, rr_maxabs=rr, pass_=bool(ok and all(x == 0 for x in rr.values())))
    json.dump(res, open(os.path.join(EV0, 'a0_ident.json'), 'w'), indent=1, ensure_ascii=False)
    log('A_0', res)
    assert res['pass_'], 'A_0 が保存の A と一致しない (器の差を説明するまで腕を読まない)'


# ---------------------------------------------------------------- 段 2 の器の identity (既定の経路が不変)
def stage_ident2():
    """段 2 の改修 (attach_extra・lane_frames_b・bind の引数) の後も、列を足さない腕の経路が段 1 と全桁同じ。
    B1_r1_h0 を 2 seed (7・17)・OOF なしで scratch の dir に学び直し、保存の B1_r1_h0 の pred.pkl (同じ seed) と n_trees を比べる。
    fit_x.py は変えていない (束縛し直しは fit_b の中だけ)"""
    out = os.path.join(OUTB, '_ident2'); ev = os.path.join(out, 'ev')
    nm = 'B1_r1_h0'
    assert not os.path.exists(os.path.join(out, 'arms', nm, 'pred.pkl')), '学び直しの出力が既にある'
    bind('B1', out=out, ev=ev)
    feats, _ = FA.feats_mono()
    assert 'stk' not in feats and len(feats) == 155
    a0, b0 = _lf0(feats), FA.lane_frames(feats)
    lf_same = all(a0[l].equals(b0[l]) for l in a0) and list(a0) == list(b0)
    FX.stage_arm(nm, 2, False)
    a = pickle.load(open(os.path.join(out, 'arms', nm, 'pred.pkl'), 'rb'))
    b = pickle.load(open(os.path.join(OUTB, 'arms', nm, 'pred.pkl'), 'rb'))
    mx = {l: max(float(np.abs(a['pred'][l][sd][k] - b['pred'][l][sd][k]).max()) for sd in a['seeds'] for k in (0, 1)) for l in a['pred']}
    res = dict(prop='PROP-147', id='p147-s2 ident_default', arm=nm, seeds=a['seeds'], n_trees=[a['n_trees'], b['n_trees']],
               pred_maxabs=mx, lane_frames_same=bool(lf_same), fit_x_changed=False,
               rule='段 2 の改修の後の fit_b で、列を足さない腕 (B1) を同じ seed で学び直すと保存の段 1 の pred と全桁一致 (max |Δ| = 0)・木の数も一致')
    res['pass'] = bool(lf_same and a['n_trees'] == b['n_trees'] and all(v == 0 for v in mx.values()))
    os.makedirs(EV2D, exist_ok=True)
    json.dump(res, open(os.path.join(EV2D, 'ident_default.json'), 'w'), indent=1, ensure_ascii=False)
    log('ident2', res)
    assert res['pass'], '段 2 の改修で既定の経路が変わった'


# ---------------------------------------------------------------- 段 1 の採点 (主と記述の対、判定の細目は次の runner)
def stage_score(stage=1):
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    AB = os.path.join(OUTB, 'arms')
    R_ = {'A': XR.run_arms(E, ke, ARMS_A)}
    sts = ('B1', 'B1h', 'B1e', 'B1all', 'B1ns') + (('B2', 'B2a', 'B2b', 'B2e', 'B3') if stage == 2 else ()) + \
        (('B2', 'B2e', 'B3mn', 'B3me', 'B3mc') if stage == 3 else ())
    for st in sts:
        if all(os.path.exists(os.path.join(AB, f'{st}_{r}_h{h}', 'oof.pkl')) for r in SPL for h in (0, 1)):
            R_[st] = XR.run_arms(E, ke, AB, prefix=st)
        else:
            log('欠け', st)
    pairs = [('B1', 'A'), ('B1h', 'A'), ('B1e', 'B1'), ('B1all', 'A'), ('B1', 'B1h'), ('B1ns', 'B1'), ('B1ns', 'A')]
    if stage == 2:
        pairs = [('B2', 'B1'), ('B2', 'A'), ('B1', 'A'), ('B2e', 'B2'), ('B2e', 'B1e'), ('B1e', 'B1'), ('B2a', 'B1'), ('B2b', 'B1'),
                 ('B2b', 'B2'), ('B3', 'B1all')]
    if stage == 3:
        pairs = [('B3mn', 'B2'), ('B3me', 'B3mn'), ('B3mc', 'B3me'), ('B3mc', 'B2'), ('B3me', 'B2'), ('B3mn', 'A'), ('B3mc', 'A'),
                 ('B2', 'A'), ('B2', 'B1'), ('B3me', 'B2e')]
    res = dict(prop='PROP-147', id=f'p147-s{stage} (採点の一次)', rule='experiments/evidence/p147-rule/rule.json', tau=TAU,
               theta={st: {nm: dict(sel=v['theta_sel'], value=round(v['theta_value'], 4), fb=v['theta_fallback']) for nm, v in R_[st][0].items()} for st in R_},
               levels={st: {v: FX.lvx(R_[st][2][v], {c: lay == c for c in FX.LAY}) for v in ('on', 'off')} for st in R_}, pairs={})
    for a, b in pairs:
        if a in R_ and b in R_:
            res['pairs'][f'{a}-{b}'] = {v: S2.pair_read(E, R_[a][2][v], R_[b][2][v], cells, lay, R_[a][1][v], R_[b][1][v], TAU) for v in ('on', 'off')}
    for st in R_:   # 守りを外す読み (守りなし − 守りつき)
        res['pairs'][f'{st}:off-on'] = S2.pair_read(E, R_[st][2]['off'], R_[st][2]['on'], cells, lay, R_[st][1]['off'], R_[st][1]['on'], TAU)
    e1ok = S2.partner_top1_correct(ke)
    res['guard_counts'] = {st: S2.guard_rec(R_[st][3], lay, e1ok) for st in R_}
    m = res['pairs'].get('B1-A', {}).get('on', {}).get('D_EV1x')
    if m and stage == 1:
        res['main'] = dict(pair='B1+守り − A+守り', D_EV1x=m, verdict='positive' if m['lo'] > 0 else ('stop (B1 の形を採らない)' if m['hi'] < 0 else 'tie'))
    m2 = res['pairs'].get('B2-B1', {}).get('on', {}).get('D_EV1x')
    if m2 and stage == 2:
        ba = res['pairs'].get('B2-A', {}).get('on', {}).get('D_EV1x')
        res['main'] = dict(pair='B2+守り − B1+守り', D_EV1x=m2, B2_minus_A=ba,
                           verdict='positive' if m2['lo'] > 0 else ('stop (ranker の点を形に入れない)' if m2['hi'] < 0 else 'tie'))
    m3 = res['pairs'].get('B3mn-B2', {}).get('on', {}).get('D_EV1x')
    if m3 and stage == 3:
        res['main'] = dict(pair='B3mn+守り − B2+守り', D_EV1x=m3,
                           B3me_minus_B3mn=res['pairs'].get('B3me-B3mn', {}).get('on', {}).get('D_EV1x'),
                           B3mc_minus_B3me=res['pairs'].get('B3mc-B3me', {}).get('on', {}).get('D_EV1x'),
                           verdict='positive' if m3['lo'] > 0 else ('stop (B3m 系を採らない)' if m3['hi'] < 0 else 'tie (§2.6 の 4 で読む)'))
    pm = E[['molecule_id', 'layer', 'source']].copy()
    for st in R_:
        pm[f'{st}_on'] = R_[st][2]['on']; pm[f'{st}_off'] = R_[st][2]['off']
    pm.to_parquet(os.path.join(OUTB, f'ev1_s{stage}.parquet'), index=False)
    res['per_mol'] = os.path.relpath(os.path.join(OUTB, f'ev1_s{stage}.parquet'), MAIN)
    evd = {1: EV1D, 2: EV2D, 3: EV3D}[stage]
    os.makedirs(evd, exist_ok=True)
    json.dump(res, open(os.path.join(evd, 'score.json'), 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('score', res.get('main'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--arm')
    ap.add_argument('--nseed', type=int, default=8)
    a = ap.parse_args()
    dict(sib=stage_sib, split=stage_split, kpop=stage_kpop, prep_hx=stage_prep_hx, ident=stage_ident, score=stage_score,
         ident2=stage_ident2, score2=lambda: stage_score(2), score3=lambda: stage_score(3), final_theta=stage_final_theta,
         final=lambda: stage_final(a.arm))[a.stage]() \
        if a.stage != 'arm' else stage_arm(a.arm, a.nseed)
