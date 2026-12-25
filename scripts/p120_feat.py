"""PROP-120 段 1b の特徴の器 (.venv、CPU): A の集合 (A_a_inB) の全候補に C の特徴を付け、lane ごとの表にする。
lane = 再生の 9 lane (SP.SPECS) + h・h_c1 (学習、H′ の点は OOF) + j_c1np (J-c1 (cap10) の J-np 250 分子、β_deny の記述)。
特徴 (§2.2、由来の旗 f_*・from_pc は入れない):
  A の特徴 = H′ の特徴 (p118_score.FEATS) から旗を除いた 14 列 / H′ の点 A_a・A_a_rank・A_a_gap (= A_a − 分子の最大)
  GL・ICE・frag = 同じ分子式の群 (集合の中、p120/smi の formula) で有限の点が 2 本以上のときだけ群の中の z (標本 SD、SD 0 は 0 = gl_fuse._z)
     と群の中の順位 (降順、1 始まり)。それ以外は NaN (c19 は欠けを 0 と置くが C は欠けのまま渡す)。frag_gap = 点 − 分子の最大
     点の出どころ: 9 lane = v5 の保存 (kw・kw_add) → p119/add → p120/glice の先勝ち (p120_glice.lane_saved と同じ)、h・h_c1・j_c1np = p120/glice の chunk。
     frag = p120/frag (GL も有限の ICE も無い分子だけ、NB cell 29)
  e1 (β_allow) = 窓の上位 60 (order_list = metric key の重複除去 + 0.15·知名度) の候補だけに、ranker の生の点 e1_raw・窓の中の順位 e1_rank・
     e1_gap (= 生の点 − 窓の最大)。9 lane = capture の M に v5 の ranker (p114_prep.build_base と同じ経路)、h・h_c1 = p120/e1h (OOF、4 seed 平均)
  PC (β_allow) = pass 2 の上位 25 だけに pc_z = S − 0.25·知名度 (FP の近さの z、論点 8) と pc_rank。9 lane = p119/pc_deep の v5、
     h・h_c1・j_c1np = p117/feat の jsonl (pc_smi・pc_S の上位 25、知名度は p117/feat の parquet の pop)
  pop (β_allow+pop) = p117/feat の parquet の pop (jnp_c1 は p121 A′ の pop、h・h_c1 は p120 a_out の pop)
突き合わせは全部 casmi.metric の metric_key(SMILES) (cache: data/processed/p120/mkey.pkl)。
出力: data/processed/p120/feat/<lane>.parquet (git 外)、experiments/evidence/p120-feat/feat.json (被覆・H2・H3・H5・H7)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py [--lanes ...]
"""
import argparse, glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_MKS = _p132_load('mkeys')   # metric key のまとめ計算と cache (src/casmi/mkeys.py)

PR = SP.PR
OUT = os.path.join(PR, 'p120/feat')
EV = os.path.join(ROOT, os.environ.get('P120_FEAT_EV', 'experiments/evidence/p120-feat'))   # PROP-122 で差し替え
# PROP-134: env P120G_HTE_EXTRA の lane (p120_glice.H_TE に足す H 型) は 9 lane の経路 (v5 の保存・capture・pc_deep) を通さない (既定は無し)
_HTE_EXTRA = {x.split('=', 1)[0] for x in os.environ.get('P120G_HTE_EXTRA', '').split(',') if '=' in x}
LANES9 = [l for l in SP.SPECS if l not in _HTE_EXTRA]
HL = ('h', 'h_c1', 'j_c1np')
ALL = LANES9 + list(HL)
# e1 の窓の点 (e1_raw・e1_rank・e1_gap) の無い set: j_c1np (β_deny の記述) と PROP-130 の J (c2) 3 set (e1 の ranker の OOF の点が無い。
# δ の 150 列は e1_raw を使わない、守りの e1top は J (c2) で欠け = rules.json に記す)
NOE1 = ('j_c1np', 'j_alt', 'j_e180', 'j_np')
# PROP-134: env P120_NOE1 の lane も e1 の窓の点を付けない (up1 の e1 は段 3 で作る。既定は無し)
_NOE1_ENV = tuple(x for x in os.environ.get('P120_NOE1', '').split(',') if x)
NOE1 = NOE1 + _NOE1_ENV
FLAGS = ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc']
A_FEATS = ['fz_z', 'fz_gap', 'rank_fz', 'fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']
F_GLICE = ['gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'frag_z', 'frag_gap']
F_HP = ['A_a', 'A_a_rank', 'A_a_gap']
F_PATH = ['e1_raw', 'e1_rank', 'e1_gap', 'pc_z', 'pc_rank']
MKF = SP.rp('p120/mkey.pkl')
_MK = {}


def log(*a):
    print('[p120 feat]', *a, flush=True)


_mk1 = _MKS._key2   # (s, metric_key(s))、例外は None (PROP-132 R1)


def mkeys(smis):
    """SMILES → metric_key (cache つき、並列)"""
    return _MKS.cached_legacy(smis, _MK, MKF, _mk1, int(os.environ.get('CASMI_MAX_WORKERS', '8')), log)


# ---------------------------------------------------------------- 集合
def load_set(lane):
    cols = ['molecule_id', 'key', 'n_B', 'A_a', 'A_a_rank', 'A_a_inB', 'y'] + A_FEATS
    if lane in ('h', 'h_c1'):
        a = pd.read_parquet(SP.rp(f'p120/a_out/{lane}.parquet'), columns=cols + ['pop'])
    elif lane == 'jnp_c1':
        a = pd.read_parquet(os.path.join(PR, 'p121/a0/A/jnp_c1.parquet'), columns=[c for c in cols if c != 'y'] + ['pop'])
        a = a[a.A_a_inB]
        tr = pd.read_parquet(os.path.join(PR, 'p118/a_out/jnp_c1.parquet'), columns=['molecule_id', 'key', 'y'])
        tr = tr[tr.y][['molecule_id', 'key']].assign(y=True)
        a = a.merge(tr, on=['molecule_id', 'key'], how='left'); a['y'] = a.y.fillna(False).astype(bool)
    else:
        src = 'j_c1' if lane == 'j_c1np' else lane
        a = pd.read_parquet(SP.rp(f'p118/a_out/{src}.parquet'), columns=cols)                    # PROP-123: j_c1x は redirect で p123
        p = pd.read_parquet(SP.rp(f'p117/feat/{src}.parquet'), columns=['molecule_id', 'key', 'pop'])
        if lane == 'j_c1np':   # J-np の 250 分子に絞る (p120_smi.a_set と同じ切り方)
            jn = set(pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
            a = a[a.molecule_id.astype(str).isin(jn)]
            assert a.molecule_id.nunique() == 250, (lane, a.molecule_id.nunique())
        n0 = int(a.A_a_inB.sum())
        a = a[a.A_a_inB].merge(p, on=['molecule_id', 'key'], how='left')
        assert len(a) == n0, (lane, '知名度の表で行が増えた')   # pop の NaN = PubChem の entry が無い候補 (h・h_c1 の a_out の pop と同じ作り)
    a = a[a.A_a_inB].drop(columns='A_a_inB')
    sm = pd.read_parquet(SP.rp(f'p120/smi/{lane}.parquet'))
    a['molecule_id'] = a.molecule_id.astype(str); sm['molecule_id'] = sm.molecule_id.astype(str)
    n0 = len(a)
    a = a.merge(sm, on=['molecule_id', 'key'], how='left')
    assert len(a) == n0 and len(a) == len(sm), (lane, len(a), len(sm), '集合と SMILES 表の行が合わない')
    a = a.sort_values(['molecule_id', 'A_a_rank'], kind='stable').reset_index(drop=True)
    a['mkey'] = mkeys(a.smiles.tolist())
    a['A_a_gap'] = a.A_a - a.groupby('molecule_id').A_a.transform('max')
    return a


# ---------------------------------------------------------------- e1
def e1_lane(lane):
    """{mid: (smiles 上位 60, 生の点)}。p114_prep.build_base と同じ経路 (capture の M に v5 の ranker → order_list)"""
    f = os.path.join(PR, 'p120/e1lane', f'{lane}.pkl')
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    from p111_score import ranker, predict, pop_v1
    from p100_score import order_list
    sp = SP.spec(lane)
    d = pickle.load(open(sp['capture'], 'rb'))
    assert d['sha']['p103_p2nodv_s11.pkl'][1].startswith('aa48ddfb'), lane
    rk = ranker(SP.RANKER_9C); pop = pop_v1()
    out = {}
    for m, r in d['mol'].items():
        s = predict(r['M'], d['cols'], rk)
        idx, scs, forms = order_list(s, r, pop)
        out[str(m)] = ([r['smiles'][i] for i in idx], [float(s[i]) for i in idx], [float(x) for x in scs])
    os.makedirs(os.path.dirname(f), exist_ok=True)
    pickle.dump(out, open(f, 'wb'))
    return out


def h7_e1(lane, E):
    """H7: 作り直した上位 60 が p114/base_v5 の保存と同じ並び・同じ点か"""
    B = pickle.load(open(os.path.join(PR, 'p114/base_v5', f'{lane}.pkl'), 'rb'))
    B = B[0] if isinstance(B, tuple) else B
    n, bad, dmax = 0, 0, 0.0
    for m, v in B.items():
        if not v[0]:
            continue
        n += 1
        e = E.get(str(m))
        if e is None or list(e[0]) != list(v[0]):
            bad += 1; continue
        dmax = max(dmax, float(np.max(np.abs(np.asarray(e[2]) - np.asarray(v[3])))))
    return dict(n_mol=n, list_mismatch=bad, max_abs_order_score=dmax)


def e1_long(lane):
    rows, h2b = [], None
    if lane in _NOE1_ENV:
        return None
    if lane in LANES9:
        E = e1_lane(lane)
        for m, (smis, raw, _) in E.items():
            for i, (s, z) in enumerate(zip(smis, raw)):
                rows.append((m, s, z, i + 1, 1))
    elif lane in ('h', 'h_c1') or (lane == 'j_c1np' and os.path.exists(SP.rp('p120/e1j/e1j.pkl'))) or lane == 'j_c1x':
        # PROP-122: j_c1np は e1_J− の点 (p122_e1j の出力、redirect のときだけ在る。既定では j_c1np の e1 は無いまま)
        # PROP-123: j_c1x は e1_J− の点 (p123_jc1x --stage e1 の出力、p120/e1jx → redirect で p123/e1jx。無ければ落ちる)
        fe = {'j_c1np': 'p120/e1j/e1j.pkl', 'j_c1x': 'p120/e1jx/e1j.pkl'}.get(lane, 'p120/e1h/e1h.pkl')
        e = pickle.load(open(SP.rp(fe), 'rb'))['res']
        for (l, m), r in e.items():
            if l != lane or not r.get('has'):
                continue
            for i, j in enumerate(r['top_idx']):
                rows.append((str(m), r['smiles'][j], float(r['score'][j]), i + 1, int(r['pid'][j] >= 0)))
    else:
        return None
    E = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'e1_raw', 'e1_rank', 'pool'])
    E['mkey'] = mkeys(E.smiles.tolist())
    E = E.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    E['e1_gap'] = E.e1_raw - E.groupby('molecule_id').e1_raw.transform('max')
    return E


# ---------------------------------------------------------------- PC
def pc_long(lane, set_keys=None):
    """PC の pass 2 の上位 25 (pc_rank はこの list の中の位置)。
    h・h_c1・j_c1np: p117/feat の候補の表 (korder) は fz の順で KEY_CAP までなので、S (= fz_z + 0.25·知名度) の上位 25 でも
    fz の順が cap の外の PC の key は表に無い (知名度も無い)。その key は A の集合 (表から作る) にも居ない → 突き合わせに使われないので
    数えて飛ばす。集合に居るのに知名度が無いものは assert で落とす"""
    rows, skip = [], []
    if lane in LANES9:
        d = json.load(open(os.path.join(PR, 'p119/pc_deep', f'{lane}.json')))['mol']
        for m, r in d.items():
            v = r.get('v5') or {}
            for i, (s, S, p) in enumerate(zip(v.get('pc') or [], v.get('pc_fz') or [], v.get('pc_pop') or [])):
                rows.append((str(m), s, float(S) - 0.25 * float(p), i + 1))
    else:
        src = 'j_c1' if lane == 'j_c1np' else lane
        pop = pd.read_parquet(SP.rp(f'p117/feat/{src}.parquet'), columns=['molecule_id', 'key', 'pop'])
        pop = dict(zip(zip(pop.molecule_id.astype(str), pop.key), pop['pop']))
        for ln in open(SP.rp(f'p117/feat/{src}.jsonl')):
            r = json.loads(ln); m = str(r['molecule_id'])
            for i, (k, s, S) in enumerate(list(zip(r.get('pc_keys') or [], r.get('pc_smi') or [], r.get('pc_S') or []))[:25]):
                p = pop.get((m, k))
                if p is None:
                    assert set_keys is not None and (m, k) not in set_keys, (lane, m, k, 'PC の key の知名度が無い (集合に居る)')
                    skip.append(i + 1)
                    continue
                rows.append((m, s, float(S) - 0.25 * float(p), i + 1))
    P = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'pc_z', 'pc_rank'])
    P['mkey'] = mkeys(P.smiles.tolist())
    P = P.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    return P, dict(skip_not_in_table=len(skip), skip_rank_median=float(np.median(skip)) if skip else None,
                   pc_rows=int(len(P)), pc_z_nan=int(P.pc_z.isna().sum()))


# ---------------------------------------------------------------- GL / ICE / frag
def _fin(v):
    return v is not None and isinstance(v, (int, float)) and np.isfinite(v)


def glice_long(lane):
    """(GL, ICE, 被覆の分子) の long 表。先勝ち = v5 の保存 → p119/add → p120/glice"""
    if lane in LANES9:
        from p120_glice import lane_saved
        _, GL, ICE, app_gl, app_ice = lane_saved(lane)
        GL = {m: dict(d or {}) for m, d in GL.items()}; ICE = {m: dict(d or {}) for m, d in ICE.items()}
        for D, nm in ((GL, 'gl_out.json'), (ICE, 'ice_out.json')):
            for m, d in json.load(open(os.path.join(PR, 'p120/glice', lane, nm))).items():
                tg = D.setdefault(str(m), {})
                for c, v in d.items():
                    if not _fin(tg.get(c)) and _fin(v):
                        tg[c] = v
    else:
        GL, ICE = {}, {}
        dirs = sorted(glob.glob(os.path.join(SP.rp(f'p120/glice/{lane}'), 'c*')))
        assert dirs and all(os.path.exists(os.path.join(d, 'control.json')) for d in dirs), (lane, 'glice が済んでいない')
        for d in dirs:
            for D, nm in ((GL, 'gl_out.json'), (ICE, 'ice_out.json')):
                for m, dd in json.load(open(os.path.join(d, nm))).items():
                    D.setdefault(str(m), {}).update(dd)
        app_gl = {m for m, d in GL.items() if any(_fin(v) for v in d.values())}
        app_ice = {m for m, d in ICE.items() if any(_fin(v) for v in d.values())}
    out = {}
    for nm, D in (('gl', GL), ('ice', ICE)):
        rows = [(str(m), s, float(v)) for m, d in D.items() for s, v in d.items() if _fin(v)]
        T = pd.DataFrame(rows, columns=['molecule_id', 'smiles', nm])
        T['mkey'] = mkeys(T.smiles.tolist())
        out[nm] = T.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    fr = json.load(open(SP.rp(f'p120/frag/{lane}.json')))
    T = pd.DataFrame([(str(m), s, float(v)) for m, d in fr.items() for s, v in d.items() if _fin(v)], columns=['molecule_id', 'smiles', 'frag'])
    T['mkey'] = mkeys(T.smiles.tolist())
    out['frag'] = T.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    return out, app_gl, app_ice


def grp_z(a, col):
    """同じ分子式の群 (分子 × formula) の中で有限が 2 本以上のときの z (ddof=1、SD 0 は 0) と降順の順位"""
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


# ---------------------------------------------------------------- 1 lane
def build(lane):
    a = load_set(lane)
    st = dict(rows=int(len(a)), mols=int(a.molecule_id.nunique()), pos=int(a.y.sum()), no_mkey=int(a.mkey.isna().sum()),
              pop_nan=float(a['pop'].isna().mean()),
              no_formula=int(a.formula.isna().sum()))
    G, app_gl, app_ice = glice_long(lane)
    for nm, T in G.items():
        a = a.merge(T[['molecule_id', 'mkey', nm]], on=['molecule_id', 'mkey'], how='left')
    a['gl_z'], a['gl_rank'] = grp_z(a, 'gl')
    a['ice_z'], a['ice_rank'] = grp_z(a, 'ice')
    a['frag_z'], _ = grp_z(a, 'frag')
    a['frag_gap'] = (a.frag - a.groupby('molecule_id').frag.transform('max')).astype(np.float32)
    mids = set(a.molecule_id)
    cg = a.molecule_id.isin(app_gl); ci = a.molecule_id.isin(app_ice)
    st['glice'] = dict(mol_gl=len(mids & app_gl), mol_ice=len(mids & app_ice), mol_frag=int(a[a.frag.notna()].molecule_id.nunique()),
                       frac_mol_gl=len(mids & app_gl) / len(mids), frac_mol_ice=len(mids & app_ice) / len(mids),
                       H5_gl_missing_in_cov=float(a.gl[cg].isna().mean()) if cg.any() else None,
                       H5_ice_missing_in_cov=float(a.ice[ci].isna().mean()) if ci.any() else None,
                       gl_z_finite=float(a.gl_z.notna().mean()), ice_z_finite=float(a.ice_z.notna().mean()), frag_z_finite=float(a.frag_z.notna().mean()))
    E = e1_long(lane)
    if E is not None:
        a = a.merge(E[['molecule_id', 'mkey', 'e1_raw', 'e1_rank', 'e1_gap', 'pool']], on=['molecule_id', 'mkey'], how='left')
        n_e1 = a.groupby('molecule_id').e1_raw.count()
        st['e1'] = dict(mols_with_window=int(E.molecule_id.nunique()), frac_cand=float(a.e1_raw.notna().mean()),
                        per_mol_median=float(n_e1.median()), per_mol_median_by_pos=None)
        if lane in ('h', 'h_c1'):
            st['e1']['truth_with_pool_point'] = int((a.y & (a.pool == 1)).sum())
            st['e1']['truth_with_gen_point'] = int((a.y & (a.pool == 0)).sum())
        a = a.drop(columns='pool')
    else:
        for c in ('e1_raw', 'e1_rank', 'e1_gap'):
            a[c] = np.nan
        st['e1'] = 'なし (K4: β_allow の J-c1np は未測)'
    P, pst = pc_long(lane, set(zip(a.molecule_id.astype(str), a.key)))
    a = a.merge(P[['molecule_id', 'mkey', 'pc_z', 'pc_rank']], on=['molecule_id', 'mkey'], how='left')
    st['pc'] = dict(frac_cand=float(a.pc_z.notna().mean()), per_mol_median=float(a.groupby('molecule_id').pc_z.count().median()), **pst)
    assert len(a) == st['rows'], (lane, '突き合わせで行が増えた')
    # H3 / H6
    feats = A_FEATS + F_HP + F_GLICE + F_PATH
    assert not (set(feats) & set(FLAGS)), 'H6'
    for c in A_FEATS + F_HP:
        assert a[c].notna().any() and (a[c] != 0).any(), (lane, c, '全ゼロ・全欠け')
    for c in ('gl_z', 'ice_z'):
        assert a[c].notna().any(), (lane, c, '全欠け (配線切れ)')
    if lane not in NOE1:
        assert a.e1_raw.notna().any() and a.pc_z.notna().any(), (lane, 'e1・PC が全欠け')
    else:
        assert a.pc_z.notna().any(), (lane, 'PC が全欠け')
    assert a.groupby('molecule_id').size().min() >= 1
    fo = SP.rp(f'p120/feat/{lane}.parquet'); os.makedirs(os.path.dirname(fo), exist_ok=True)
    keep = ['molecule_id', 'key', 'mkey', 'smiles', 'formula', 'y', 'n_B', 'pop', 'gl', 'ice', 'frag'] + feats
    a[keep].to_parquet(fo, index=False)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default=','.join(ALL))
    a = ap.parse_args()
    os.makedirs(EV, exist_ok=True)
    fj = os.path.join(EV, 'feat.json')
    rep = json.load(open(fj)) if os.path.exists(fj) else {}
    for lane in a.lanes.split(','):
        st = build(lane)
        if lane in LANES9:
            st['H7_e1'] = h7_e1(lane, e1_lane(lane))
        rep[lane] = st
        log(lane, json.dumps(st, ensure_ascii=False, default=float))
        json.dump(rep, open(fj, 'w'), indent=1, ensure_ascii=False, default=float)


_p132_guard(__name__, {'_mk1', 'mkeys'})

if __name__ == '__main__':
    main()
