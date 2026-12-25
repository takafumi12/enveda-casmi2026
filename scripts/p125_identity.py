"""PROP-125 段 3 の後段 (.venv、CPU): smoke の nbrun の出力で S1・S2・S3 (rules.json smoke、rules_add1・rules_add2)。
  S1: NB の C の表 (working/p125/ctab.parquet) と判定の基準 (data/processed/p125/c0/formula/feat_<lane>.parquet、A′ の formula) の列ごとの差。
      行 (分子, key) の一致 (mb32 の A′ だけの行は別に数える)、A の列・e1・PC・順位は dtype の許容、GL/ICE/frag の欠けの型と適用分子はビット一致
      (NB の key ≠ 判定の mkey の行は版の差として外して数える)、GL/ICE/frag の値の差は記述
  S2: NB の C の表を手元の器 (scripts/c125 + .venv の lightgbm、重み 16 本) に入れた 25 本 = NB の両腕の list (working/p125/lists.json)
  S3: NB の両腕 − 再生 (data/processed/p125/c0/formula/per_mol.parquet の *_new) の層ごとの MRR の差 (記述) と、NB の両腕 − 同じ run の α_d の list
      (帯の C2 の登録し直しの材料、rules.json band_reregister)
  --dry: NB を走らせる前の器の検査。p121 の smoke の出力 (A.parquet・gl_out・ice_out・pc_lists_v5) に判定の足し (p120/glice・p120/frag)
         と判定の e1 (p120/e1lane) を入れて c125.feat.build を回し、S1 と同じ比較をする
出力: experiments/evidence/p125-smoke/identity.json (--dry は dry.json)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p125_identity.py [--dry] [--lanes ...]
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from c125 import feat as CF, nbio as CN  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
REF = os.path.join(PR, 'p125/c0/formula')
EV = os.path.join(ROOT, 'experiments/evidence/p125-smoke')
LANES6 = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
MKC = os.path.join(PR, 'p125/mkey_local.pkl')
MK = {}
A_COLS = CF.A_FEATS + ['A_a', 'A_a_rank', 'A_a_gap']
PATH_COLS = ['e1_raw', 'e1_rank', 'e1_gap', 'pc_z', 'pc_rank']
GLICE_VAL = ['gl', 'ice', 'frag', 'gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'frag_z', 'frag_gap']
MKEY_VER_MAX = {'mb32': 6, 'jnp_c1': 24, 'e180_400': 5, 'rest_0': 10, 'rest_1': 8, 'rest_2': 7}   # rules_add1 mkey.S1_tolerance
APRIME_ONLY = {'mb32': 5}                                                                      # rules_add2 S1_known_rows


def mk_load():
    for f in ('p120/mkey.pkl', 'p122/mkey.pkl', 'p123/mkey.pkl', 'p125/mkey_local.pkl'):
        p = os.path.join(PR, f)
        if os.path.exists(p):
            MK.update(pickle.load(open(p, 'rb')))


def _mk1(s):
    from casmi.metric import metric_key
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def mk_fill(smis):
    need = sorted({s for s in smis if isinstance(s, str) and s and s not in MK})
    if need:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as P:
            for s, k in P.imap_unordered(_mk1, need, chunksize=256):
                MK[s] = k
        ex = pickle.load(open(MKC, 'rb')) if os.path.exists(MKC) else {}
        ex.update({s: MK[s] for s in need}); pickle.dump(ex, open(MKC + '.tmp', 'wb')); os.replace(MKC + '.tmp', MKC)
        print('[p125 id] metric_key', len(need), flush=True)


def mk(s):
    return MK.get(s) if isinstance(s, str) else None


def ulp_ok(x, y, dt):
    """dtype の許容 (rules.json S1): float32 ≤ 4 ULP・float64 相対 1e-12・int/bool はビット一致。欠けは欠け同士で一致"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    nx, ny = np.isnan(x), np.isnan(y)
    ok = nx & ny
    both = ~nx & ~ny
    if dt == 'float32':
        tol = 4 * np.spacing(np.abs(y).astype(np.float32)).astype(float)
        ok |= both & (np.abs(x - y) <= tol)
    elif dt == 'float64':
        ok |= both & (np.abs(x - y) <= 1e-12 * np.maximum(np.abs(y), 1e-300))
    else:
        ok |= both & (x == y)
    return ok


def a_run_check(nb, a_run, ref):
    """rules_add3 S1_A_cols: A の列は NB の同じ run の A.parquet (load_set) とビット一致、行も同じ run の集合と一致。判定の A′ との差は記述"""
    X = nb[['molecule_id', 'key'] + A_COLS].copy(); X['molecule_id'] = X.molecule_id.astype(str)
    Y = a_run[['molecule_id', 'key'] + A_COLS].copy(); Y['molecule_id'] = Y.molecule_id.astype(str)
    J = X.merge(Y, on=['molecule_id', 'key'], how='outer', suffixes=('_nb', ''), indicator=True)
    r = dict(rows_nb=int(len(X)), rows_run=int(len(Y)), nb_only=int((J._merge == 'left_only').sum()), run_only=int((J._merge == 'right_only').sum()))
    B = J[J._merge == 'both']
    bad = {}
    for c in A_COLS:
        x, y = B[c + '_nb'].astype(float).values, B[c].astype(float).values
        bad[c] = int((~((np.isnan(x) & np.isnan(y)) | (x == y))).sum())
    r['bad'] = bad
    r['pass'] = bool(r['nb_only'] == 0 and r['run_only'] == 0 and all(v == 0 for v in bad.values()))
    R = ref.copy(); R['molecule_id'] = R.molecule_id.astype(str)
    K = Y.merge(R[['molecule_id', 'key'] + A_COLS], on=['molecule_id', 'key'], how='inner', suffixes=('_run', ''))
    jd = {}
    for c in ('lib', 'lib_rank', 'A_a', 'A_a_rank'):
        x, y = K[c + '_run'].astype(float).values, K[c].astype(float).values
        d = ~((np.isnan(x) & np.isnan(y)) | (x == y))
        jd[c] = dict(rows=int(d.sum()), mols=int(K.molecule_id[d].nunique()), max_abs=float(np.nanmax(np.abs(x - y))) if len(x) else 0.0)
    r['vs_judge_aprime'] = jd
    return r


def s1(nb, ref, lane, a_run=None):
    """a_run (NB の同じ run の A.parquet の load_set) を渡すと、A の列は a_run とのビット一致で合否 (rules_add3)、判定の A′ との差は記述"""
    nb = nb.copy(); ref = ref.copy()
    nb['molecule_id'] = nb.molecule_id.astype(str); ref['molecule_id'] = ref.molecule_id.astype(str)
    J = nb.merge(ref, on=['molecule_id', 'key'], how='outer', suffixes=('_nb', ''), indicator=True)
    r = dict(rows_nb=int(len(nb)), rows_ref=int(len(ref)), both=int((J._merge == 'both').sum()),
             nb_only=int((J._merge == 'left_only').sum()), ref_only=int((J._merge == 'right_only').sum()))
    r['rows_ok_vs_judge'] = bool(r['ref_only'] == 0 and r['nb_only'] <= APRIME_ONLY.get(lane, 0))   # 記述 (a_run があるとき)
    r['rows_ok'] = r['rows_ok_vs_judge']
    B = J[J._merge == 'both'].reset_index(drop=True)
    ver = (B.mkey_nb.fillna('#') != B.mkey.fillna('#')).values
    r['mkey_version_rows'] = int(ver.sum()); r['mkey_version_mols'] = int(B.molecule_id[ver].nunique())
    r['mkey_version_ok'] = bool(ver.sum() <= MKEY_VER_MAX.get(lane, 0))
    cols = {}
    for c in A_COLS + PATH_COLS:
        dt = str(ref[c].dtype)
        dt = 'float32' if dt == 'float32' else ('float64' if dt.startswith('float') else 'int')
        sel = ~ver if c in PATH_COLS else np.ones(len(B), bool)
        ok = ulp_ok(B[c + '_nb'].values[sel], B[c].values[sel], dt)
        cols[c] = dict(dtype=dt, n=int(sel.sum()), bad=int((~ok).sum()),
                       max_abs=float(np.nanmax(np.abs(B[c + '_nb'].values[sel].astype(float) - B[c].values[sel].astype(float)))) if sel.any() else None)
    r['cols'] = cols
    if a_run is not None:
        r['A_run'] = a_run_check(nb, a_run, ref)
        r['rows_ok'] = bool(r['A_run']['nb_only'] == 0 and r['A_run']['run_only'] == 0)   # rules_add4 R3: 同じ run の集合で合否
        r['cols_ok'] = bool(r['A_run']['pass'] and all(v['bad'] == 0 for c, v in cols.items() if c not in A_COLS))
    else:
        r['cols_ok'] = bool(all(v['bad'] == 0 for v in cols.values()))
    pat = {}
    for c in ('gl', 'ice', 'frag'):
        a, b = B[c + '_nb'].notna().values[~ver], B[c].notna().values[~ver]
        pat[c] = dict(nb=int(a.sum()), ref=int(b.sum()), diff=int((a != b).sum()))
    r['pattern'] = pat
    r['pattern_ok'] = bool(all(v['diff'] == 0 for v in pat.values()))
    val = {}
    for c in GLICE_VAL:
        x, y = B[c + '_nb'].values[~ver].astype(float), B[c].values[~ver].astype(float)
        m = ~np.isnan(x) & ~np.isnan(y)
        d = np.abs(x - y)[m]
        val[c] = dict(n=int(m.sum()), med_abs=float(np.median(d)) if m.any() else None, p95_abs=float(np.quantile(d, .95)) if m.any() else None,
                      max_abs=float(d.max()) if m.any() else None, frac_gt_1e6=float((d > 1e-6).mean()) if m.any() else None)
    r['glice_values'] = val
    r['S1_pass'] = bool(r['rows_ok'] and r['mkey_version_ok'] and r['cols_ok'] and r['pattern_ok'])
    return r


def dry_feat(lane):
    """器の dry の表: p121 の smoke の出力 (NB の run の A′・gl/ice_out・pc_lists_v5) + 判定の足し・frag・e1 で c125.feat.build。戻り (F, 付帯)"""
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import p114_spec as SP
    from p120_glice import lane_saved
    W = os.path.join(PR, 'p121/smoke', lane, 'kroot/kaggle/working')
    A = pd.read_parquet(os.path.join(W, 'p121/A.parquet'))
    GLd = json.load(open(os.path.join(W, 'gl_work/gl_out.json'))); ICEd = json.load(open(os.path.join(W, 'ice_work/ice_out.json')))
    E1 = {m: (v[0], v[1]) for m, v in pickle.load(open(os.path.join(PR, 'p120/e1lane', f'{lane}.pkl'), 'rb')).items()}
    PC5 = json.load(open(os.path.join(W, 'pc_lists_v5.json')))
    add_gl = json.load(open(os.path.join(PR, 'p120/glice', lane, 'gl_out.json'))); add_ice = json.load(open(os.path.join(PR, 'p120/glice', lane, 'ice_out.json')))
    FR = json.load(open(SP.rp(f'p120/frag/{lane}.json')))
    smis = list(A.smiles.dropna()) + [s for D in (GLd, ICEd, add_gl, add_ice, FR) for d in D.values() for s in (d or {})] + \
        [s for v in E1.values() for s in v[0]] + [s for p in PC5.values() for s in list((p or {}).get('pc') or [])[:25]]
    mk_fill(smis)
    S = CF.load_set(A, mk)
    app_gl, app_ice = CN.app_mols(GLd), CN.app_mols(ICEd)
    need_gl, need_ice = CN.need_adds(S, GLd, app_gl, mk), CN.need_adds(S, ICEd, app_ice, mk)
    _, GLs, ICEs, japp_gl, japp_ice = lane_saved(lane)   # NB の足しの代わりに v5 の保存の点 → 判定の足し (先勝ち)
    GL = CF.merge_first(GLd, CF.merge_first(GLs, add_gl)); ICE = CF.merge_first(ICEd, CF.merge_first(ICEs, add_ice))
    in_ = os.path.join(os.path.realpath(os.path.join(W, '..')), 'input')
    pop = CN.PcPop(os.path.join(in_, 'casmi26-p103-pctier'), os.path.join(in_, 'casmi26-p103-assets/casmi26-pubchem-popularity-prior'))
    P, miss = CF.pc_long(PC5, pop, mk)
    F = CF.build(S, CF.long_scores(GL, 'gl', mk), CF.long_scores(ICE, 'ice', mk), CF.long_scores(FR, 'frag', mk), CF.e1_long(E1, mk), P)
    return F, dict(S=S, app_gl=app_gl, app_ice=app_ice, japp_gl=japp_gl, japp_ice=japp_ice, need_gl=need_gl, need_ice=need_ice, miss=miss)


def dry_lane(lane):
    F, x = dry_feat(lane)
    app_gl, app_ice, japp_gl, japp_ice, need_gl, need_ice, miss = (x[k] for k in ('app_gl', 'app_ice', 'japp_gl', 'japp_ice', 'need_gl', 'need_ice', 'miss'))
    ref = pd.read_parquet(os.path.join(REF, f'feat_{lane}.parquet'))
    r = s1(F, ref, lane, a_run=x['S'])
    r['app'] = dict(gl_eq=bool(app_gl == {str(m) for m in japp_gl}), ice_eq=bool(app_ice == {str(m) for m in japp_ice}))
    r['need'] = dict(gl_mol=len(need_gl), gl_cand=sum(map(len, need_gl.values())), ice_mol=len(need_ice), ice_cand=sum(map(len, need_ice.values())))
    r['pc_window_miss'] = miss
    r['wiring'] = CF.wiring_check(F)
    return r


SM = os.path.join(PR, 'p125/smoke')
MODELS = os.path.join(PR, 'p125/c0/models')


def wk(name):
    return os.path.join(SM, name, 'kroot/kaggle/working')


def comp_of(name):
    return json.load(open(os.path.join(SM, name, 'run.json')))['comp']


def sub_lists(f):
    d = pd.read_csv(f)
    return {str(m): [x for x in str(s).split(';') if x] for m, s in zip(d.molecule_id, d.smiles.fillna(''))}


def rr_of(lists, truth):
    """lists = {mid: [smiles]}、truth = {mid: 正解の metric key}。正解の key が最初に出る位置の逆数 (25 本まで、無ければ 0)"""
    out = {}
    for m, t in truth.items():
        r = 0.0
        for i, s in enumerate((lists.get(m) or [])[:25]):
            if mk(s) == t:
                r = 1.0 / (i + 1); break
        out[m] = r
    return out


def s1prime(lane, T):
    """rules_add4 R1: 同じ run の入力 (A.parquet・本体の gl/ice_out・adds.json・e1raw.json・pc_lists_v5・入力の pctier と知名度) と NB の key
    (mk_nb.json) で c125.feat.build を回し、NB の ctab.parquet の全列とビット一致 (欠けは欠け同士) を見る (合否)"""
    W = wk(lane)
    MN = json.load(open(os.path.join(W, 'p125/mk_nb.json')))
    miss = set()

    def mkn(s):
        if s not in MN:
            miss.add(s); return None
        return MN[s]
    A = pd.read_parquet(os.path.join(W, 'p121/A.parquet'))
    GLd = json.load(open(os.path.join(W, 'gl_work/gl_out.json'))); ICEd = json.load(open(os.path.join(W, 'ice_work/ice_out.json')))
    AD = json.load(open(os.path.join(W, 'p125/adds.json')))
    E1 = {m: (v[0], v[1]) for m, v in json.load(open(os.path.join(W, 'p125/e1raw.json'))).items()}
    PC5 = json.load(open(os.path.join(W, 'pc_lists_v5.json')))
    in_ = os.path.join(os.path.realpath(os.path.join(W, '..')), 'input')
    pop = CN.PcPop(os.path.join(in_, 'casmi26-p103-pctier'), os.path.join(in_, 'casmi26-p103-assets/casmi26-pubchem-popularity-prior'))
    S = CF.load_set(A, mkn)
    P, pmiss = CF.pc_long(PC5, pop, mkn)
    F = CF.build(S, CF.long_scores(CF.merge_first(GLd, AD['gl']), 'gl', mkn), CF.long_scores(CF.merge_first(ICEd, AD['ice']), 'ice', mkn),
                 CF.long_scores(AD['frag'], 'frag', mkn), CF.e1_long(E1, mkn), P)
    r = dict(rows_nb=int(len(T)), rows_re=int(len(F)), mk_missing=len(miss), pc_window_miss=pmiss)
    same_order = len(T) == len(F) and bool((T.molecule_id.astype(str).values == F.molecule_id.astype(str).values).all()) and \
        bool((T.key.values == F.key.values).all())
    r['same_order'] = same_order
    bad = {}
    if same_order:
        for c in [c for c in T.columns if not c.startswith('p_')]:
            x, y = T[c].values, F[c].values
            if x.dtype.kind in 'fc' or y.dtype.kind in 'fc':
                x = x.astype(float); y = y.astype(float)
                nb_ = int((~((np.isnan(x) & np.isnan(y)) | (x == y))).sum())
            else:
                nb_ = int(sum(1 for a, b in zip(x, y) if not (a == b or (a is None and b is None) or (a != a and b != b))))
            if nb_:
                bad[c] = nb_
    r['bad_cols'] = bad
    r['pass'] = bool(same_order and not bad and not miss)
    return r


def nb_lane(lane, B):
    import p114_spec as SP
    from p120_glice import lane_saved
    W = wk(lane)
    h = json.load(open(os.path.join(W, 'p125_health.json')))
    T = pd.read_parquet(os.path.join(W, 'p125/ctab.parquet'))
    L = json.load(open(os.path.join(W, 'p125/lists.json')))
    AL = sub_lists(os.path.join(W, 'p125/submission_alpha_d.csv'))
    ref = pd.read_parquet(os.path.join(REF, f'feat_{lane}.parquet'))
    A_run = pd.read_parquet(os.path.join(W, 'p121/A.parquet'))
    mk_fill(list(A_run.smiles.dropna()))
    r = dict(S1=s1(T, ref, lane, a_run=CF.load_set(A_run, mk)), S1prime=s1prime(lane, T))
    _, _, _, japp_gl, japp_ice = lane_saved(lane)
    GLd = json.load(open(os.path.join(W, 'gl_work/gl_out.json'))); ICEd = json.load(open(os.path.join(W, 'ice_work/ice_out.json')))
    r['S1']['app'] = dict(gl_eq=bool(CN.app_mols(GLd) == {str(m) for m in japp_gl}), ice_eq=bool(CN.app_mols(ICEd) == {str(m) for m in japp_ice}))
    r['S1']['S1_pass'] = bool(r['S1']['S1_pass'] and r['S1']['app']['gl_eq'] and r['S1']['app']['ice_eq'])
    # rules_add4 R1: 合否 = 同じ run の作り直し (S1′) + 行 (同じ run の集合) + 欠けの型と適用分子 (判定とビット一致、B2) + mkey の版の差の許容。
    # 判定との e1・PC の列の dtype の許容 (rules.json S1) は S1_pass に残し、外れたら記述して司令へ
    r['S1_gate'] = bool(r['S1prime']['pass'] and r['S1']['rows_ok'] and r['S1']['pattern_ok'] and r['S1']['mkey_version_ok']
                        and r['S1']['app']['gl_eq'] and r['S1']['app']['ice_eq'])
    # S2: 手元の器 (.venv の lightgbm、重み 16 本) で NB の C の表から 25 本を作り直す
    mk_fill(list(T.smiles.dropna()) + [s for v in AL.values() for s in v] + [s for a in L.values() for v in a.values() for s in v])
    cj = json.load(open(os.path.join(W, 'p125/capped.json')))   # rules_add4 m1: 全件
    capm = set().union(*map(set, cj.values()))   # [rules_add5] gl・ice・frag (α_d に戻した分子の全件)
    assert len(capm) == h['add'].get('capped_n', len(capm)), (lane, '[p125 id] capped.json と健全性の数が違う')
    MN = json.load(open(os.path.join(W, 'p125/mk_nb.json')))   # rules_add4 R2: S2 は NB の key で

    def mkn(s):
        return MN[s] if s in MN else ('#miss#' + s)
    s2 = {}
    for arm, feats in CF.ARMS.items():
        p = CF.predict_agg(B[arm], T, feats)
        pd_ = np.abs(p - T['p_' + arm].values)
        Lc = CF.order(T, p)
        bad, badc, nmol = [], 0, 0
        for m, al in AL.items():
            if m in capm or not Lc.get(m):
                exp = al
            else:
                exp, nf = CF.fill_short(Lc[m], al, mkn)
                badc += int(nf == 0 and exp != L[arm][m])
            nmol += 1
            if exp != L[arm][m]:
                bad.append(m)
        s2[arm] = dict(n_mol=nmol, mismatch=len(bad), mismatch_unfilled=badc, ex=bad[:5], pred_max_abs=float(pd_.max()), pred_n=int(len(p)))
    r['S2'] = s2
    r['S2_pass'] = bool(all(v['mismatch'] == 0 for v in s2.values()))   # rules_add4 R2: 全分子の文字列一致
    # S3: 正解の key で NB の両腕・同じ run の α_d の list を採点し、再生 (formula の per_mol の *_new) と比べる
    tr = pd.read_parquet(os.path.join(comp_of(lane), 'truth.parquet'))
    mk_fill(tr.smiles.tolist())
    truth = {str(m): mk(s) for m, s in zip(tr.molecule_id, tr.smiles)}
    pm = pd.read_parquet(os.path.join(REF, 'per_mol.parquet'))
    pm = pm[pm.lane == lane].copy(); pm['molecule_id'] = pm.molecule_id.astype(str)
    for arm in CF.ARMS:
        x = rr_of(L[arm], truth); pm['nb_' + arm] = pm.molecule_id.map(x)
    x = rr_of(AL, truth); pm['nb_alpha_d'] = pm.molecule_id.map(x)
    x = rr_of(sub_lists(os.path.join(W, 'submission.csv')), truth); pm['nb_sub'] = pm.molecule_id.map(x)   # rules_add4 R4: submission.csv の側 (腕 = h['arm'])
    assert pm[['nb_bp_allow', 'nb_c_rel', 'nb_alpha_d']].notna().all().all(), (lane, '正解の無い分子')
    s3 = {}
    for ly, g in pm.groupby('layer'):
        s3[ly] = dict(n=int(len(g)), **{f'{a}_nb_minus_replay': float((g['nb_' + a] - g[a + '_new']).mean()) for a in CF.ARMS},
                      **{f'{a}_nb_minus_nb_alpha_d': float((g['nb_' + a] - g.nb_alpha_d).mean()) for a in CF.ARMS},
                      **{f'{a}_moved_vs_replay': float(((g['nb_' + a] - g[a + '_new']).abs() > 1e-9).mean()) for a in CF.ARMS},
                      nb_alpha_d=float(g.nb_alpha_d.mean()), **{f'nb_{a}': float(g['nb_' + a].mean()) for a in CF.ARMS},
                      nb_sub=float(g.nb_sub.mean()), sub_minus_list=float((g.nb_sub - g['nb_' + h['arm']]).mean()) if h['arm'] in CF.ARMS else None)
    r['S3'] = s3
    r['health'] = {k: h.get(k) for k in ('arm', 'add', 'why', 'arms_differ_mols', 'secs_add', 'secs_c', 'secs_total', 'mem_gb', 'cov', 'flat_frac',
                                         'flat_mols', 'multi_mols', 'cov_miss_frac', 'sim_secs', 'sim_ratio', 'pc_window_miss', 'wiring', 'lightgbm')}
    pm.to_parquet(os.path.join(SM, f'per_mol_{lane}.parquet'), index=False)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--lanes', default=','.join(LANES6))
    a = ap.parse_args()
    mk_load()
    os.makedirs(EV, exist_ok=True)
    rep = {}
    B = None
    if not a.dry:
        import lightgbm as lgb
        B = {arm: [lgb.Booster(model_file=os.path.join(MODELS, f'{arm}_s{sd}.txt')) for sd in CF.SEEDS] for arm in CF.ARMS}
        CF.check_boosters(B)
    for lane in a.lanes.split(','):
        rep[lane] = dry_lane(lane) if a.dry else nb_lane(lane, B)
        print('[p125 id]', lane, json.dumps({k: v for k, v in rep[lane].items() if k not in ('cols', 'glice_values', 'S1', 'health')}, ensure_ascii=False, default=str)[:1500], flush=True)
    json.dump(rep, open(os.path.join(EV, 'dry.json' if a.dry else 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    if not a.dry:   # [rules_add5 R10] 合否を読み落とさない (chain の CHAIN_FAILED に載せる)
        ok = {l: bool(v.get('S1_gate') and v.get('S2_pass')) for l, v in rep.items()}
        print('[p125 id] S1_gate and S2_pass', ok, flush=True)
        assert all(ok.values()), ('S1_gate か S2_pass が通らない lane', [l for l, v in ok.items() if not v])


if __name__ == '__main__':
    main()
