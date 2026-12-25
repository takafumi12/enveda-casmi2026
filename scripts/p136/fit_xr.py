"""PROP-136 段 3 S3-4 (§2.6、p136-rule-s3): 137 の交差の器 (scripts/p137/fit_x.py) を包み、C の学習の表と lane の表の e1 の列を
R_m の注入の列 (data/processed/p136/feat_r、S3-3) に替えて NPX@R (割り r1・r2・r3・r4・r6 × 半分 h0・h1) を学び、
守りの相手を R_m の窓 (data/processed/p136/e1_up1_m) にして 137 の保存の NPX+守り (相手 O) と D_EV1^x の paired 差で比べる。
137 の保存物は書かない (P137X_OUT・P137X_EV を p136 の dir に向けてから fit_x を import する。試しの印 TRY が立つので
交差の C の重みは roles の台帳に足さない: 提出に使わない測る版の C で、採点は combine が学んだ np と near を外す)。

  P136XR_VAR=O|R|R-<族> (既定 R)。O = 同じ包みに O の列を通す identity の版 (表が 137 の表と全桁一致、学んだ C が 137 の pred と一致)
  R-<族> (記述の腕、23 人目): R の表のうち族の列だけを O の値に戻す (el は元素 5 列を外して 150 列)。族は FAMS。
         PROP-143 段 0a の族 fzx・fzc・fz2 は data/processed/p143/・evidence p143-s0a/ に書く (fz2 は O の 22 列を足す 177 列)。
         --stage featx が lane の表 data/processed/p136/feat_rx/<族>/ を作り、prep・arm は R と同じ経路でその表を読む。
         --stage score_fam が族の腕 − 137 の NPX+守り と R − 族の腕 (= 族の寄与) を evidence p136-s3/s3_4_fam/<族>.json に
  P136XR_REG=1 (R の NP_full だけ): 提出用の C (S3-5) を roles の台帳に final_train で足す (meta の prop は PROP-136)
  PROP-143 段 1: P143_SEED0=8 P143_TAG=s8 で新しい seed (SEEDS16[8:16]) の腕、P143_TAG=ident0 で既存の seed の学び直し (identity)、
         P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final で提出用の C NP_full@R-fz (16 seed)。prep の表は従来の dir から読み、
         腕は data/processed/p143/fit_xr/<VAR>_<TAG>/・evidence p143-s1/fit_xr/<VAR>_<TAG>/ に書く。族 fzviews (fz 22 列 + views 7 列) も
  --stage prep  : H の学習の行 (p133/fit/train.parquet の kind H = A′ の 85,107 行) と np の行 (p137/fit/np_rows.parquet) の
                  e1 の 126 列 (columns.json の e1__*) を lane の表の同じ行 (molecule_id・key) から差し替える (r3 の 2 列は e1__mass_ppm の写し)。
                  O の版は差し替えた表が元の表と全桁一致を assert。R の版は 155 列の一覧・元素 5 列の分散 > 0・np の行の e1 の列が
                  feat_r の ev1 と一致 を assert → data/processed/p136/fit_xr/<VAR>/{p133/train.parquet, np_rows.parquet}
  --stage arm --arm NAME [--nseed 8] : fit_x.stage_arm (列 = columns.json の 155、元素 5 列は単調制約なし、lane の表 = feat_r)
  --stage ident : O の版の腕の pred.pkl・oof.pkl が 137 の保存物と全桁一致
  --stage score : 主の判定。137 の NPX+守り (相手 O) を同じ器で作り直して s1/res.pkl と全分子一致を確かめ (identity)、
                  NPX@R+守り (相手 R_m、θ は C ごとの規則で選び直す) − 137 の NPX+守り の D_EV1^x。θ の分位が 137 と違えば
                  そろえた変種を併記。層ごとの守りの数・守り 3 つ・分子ごとの表 (遠い帯の CLI の入力)
usage: P136XR_VAR=R PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p136/fit_xr.py --stage ...
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
VAR = os.environ.get('P136XR_VAR', 'R')
FAMS = dict(
    fz=['fz', 'fz_z', 'fz_rank', 'fz_gap', 'fz_norm', 'fz_top', 'fz_softmax', 'fz_grp_ent', 'fz_grp_gap', 'fz_single', 'fz_single_gap',
        'fz_merged', 'fz_merged_gap', 'fp_cos', 'fp_tan', 'fp_ll', 'fp_ll_gap', 'lib_x_fz', 'ap_x_fz', 'fr_x_fz', 'agree_lib', 'agree_ap'],
    views=['model_views__fzABD_gap', 'model_views__fzABD_rank', 'model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z',
           'model_views__rank_spread', 'model_views__rank_worst'],
    fragnet=['fragnet__fn_fc_rank', 'fragnet__fn_gap', 'fragnet__fn_grp_gap', 'fragnet__fn_grp_rank', 'fragnet__fn_pk_rank', 'fragnet__fn_rank',
             'fragnet__fn_raw_gap', 'fragnet__fn_raw_grp_gap', 'fragnet__fn_raw_rank', 'fragnet__fn_raw_vs_lead', 'fragnet__fn_score',
             'fragnet__fn_score_max', 'fragnet__fn_sp_rank', 'fragnet__fn_vs_lead'],
    frag2=['frag2__cov_vs_lead', 'frag2__excl_gain', 'frag2__excl_loss', 'frag2__llr_vs_lead', 'frag2__mix_vs_lead'],
    el=None)
# PROP-143 段 0a (記述の腕): fz の族の中を分ける。fzx = 掛け合わせの 5 列だけ O / fzc = 残り 17 列だけ O /
# fz2 = R の 22 列を残し O の 22 列を別名 e1__fzO_<列> で足す (177 列、単調の制約は R の同じ列と同じ)
_FZX = ['lib_x_fz', 'ap_x_fz', 'fr_x_fz', 'agree_lib', 'agree_ap']
# PROP-143 段 1 (記述の腕 B3): fzviews = fz の 22 列と views の 7 列の両方を O
FAMS.update(fzx=list(_FZX), fzc=[c for c in FAMS['fz'] if c not in _FZX], fz2=list(FAMS['fz']), fzviews=FAMS['fz'] + FAMS['views'])
assert len(FAMS['fzc']) == 17 and set(_FZX) <= set(FAMS['fz']) and len(FAMS['fzviews']) == 29
P143_FAMS = ('fzx', 'fzc', 'fz2', 'fzviews')
assert VAR in ('O', 'R') or (VAR.startswith('R-') and VAR[2:] in FAMS), VAR
FAM = VAR[2:] if VAR.startswith('R-') else None
P143 = FAM in P143_FAMS
REG = os.environ.get('P136XR_REG') == '1'
# PROP-143 段 1: seed の口と出力の分け。P143_SEED0=8 で SEEDS16[8:16] を学ぶ (OOF も同じ 8 本、木の数は seed 7 の早期停止のまま)。
# P143_TAG (s8・ident0・final) を立てると、prep の表は従来の場所 (PREPD) から読み、腕は data/processed/p143/fit_xr/<VAR>_<TAG>/ と
# evidence p143-s1/fit_xr/<VAR>_<TAG>/ に書く (既存の 8 seed の腕・136 の evidence は上書きしない)
SEED0 = int(os.environ.get('P143_SEED0', '0'))
TAG = os.environ.get('P143_TAG', '')
assert SEED0 in (0, 8) and (not SEED0 or TAG), (SEED0, TAG)
assert TAG in ('', 's8', 'ident0', 'final'), TAG
assert (TAG == 'final') == (REG and VAR == 'R-fz'), ('提出用の C NP_full@R-fz は P143_TAG=final と P136XR_REG=1 で', TAG, REG, VAR)
assert TAG != 's8' or SEED0 == 8, TAG
P143S1 = bool(TAG) or FAM == 'fzviews'
PREPD = os.path.join(MAIN, 'processed/p143/fit_xr' if P143 else 'processed/p136/fit_xr', VAR)     # prep の表 (train.parquet・np_rows)
OUTD = os.path.join(MAIN, 'processed/p143/fit_xr', f'{VAR}_{TAG}') if TAG else PREPD
EVB = os.path.join(ROOT, 'experiments/evidence', 'p143-s1' if P143S1 else ('p143-s0a' if P143 else 'p136-s3'))
EVD = os.path.join(EVB, 'fit_xr', f'{VAR}_{TAG}' if TAG else VAR)
os.environ['P137X_OUT'] = OUTD
os.environ['P137X_EV'] = EVD
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137'))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402
import guard as GD  # noqa: E402
import s3_guard_rm as S2  # noqa: E402  (pair_read・guard_rec・partner_top1_correct・set_partner を借りる。fit_x は同じ module)

assert FX.OUT == OUTD and FX.TRY, (FX.OUT, FX.TRY)
assert S2.FX is FX and S2.GD is GD
P137 = os.path.join(MAIN, 'processed/p137/fit')
P133_REAL = os.path.join(MAIN, 'processed/p133/fit')
FEAT_O = os.path.join(MAIN, 'processed/p134/feat')
FEAT_R = os.path.join(MAIN, 'processed/p136/feat_r')
FEAT_V = (os.path.join(MAIN, 'processed/p143/feat_rx' if P143 else 'processed/p136/feat_rx', FAM) if FAM and FAM != 'el'
          else FEAT_R)   # この腕の lane の表
E1W_O = os.path.join(MAIN, 'processed/p134/e1_up1')
E1W_R = os.path.join(MAIN, 'processed/p136/e1_up1_m')
EV137 = os.path.join(ROOT, 'experiments/evidence/p137-s0')
COLS = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/columns.json')))
RULE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/rules_s3.json')))
FIT_RULE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-base/fit_rule.json')))
EL = COLS['element_cols']
E1C = [c for c in COLS['features'] if c.startswith('e1__')]
assert len(COLS['features']) == 155 and len(E1C) == 126 and set(EL) <= set(E1C)
assert COLS['features'][:150] == FIT_RULE['features']
assert [COLS['mono'][f] for f in FIT_RULE['features']] == FIT_RULE['mono'] and all(COLS['mono'][c] == 0 for c in EL)
assert os.path.realpath(GD.E1W) == E1W_O, GD.E1W
X2 = ['e1__fzO_' + c for c in FAMS['fz']] if FAM == 'fz2' else []   # fz2 の足す 22 列 (O の値)
E1C_V = E1C + X2
FEATS_V = list(COLS['features']) + X2
MONO_V = [COLS['mono'][f] for f in COLS['features']] + [COLS['mono']['e1__' + c] for c in FAMS['fz']] * bool(X2)
FX.P133 = os.path.join(PREPD, 'p133')          # build_T・h_x_y・fe_lane の train.parquet・arms.pkl・lanes_ymk.pkl をこの dir から
if SEED0:                                       # SEEDS16[:n] と OOF の SEEDS8 を新しい seed に (stage_arm は module の大域を呼ぶ時に読む)
    _S16 = list(FX.SEEDS16)
    assert _S16 == list(range(7, 158, 10))
    FX.SEEDS16 = _S16[SEED0:] + _S16[:SEED0]
    FX.SEEDS8 = FX.SEEDS16[:8]
    assert FX.SEEDS8 == [87, 97, 107, 117, 127, 137, 147, 157]
if TAG:                                         # build_T は OUT に np_rows.parquet が無いと p137 の O の表に落ちる → prep の表へのリンクを張り assert
    os.makedirs(OUTD, exist_ok=True)
    _np = os.path.join(OUTD, 'np_rows.parquet')
    if not os.path.lexists(_np):
        os.symlink(os.path.realpath(os.path.join(PREPD, 'np_rows.parquet')), _np)
    assert os.path.realpath(_np) == os.path.realpath(os.path.join(PREPD, 'np_rows.parquet')), _np
if VAR != 'O':
    if FAM != 'el':                             # el は元素 5 列を外す = O の 150 列 (FA.feats_mono の既定)
        FX.FA.feats_mono = lambda: (list(FEATS_V), list(MONO_V))
    FX.F4.FEAT = FEAT_V                         # lane_frames (予測する 7 lane) と fe_lane (採点の行: e1 以外の列は O と同じ) が読む
if FAM == 'el':
    assert FX.FA.feats_mono()[0] == FIT_RULE['features'] and not set(EL) & set(FX.FA.feats_mono()[0])
if REG:                                         # 提出用の C (S3-5・PROP-143 段 1): NP_full を final_train で台帳に足す
    assert VAR in ('R', 'R-fz'), VAR
    FX.TRY = False
    _reg0 = FX.R.register_weight
    _meta = (dict(prop='PROP-136', arm='NP_full@R', e1='R_m (feat_r)') if VAR == 'R' else
             dict(prop='PROP-143', arm='NP_full@R-fz', e1='R_m (feat_r)、族 22 列は O (p134/feat、Q_up1)'))

    def _reg(mp, kind, **kw):
        assert kind == 'final_train', kind
        kw['meta'] = dict(kw.get('meta') or {}, fit='scripts/p136/fit_xr.py', **_meta)
        return _reg0(mp, kind, **kw)
    FX.R.register_weight = _reg
SPL, LAY, VARS, TL = FX.SPL, FX.LAY, FX.VARS, FX.TL
T0 = time.time()


def log(*a):
    print(f'[p136 fit_xr {VAR} {time.time()-T0:.0f}s]', *a, flush=True)


def _eq(a, b):
    return np.array_equal(np.nan_to_num(np.asarray(a, float), nan=-7e9), np.nan_to_num(np.asarray(b, float), nan=-7e9))


def _same(a, b):
    if pd.api.types.is_numeric_dtype(b):
        return _eq(a, b)
    return pd.Series(np.asarray(a, object)).equals(pd.Series(np.asarray(b, object)))


def row_index(feat_dir, lane, mids, keys):
    F = pd.read_parquet(os.path.join(feat_dir, f'{lane}.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    kk = list(zip(F.molecule_id, F.key))
    assert len(set(kk)) == len(kk), (lane, '表の (molecule_id, key) が一意でない')
    ix = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_tuples(kk))
    idx = ix.reindex(pd.MultiIndex.from_tuples(list(zip(pd.Series(mids).astype(str), keys)))).values
    assert not np.isnan(idx).any(), (lane, '表に無い学習の行', int(np.isnan(idx).sum()))
    return F, idx.astype(int)


def same_rows(lane):
    """feat_r と O の表の行の並びと e1 以外の列が同じ (予測の並び = 採点の行の並び)"""
    o = pd.read_parquet(os.path.join(FEAT_O, f'{lane}.parquet'))
    r = pd.read_parquet(os.path.join(FEAT_V, f'{lane}.parquet'))
    assert len(o) == len(r) and (o.molecule_id.astype(str).values == r.molecule_id.astype(str).values).all() and (o.key.values == r.key.values).all(), lane
    ne = [c for c in o.columns if not c.startswith('e1__') and c in r.columns]
    bad = [c for c in ne if not o[c].equals(r[c])]
    assert not bad, (lane, 'e1 以外の列が違う', bad)
    miss = [c for c in COLS['features'] if c not in r.columns]
    assert not miss, (lane, 'feat_r に無い列', miss)
    return dict(rows=int(len(r)), non_e1_cols=len(ne))


def swap(T, lane_of, feat_dir, cols):
    T = T.copy()
    for l in sorted(set(lane_of)):
        m = (lane_of == l)
        F, idx = row_index(feat_dir, l, T.molecule_id.values[m], T.key.values[m])
        for c in cols:
            if c not in T.columns:
                T[c] = np.nan
            T.loc[m, c] = F[c].values[idx]
    T['e1__mass_ppm_r3'] = T.e1__mass_ppm.values; T['e1__mass_ppm_rank_r3'] = T.e1__mass_ppm_rank.values
    return T


def stage_prep():
    assert not TAG, ('P143_TAG の腕は従来の prep の表を読む (prep を書き直さない)', TAG)
    os.makedirs(FX.P133, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    rep = dict(prop='PROP-143' if P143 else 'PROP-136', stage=f'fit_xr prep ({VAR})', var=VAR, added=X2)
    TT = pd.read_parquet(os.path.join(P133_REAL, 'train.parquet'))
    TH = TT[TT.kind == 'H'].reset_index(drop=True)
    arms = pickle.load(open(os.path.join(P133_REAL, 'arms.pkl'), 'rb'))
    assert set(arms['A_prime']['qids']) == set(TH.qid), 'A′ の問いと H の行が違う'
    NPR = pd.read_parquet(os.path.join(P137, 'np_rows.parquet'))
    if VAR == 'O':
        cols = [c for c in FIT_RULE['features'] if c.startswith('e1__')]
        T2 = swap(TH, TH.lane.values, FEAT_O, cols)
        N2 = swap(NPR, np.array(['ev1'] * len(NPR)), FEAT_O, cols)
        for c in TH.columns:
            assert _same(T2[c], TH[c]), ('O の差し替えで H の列が変わった', c)
        for c in NPR.columns:
            assert _same(N2[c], NPR[c]), ('O の差し替えで np の列が変わった', c)
        T2, N2 = TH, NPR
        rep['identity_table'] = 'O の列で差し替えた H 85,107 行・np の行が 137 の表と全列全桁一致'
    else:
        rep['same_rows'] = {l: same_rows(l) for l in ['h', 'h_c1'] + list(FX.FA.LANES)}
        T2 = swap(TH, TH.lane.values, FEAT_V, E1C_V)
        N2 = swap(NPR, np.array(['ev1'] * len(NPR)), FEAT_V, E1C_V)
        for c in [c for c in TH.columns if not c.startswith('e1__')]:
            assert _same(T2[c], TH[c]), ('e1 以外の列が変わった', c)
        # 論点 4 の assert (C の学習の入口): 155 列・元素 5 列の分散 > 0・np の行の e1 の列が R_m
        for X_, nm in ((T2, 'H'), (N2, 'np')):
            miss = [c for c in FEATS_V if c not in X_.columns]
            assert not miss, (nm, miss)
            v = {c: float(np.nanvar(X_[c].values.astype(float))) for c in EL}
            assert all(x > 0 for x in v.values()), (nm, '元素 5 列の分散 0', v)
            rep[f'el_var_{nm}'] = v
            z = [c for c in FEATS_V if np.nan_to_num(X_[c].values.astype(float)).std() == 0]
            rep[f'const_cols_{nm}'] = z
        Fr, idx = row_index(FEAT_V, 'ev1', N2.molecule_id.values, N2.key.values)
        assert all(_eq(N2[c], Fr[c].values[idx]) for c in E1C_V), 'np の行の e1 の列が R_m でない'
        ch = {c: float(np.mean(np.nan_to_num(T2[c].values.astype(float)) != np.nan_to_num(TH[c].values.astype(float)))) for c in E1C if c in TH.columns}
        rep['e1_changed_frac_H'] = dict(n_cols_changed=int(sum(v > 0 for v in ch.values())), max=max(ch.values()),
                                        median=float(np.median(list(ch.values()))))
        T2 = T2[list(TH.columns) + EL + X2]
        N2 = N2[list(NPR.columns) + EL + X2]
    T2.to_parquet(os.path.join(FX.P133, 'train.parquet'), index=False)
    N2.to_parquet(os.path.join(OUTD, 'np_rows.parquet'), index=False)
    for f in ('arms.pkl', 'lanes_ymk.pkl'):
        d = os.path.join(FX.P133, f)
        if not os.path.lexists(d):
            os.symlink(os.path.realpath(os.path.join(P133_REAL, f)), d)
    rep.update(n_H_rows=int(len(T2)), n_np_rows=int(len(N2)), n_np_q=int(N2.qid.nunique()),
               train_sha=FX.file_sha(os.path.join(FX.P133, 'train.parquet')), np_rows_sha=FX.file_sha(os.path.join(OUTD, 'np_rows.parquet')))
    json.dump(rep, open(os.path.join(EVD, 'prep.json'), 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('prep', {k: v for k, v in rep.items() if k != 'same_rows'})


def stage_ident():
    """O の版の腕が 137 の保存の腕と全桁一致"""
    assert VAR == 'O'
    rep = {}
    for nm in sorted(os.listdir(os.path.join(OUTD, 'arms'))):
        a = pickle.load(open(os.path.join(OUTD, 'arms', nm, 'pred.pkl'), 'rb'))
        b = pickle.load(open(os.path.join(P137, 'arms', nm, 'pred.pkl'), 'rb'))
        sd = a['seeds']
        assert a['n_trees'] == b['n_trees'], (nm, a['n_trees'], b['n_trees'])
        mx = max(float(np.abs(a['pred'][l][s][k] - b['pred'][l][s][k]).max()) for l in a['pred'] for s in sd for k in (0, 1))
        oa = pickle.load(open(os.path.join(OUTD, 'arms', nm, 'oof.pkl'), 'rb')); ob = pickle.load(open(os.path.join(P137, 'arms', nm, 'oof.pkl'), 'rb'))
        mo = max(float(np.abs(oa['oof'][s][k] - ob['oof'][s][k]).max()) for s in oa['oof'] for k in (0, 1))
        assert mx == 0.0 and mo == 0.0, (nm, mx, mo)
        rep[nm] = dict(seeds=sd, n_trees=a['n_trees'], pred_maxabs=mx, oof_maxabs=mo)
    json.dump(rep, open(os.path.join(EVD, 'ident.json'), 'w'), indent=1, ensure_ascii=False)
    log('ident 通過', rep)


# ---------------------------------------------------------------- 採点
def run_arms(E, ke, arms_dir, TH_fixed=None, align_to=None, prefix='NPX'):
    ss = FX.seal_sets()['near']
    TH = {}; XR = {v: {} for v in VARS + ('aligned',)}; REC = {}
    for r in SPL:
        C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
        n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
        rr = {}
        for h in (0, 1):
            nm = f'{prefix}_{r}_h{h}'
            TH[nm] = TH_fixed[nm] if TH_fixed else FX.theta_of(os.path.join(arms_dir, nm, 'oof.pkl'))
            pr = pickle.load(open(os.path.join(arms_dir, nm, 'pred.pkl'), 'rb'))
            a = FX.agg_arm(nm, TH[nm]['theta_value'], ke, pr=pr)
            q = a if TH[nm]['theta_q50'] == TH[nm]['theta_value'] else FX.agg_arm(nm, TH[nm]['theta_q50'], ke, pr=pr)
            al = a
            if align_to is not None and TH[nm]['theta_sel'] != align_to[nm]['theta_sel']:
                al = FX.agg_arm(nm, TH[nm]['grid'][TL.index(align_to[nm]['theta_sel'])], ke, pr=pr)
            rr[h] = dict(on=a['on'], q50=q['on'], off=a['off'], aligned=al['on'], fire=a['fire'], p0=a['p0'])
        for v in VARS + ('aligned',):
            XR[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        REC[r] = (rr, u0, u1)
    XB = {v: np.mean([XR[v][r] for r in SPL], 0) for v in XR}
    return TH, XR, XB, REC


def guards3(TH, arms_dir, partner):
    G = FX.F4.guard_frame(); g3 = {}
    S2.set_partner(partner)
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        lv = np.mean([FX.agg_arm(nm, TH[nm]['theta_value'], kl, lane=l,
                                 pr=pickle.load(open(os.path.join(arms_dir, nm, 'pred.pkl'), 'rb')))['on'] for nm in TH], 0)
        Gl = G[G.new_lane == l]
        for c in sorted(set(Gl.layer)):
            mm = (Gl.layer == c).values
            g3[f'{l}|{c}'] = (int(mm.sum()), float(lv[mm].mean()))
    return g3


def stage_score():
    assert VAR == 'R'
    PJ = os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')
    assert not os.path.exists(PJ), PJ
    PMD = os.path.join(MAIN, 'processed/p136/s3_4'); os.makedirs(PMD, exist_ok=True)
    AR = os.path.join(OUTD, 'arms')
    names = [f'NPX_{r}_h{h}' for r in SPL for h in (0, 1)]
    for nm in names:
        j = json.load(open(os.path.join(EVD, 'arms', f'{nm}.json')))
        assert len(j['seeds']) >= 8 and os.path.exists(os.path.join(AR, nm, 'oof.pkl')), nm
    # 論点 4 の assert (採点の入口): 予測の lane の表が feat_r・列が 155
    assert FX.F4.FEAT == FEAT_R and FX.FA.feats_mono()[0] == COLS['features']
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    X137 = pickle.load(open(os.path.join(P137, 's1', 'res.pkl'), 'rb'))
    KG = json.load(open(os.path.join(EV137, 'kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    rep = dict(prop='PROP-136', id='p136-s3-4', stage='段 3 S3-4 主 (NPX@R+守り − 137 の NPX+守り、D_EV1^x)', rule='experiments/evidence/p136-rule-s3/rules_s3.json',
               arms=os.path.relpath(AR, MAIN), partner=dict(base=os.path.relpath(E1W_O, MAIN), R=os.path.relpath(E1W_R, MAIN)),
               tau=dict(src='p137-s0/kagg.json の tau.on (NPX − A′ の C の seed の揺れ)', v=TAU), pythonhashseed=os.environ.get('PYTHONHASHSEED'))
    # ---- 1. identity: 137 の NPX+守り (相手 O) を同じ器で作り直す (fe_lane の行は feat_r だが e1 以外の列は O と同じ)
    S2.set_partner(E1W_O)
    TH_O, XR_O, XB_O, REC_O = run_arms(E, ke, os.path.join(P137, 'arms'))
    for nm, t in TH_O.items():
        s = X137['TH'][nm]
        assert t['theta_sel'] == s['theta_sel'] and abs(t['theta_value'] - s['theta_value']) < 1e-12, (nm, t['theta_sel'], s['theta_sel'])
    idn = {v: float(np.abs(XB_O[v] - X137['XB'][v]).max()) for v in VARS}
    assert all(x < 1e-12 for x in idn.values()), idn
    for nm in TH_O:
        assert TH_O[nm]['theta_sel'] == RULE['theta']['partner_sel'][nm]['sel'], nm
    e1ok_O = S2.partner_top1_correct(ke)
    rep['identity'] = dict(npx_XB_maxabs=idn, theta_same=True, note='相手 O・137 の C で s1/res.pkl の XB・TH と全分子一致')
    log('identity 通過', idn)
    # ---- 2. NPX@R (相手 R_m、θ は規則で選び直す)
    S2.set_partner(E1W_R)
    TH_R, XR_R, XB_R, REC_R = run_arms(E, ke, AR, align_to=TH_O)
    e1ok_R = S2.partner_top1_correct(ke)
    # θ = 0 (守りなし) は相手に依らない
    _, _, XB_Rchk, _ = run_arms(E, ke, AR, TH_fixed=TH_R)
    assert np.abs(XB_Rchk['off'] - XB_R['off']).max() < 1e-12
    rep['theta'] = {nm: dict(base=dict(sel=TH_O[nm]['theta_sel'], value=round(TH_O[nm]['theta_value'], 4)),
                             R=dict(sel=TH_R[nm]['theta_sel'], value=round(TH_R[nm]['theta_value'], 4), fb=TH_R[nm]['theta_fallback'],
                                    read_D_H=round(TH_R[nm]['read_D_H'], 5), q50=round(TH_R[nm]['theta_q50'], 4))) for nm in TH_O}
    rep['theta_jumped'] = [nm for nm in TH_O if TH_R[nm]['theta_sel'] != TH_O[nm]['theta_sel']]
    rep['n_trees'] = {nm: json.load(open(os.path.join(EVD, 'arms', f'{nm}.json')))['n_trees'] for nm in names}
    rep['n_trees_base'] = {nm: json.load(open(os.path.join(EV137, 'arms', f'{nm}.json')))['n_trees'] for nm in names}
    log('θ', {nm: (TH_O[nm]['theta_sel'], TH_R[nm]['theta_sel']) for nm in TH_O})
    # ---- 3. 主
    rd = {}
    for v in ('on', 'q50', 'aligned', 'off'):
        a_v = 'on' if v == 'aligned' else v
        rd[v] = S2.pair_read(E, XB_R[v], XB_O[a_v], cells, lay, XR_R[v], XR_O[a_v], TAU)
        log('主', v, {c: (rd[v][c]['pt'], rd[v][c]['lo'], rd[v][c]['hi']) for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')})
    rep['main'] = rd['on']; rep['q50'] = rd['q50']; rep['aligned'] = rd['aligned']; rep['off'] = rd['off']
    pt, lo, hi = rd['on']['D_EV1x']['pt'], rd['on']['D_EV1x']['lo'], rd['on']['D_EV1x']['hi']
    rep['verdict_D_EV1x'] = 'positive' if lo > 0 and pt >= 0.0022 else ('rejected' if hi < 0 else 'tie')
    rep['gate4'] = dict(D_EV1x_hi=hi, stop=bool(hi < 0), rule='D_EV1^x の差の hi_s の上端 < 0 で止める (§3.1 の (4))')
    rep['levels'] = dict(R=FX.lvx(XB_R['on'], {c: lay == c for c in LAY}), base=FX.lvx(XB_O['on'], {c: lay == c for c in LAY}))
    # ---- 4. 守りの数 (C 10 本の平均)
    rep['guard_counts'] = dict(base_NPX_O=S2.guard_rec(REC_O, lay, e1ok_O), NPX_R_Rm=S2.guard_rec(REC_R, lay, e1ok_R),
                               partner_top1_ok=dict(O={c: int((e1ok_O & (lay == c)).sum()) for c in LAY}, R_m={c: int((e1ok_R & (lay == c)).sum()) for c in LAY}),
                               note='overwrite = C の 1 位が正解 ∧ 発火、rescue = C の 1 位が誤り ∧ 発火 ∧ 相手の 1 位が正解')
    # ---- 5. 守り 3 つ (記述)
    gO = guards3(TH_O, os.path.join(P137, 'arms'), E1W_O); gR = guards3(TH_R, AR, E1W_R)
    rep['guards3'] = {k: dict(n=gO[k][0], base=round(gO[k][1], 5), R=round(gR[k][1], 5), d=round(gR[k][1] - gO[k][1], 5)) for k in gO}
    log('守り 3 つ', {k: v['d'] for k, v in rep['guards3'].items()})
    # ---- 分子ごとの表 (git 外) と json
    pm = E[['molecule_id', 'layer', 'source']].copy()
    pm['base'] = XB_O['on']; pm['R'] = XB_R['on']; pm['R_aligned'] = XB_R['aligned']; pm['base_off'] = XB_O['off']; pm['R_off'] = XB_R['off']
    pm.to_parquet(os.path.join(PMD, 'ev1_s3_4.parquet'), index=False)
    rep['per_mol'] = os.path.relpath(os.path.join(PMD, 'ev1_s3_4.parquet'), MAIN)
    rep['secs'] = round(time.time() - T0, 1)
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('書いた', PJ, 'D_EV1x', rd['on']['D_EV1x'], rep['verdict_D_EV1x'])


def stage_featx():
    """R の lane の表のうち族の列だけ O の値に戻した表 (行の並びと e1 以外の列は O・R と同じを assert)"""
    assert FAM and FAM != 'el'
    cols = ['e1__' + c for c in FAMS[FAM]]
    assert set(cols) <= set(E1C), [c for c in cols if c not in E1C]
    os.makedirs(FEAT_V, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    rep = dict(prop='PROP-143' if P143 else 'PROP-136', stage=f'記述 featx ({VAR})', cols=cols, added=X2, lanes={})
    for l in ['h', 'h_c1'] + list(FX.FA.LANES):
        o = pd.read_parquet(os.path.join(FEAT_O, f'{l}.parquet'))
        r = pd.read_parquet(os.path.join(FEAT_R, f'{l}.parquet'))
        assert len(o) == len(r) and (o.molecule_id.astype(str).values == r.molecule_id.astype(str).values).all() and (o.key.values == r.key.values).all(), l
        fr = {c: float(np.mean(np.nan_to_num(o[c].values.astype(float), nan=-9) != np.nan_to_num(r[c].values.astype(float), nan=-9))) for c in cols}
        if X2:                                   # fz2: R の 22 列は残し、O の 22 列を別名で足す
            assert not set(X2) & set(r.columns)
            for c, x in zip(cols, X2):
                r[x] = o[c].values
        else:
            for c in cols:
                r[c] = o[c].values
        r.to_parquet(os.path.join(FEAT_V, f'{l}.parquet'), index=False)
        rep['lanes'][l] = dict(rows=int(len(r)), changed_frac_mean=round(float(np.mean(list(fr.values()))), 4))
    assert rep['lanes']['ev1']['changed_frac_mean'] > 0, ('族の列が O と R で同じ', FAM)
    json.dump(rep, open(os.path.join(EVD, 'featx.json'), 'w'), indent=1, ensure_ascii=False)
    log('featx', rep['lanes'])


def stage_score_fam():
    """族の腕の記述: (a) 族の腕 − 137 の NPX+守り (b) R − 族の腕 = その族を R にした寄与。守りの相手はどれも主と同じ (O の腕は O、R と族の腕は R_m)"""
    assert FAM
    PD = os.path.join(EVB, 's3_4_fam'); os.makedirs(PD, exist_ok=True)
    PJ = os.path.join(PD, f'{FAM}.json')
    AV = os.path.join(OUTD, 'arms'); AR = os.path.join(MAIN, 'processed/p136/fit_xr/R/arms')
    if os.environ.get('P136XR_DRY') == '1':      # 器の確かめ: 族の腕に R の腕を当てる (R − 族の腕 = 0 になるはず)、evidence は書かない
        AV, PJ = AR, os.path.join(MAIN, 'processed/p136/fit_xr', f'dry_{FAM}.json')
    names = [f'NPX_{r}_h{h}' for r in SPL for h in (0, 1)]
    for nm in names:
        assert os.path.exists(os.path.join(AV, nm, 'oof.pkl')) and os.path.exists(os.path.join(AR, nm, 'oof.pkl')), nm
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    X137 = pickle.load(open(os.path.join(P137, 's1', 'res.pkl'), 'rb'))
    KG = json.load(open(os.path.join(EV137, 'kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    S2.set_partner(E1W_O)
    TH_O, XR_O, XB_O, _ = run_arms(E, ke, os.path.join(P137, 'arms'))
    assert all(np.abs(XB_O[v] - X137['XB'][v]).max() < 1e-12 for v in VARS), 'identity (137 の NPX+守り) が崩れた'
    S2.set_partner(E1W_R)
    TH_V, XR_V, XB_V, _ = run_arms(E, ke, AV)
    TH_R, XR_R, XB_R, _ = run_arms(E, ke, AR)
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    assert abs(S2.pair_read(E, XB_R['on'], XB_O['on'], cells, lay, XR_R['on'], XR_O['on'], TAU)['D_EV1x']['pt'] - S34['main']['D_EV1x']['pt']) < 1e-4, 'R の腕の主が s3_4.json と違う'
    rep = dict(prop='PROP-143' if P143 else 'PROP-136', id=('p143-s1' if P143S1 else 'p143-s0a') if P143 else 'p136-s3-4-fam', fam=FAM, added=X2, cols=FAMS[FAM] if FAMS[FAM] else 'e1__el_* を外す (150 列)',
               note='記述の腕。(a) vs_base = 族の腕 − 137 の NPX+守り、(b) R_minus_v = NPX@R − 族の腕 (その族を R の値にした寄与、正 = R の族が得)',
               theta={nm: (TH_V[nm]['theta_sel'], TH_R[nm]['theta_sel']) for nm in names})
    C7 = ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')
    for v in ('on', 'off'):
        a = S2.pair_read(E, XB_V[v], XB_O[v], cells, lay, XR_V[v], XR_O[v], TAU)
        b = S2.pair_read(E, XB_R[v], XB_V[v], cells, lay, XR_R[v], XR_V[v], TAU)
        rep[f'vs_base_{v}'] = {c: a[c] for c in C7}
        rep[f'R_minus_v_{v}'] = {c: b[c] for c in C7}
        log(FAM, v, 'vs_base', {c: (a[c]['pt'], a[c]['lo'], a[c]['hi']) for c in ('C2a', 'D_EV1x')},
            'R−v', {c: (b[c]['pt'], b[c]['lo'], b[c]['hi']) for c in ('C2a', 'D_EV1x')})
    if os.environ.get('P136XR_DRY') != '1':
        rep['n_trees'] = {nm: json.load(open(os.path.join(EVD, 'arms', f'{nm}.json')))['n_trees'] for nm in names}
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('書いた', PJ)


def stage_final_theta():
    """S3-5: 提出用の C (NP_full@R、16 seed・final_train) の θ を H の OOF の gap の格子から規則で選ぶ (守りの相手 = R_m)。137 の NP_full の θ と並べる"""
    assert VAR == 'R' or TAG == 'final', (VAR, TAG)
    AD = os.path.join(OUTD, 'arms', 'NP_full')
    j = json.load(open(os.path.join(EVD, 'arms', 'NP_full.json')))
    assert len(j['seeds']) == 16 and os.path.exists(os.path.join(AD, 'oof.pkl')), 'NP_full@R が先'
    for fn in j['models']:
        assert FX.R.weight_kind(os.path.join(AD, 'models', fn))[0] == 'final_train', fn
    S2.set_partner(E1W_R)
    th = FX.theta_of(os.path.join(AD, 'oof.pkl'))
    S2.set_partner(E1W_O)
    th_o = FX.theta_of(os.path.join(AD, 'oof.pkl'))
    S137 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s2/s2.json')))['theta']['NP_full']
    rep = dict(prop='PROP-136', id='p136-s3-5', stage='段 3 S3-5 提出用の C δ_R(NPf) の θ', arm='NP_full@R',
               n_trees=j['n_trees'], n_trees_by_fold=j['n_trees_by_fold'], seeds=j['seeds'], models=j['models'],
               theta_Rm=th, theta_if_partner_O=dict(sel=th_o['theta_sel'], value=th_o['theta_rule_value']),
               theta_137_NP_full=dict(sel=S137['theta_sel'], value=S137['theta_value']),
               note='NB では守りの相手が R_s (全 train の engine 1)。θ は測る版の相手 R_m の H の OOF で選ぶ (137 の NP_full と同じ規則)')
    if TAG == 'final':                          # PROP-143 段 1: NP_full@R-fz の θ (同じ規則)。δ_R の NP_full@R の θ を並べる
        S35 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_5.json')))
        rep.update(prop='PROP-143', id='p143-s1', stage='段 1 提出用の C NP_full@R-fz の θ', arm='NP_full@R-fz',
                   theta_p136_NP_full_R=dict(sel=S35['theta_Rm']['theta_sel'], value=S35['theta_Rm']['theta_value']))
        pj = os.path.join(EVB, 'final_theta.json')
        assert not os.path.exists(pj), pj
    else:
        pj = os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_5.json')
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('θ', th['theta_sel'], th['theta_rule_value'], 'fb', th.get('theta_fallback'), '137', S137['theta_sel'], S137['theta_value'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prep', 'arm', 'ident', 'score', 'featx', 'score_fam', 'final_theta'])
    ap.add_argument('--arm')
    ap.add_argument('--nseed', type=int, default=8)
    ap.add_argument('--no-oof', action='store_true')
    a = ap.parse_args()
    if a.stage == 'featx':
        stage_featx()
    elif a.stage == 'final_theta':
        stage_final_theta()
    elif a.stage == 'score_fam':
        stage_score_fam()
    elif a.stage == 'prep':
        stage_prep()
    elif a.stage == 'arm':
        assert os.path.exists(os.path.join(FX.P133, 'train.parquet')), 'prep が先'
        assert a.arm != 'NP_full' or VAR == 'R' or TAG == 'final', 'NP_full は R と R-fz の final だけ (提出用の C、S3-5・PROP-143 段 1)'
        FX.stage_arm(a.arm, a.nseed, not a.no_oof)
    elif a.stage == 'ident':
        stage_ident()
    else:
        stage_score()
