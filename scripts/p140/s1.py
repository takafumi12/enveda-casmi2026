"""PROP-140 段 1 (.venv、CPU): 腕 F = NPX の器 (scripts/p137/fit_x.py) のまま、C の fz・fz_z・fz_gap・rank_fz の 4 列だけを Q_ps up1 の z で
作り直して学び直し、凍結した規則 (experiments/evidence/p140-rule-s1/rule_s1.json、sha を照合) で base = NPX+守り (p137-s1) と比べる。

  --stage tables : p140/feat117_s1/{h,ev1,hc1,g} (p117_feat --up1 --alt-z の共通の表と alt_<alt>/、9 lane) を p117_score.load_lane に通し (fz_z・fz_gap・
                   rank_fz の cap はその式)、p134/feat/<lane> の行 (A の集合、固定) に (molecule_id, key) で 4 列を写す
                   → data/processed/p140/s1/feat_<alt>/<lane>.parquet。NPX の学習の表にも写す: p133/fit/train.parquet の H の行
                   (= p134/feat の h・h_c1) → p140/s1/p133_<alt>/train.parquet (arms.pkl・lanes_ymk.pkl は main の実体への symlink)、
                   np の行 (p137/fit/np_rows.parquet = p134/feat/ev1 の np) → p140/s1/fit_<alt>/np_rows.parquet
                   identity (assert): (a) 共通の表 (今の z) で 9 lane とも p134/feat の 4 列を再現 (b) 腕 idu1 (Q_up1 の z を別の z の口で通す)
                   も同じく再現 (c) train.parquet の H の行・np_rows の 4 列が p134/feat の写しと一致 (NPX の表の fz の由来の確かめ)
                   alt: idu1 (identity)・qps (Q_ps up1 の 2 seed 平均 = 腕 F)・qps7・qps17 (τ_Q、1 seed の z)
  --stage arm --alt A --arm NAME : fit_x.stage_arm を p140 の dir へ向けて 1 本 (木の数・OOF・8 seed、器は替えない)。
                   idu1 は台帳に足さない (fit_x.TRY)。それ以外の交差の C は register_weight(cross_only)
  --stage idcheck : idu1 の NPX_r1_h0 が p137 の NPX_r1_h0 (先頭 8 seed) と木の数・OOF・7 lane の確率と raw で一致 (器の identity)
  --stage judge  : 主 = D_EV1^x の paired 差 (F+守り − base+守り)、s = sqrt(SE_boot² + τ_C² + τ_Q² + SD_split²/5)、規則の verdict。
                   記述 (rule_s1 の describe) → experiments/evidence/p140-s1/judge.json、分子ごと data/processed/p140/s1/ev1_s1.parquet
  --stage arm --alt b5base|b5F : 考察レビュー 1 巡目 B5 の記述の腕。idu1 (= NPX の表) / qps (= 腕 F の表) の表のまま、C の列から engine 1 の
                   指紋の族 22 列 (FAMS_FZ = main の scripts/p136/fit_xr.py の FAMS['fz']、e1__ を付けて) を抜いて学ぶ (128 列、単調の制約は残りの列のまま)。
                   e1__fz* は engine 1 の FP bank = Q_up1 の 4 本の点 (p134/hfeat.py --parts up1、上段の 4 列と同じ ckpt)
  --stage b5     : D− = F− − B− (守りつき D_EV1^x)・I = D− − (F − base)・B− − base・F− − F、層・守りなし・上書き。
                   併記: レビュアの数え 2 つ (EV1 の fz と e1__fz の Spearman、C2a の遠い帯の GLACIER の点の無い分子の FP 単独と C の差)
                   → experiments/evidence/p140-s1/b5.json、分子ごと data/processed/p140/s1/ev1_b5.parquet (判定は替えない)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/s1.py --stage ...
"""
import argparse, hashlib, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p137')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SRC = os.path.join(PR, 'p140/feat117_s1')      # p117_feat の走行ごとの dir (meta.json が重ならないように): h/・ev1/・hc1/・g/ (守り 6)
SRC_OF = dict(h='h', ev1='ev1', h_c1='hc1', mm2a_0='g', mm2a_1='g', mm2a_2='g', mb32='g', e180_400='g', e180_rest1172='g')
S1 = os.path.join(PR, 'p140/s1')
EVD = os.path.join(ROOT, 'experiments/evidence/p140-s1')
FEAT134 = os.path.join(PR, 'p134/feat')
P133 = os.path.join(PR, 'p133/fit')
P137 = os.path.join(PR, 'p137/fit')
LANES9 = ['h', 'h_c1', 'ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
ALTS = ['idu1', 'qps', 'qps7', 'qps17', 'b5base', 'b5F', 'b6base', 'b6F']
B5_TAB = dict(b5base='idu1', b5F='qps', b6base='idu1', b6F='qps')          # B5・B6 の腕 → 表の alt
FAMS_FZ = ['fz', 'fz_z', 'fz_rank', 'fz_gap', 'fz_norm', 'fz_top', 'fz_softmax', 'fz_grp_ent', 'fz_grp_gap', 'fz_single', 'fz_single_gap',
           'fz_merged', 'fz_merged_gap', 'fp_cos', 'fp_tan', 'fp_ll', 'fp_ll_gap', 'lib_x_fz', 'ap_x_fz', 'fr_x_fz', 'agree_lib', 'agree_ap']
DROP_B5 = ['e1__' + c for c in FAMS_FZ]
VIEWS7 = ['e1__model_views__' + c for c in ('fzABD_gap', 'fzABD_rank', 'fzD_gap', 'fzD_rank', 'fzD_z', 'rank_spread', 'rank_worst')]
DROP_B6 = DROP_B5 + VIEWS7                        # 考察レビュー 2 巡目 B6 (b): 族 22 + views 7 = Q_up1 由来の列 (上段 4 列と A の 3 列は残す)
DROP_OF = dict(b5base=DROP_B5, b5F=DROP_B5, b6base=DROP_B6, b6F=DROP_B6)
COLS4 = ['fz', 'fz_z', 'fz_gap', 'rank_fz']
RULE_P = os.path.join(ROOT, 'experiments/evidence/p140-rule-s1/rule_s1.json')
RULE_SHA = '31e9e7c84a47b69f4f5c404c8f69b4e71196f0f7308444e8c6e4eb47b34d9b9e'
TIE = 0.0022
T0 = time.time()


def log(*a):
    print(f'[p140 s1 {time.time() - T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- tables
def stage_tables():
    import p117_score as S
    te = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    S._LAY['ev1'] = S.lay_from_test(te)
    rp = S.R0PM(); s_ = rp[rp.lane.isin(['rest_0', 'rest_1', 'rest_2'])]
    assert s_.molecule_id.is_unique and len(s_) == 1172
    S._LAY['e180_rest1172'] = dict(zip(s_.molecule_id, s_.lay))      # scripts/p134/hprime.prefill_lay と同じ
    rep = dict(lanes={})

    def load(lane, alt):
        src = os.path.join(SRC, SRC_OF[lane]); d = src if alt is None else os.path.join(src, f'alt_{alt}')

        def fpath(l_, ext):
            return os.path.join(d, f'{l_}.{ext}') if ext == 'parquet' else os.path.join(src, f'{l_}.{ext}')
        S.fpath = fpath
        T, _ = S.load_lane(lane)
        T['molecule_id'] = T.molecule_id.astype(str); T['key'] = T.key.astype(str)
        assert not T.duplicated(['molecule_id', 'key']).any(), (lane, d, '(molecule_id, key) が重複')
        return T[['molecule_id', 'key'] + COLS4]

    def put(B, Tn, lane, what):
        J = B[['molecule_id', 'key']].merge(Tn, on=['molecule_id', 'key'], how='left', validate='one_to_one')
        miss = int(J.fz.isna().sum())
        assert miss == 0, (lane, what, 'p134/feat の行が表に無い', miss)
        return J

    def maxdif(J, B):
        return {c: float(np.nanmax(np.abs(J[c].values.astype(np.float64) - B[c].values.astype(np.float64)))) for c in COLS4}

    for alt in ALTS:
        os.makedirs(os.path.join(S1, f'feat_{alt}'), exist_ok=True)
    for lane in LANES9:
        B = pd.read_parquet(os.path.join(FEAT134, f'{lane}.parquet'))
        B['molecule_id'] = B.molecule_id.astype(str); B['key'] = B.key.astype(str)
        assert not B.duplicated(['molecule_id', 'key']).any(), lane
        r = dict(rows=len(B), mols=int(B.molecule_id.nunique()))
        dif = maxdif(put(B, load(lane, None), lane, 'common'), B)                       # (a)
        log(lane, 'identity (a)', dif)
        assert all(v <= 1e-5 for v in dif.values()), (lane, 'identity (a) 不成立', dif)
        r['identity_a'] = dif
        for alt in ALTS:
            J = put(B, load(lane, alt), lane, alt)
            A = B.copy()
            for c in COLS4:
                A[c] = J[c].values.astype(B[c].dtype)
            if alt == 'idu1':                                                         # (b)
                d = maxdif(A, B)
                log(lane, 'identity (b) idu1', d)
                assert all(v <= 1e-5 for v in d.values()), (lane, 'identity (b) 不成立', d)
                r['identity_b'] = d
            else:
                assert (A.fz != B.fz).mean() > 0.5, (lane, alt, 'fz がほとんど替わらない (配線)')
                y = A.y.astype(bool)
                r[alt] = dict(corr_fz=float(np.corrcoef(A.fz, B.fz)[0, 1]),
                              truth_rank_fz_median=float(A.rank_fz[y].median()) if y.any() else None,
                              truth_rank_fz_median_now=float(B.rank_fz[y].median()) if y.any() else None)
            A.to_parquet(os.path.join(S1, f'feat_{alt}', f'{lane}.parquet'), index=False)
        log(lane, {k: v for k, v in r.items() if k.startswith('q')})
        rep['lanes'][lane] = r
    # ---- NPX の学習の表 (H の行) と np の行
    TT = pd.read_parquet(os.path.join(P133, 'train.parquet'))
    NPR = pd.read_parquet(os.path.join(P137, 'np_rows.parquet'))
    hm = (TT.kind == 'H').values
    assert set(TT.lane[hm]) == {'h', 'h_c1'}, set(TT.lane[hm])
    rep['train'] = dict(rows=int(len(TT)), h_rows=int(hm.sum()), other_rows=int((~hm).sum()),
                        other_note='H でない行 (hx) は NPX の腕 (A′ の 1,137 問い = H だけ) で使わない → 4 列は今のまま')
    rep['np_rows'] = dict(rows=int(len(NPR)), mols=int(NPR.molecule_id.nunique()))

    def map4(D, lane_col, dirp):
        """D の行 (lane, molecule_id, key) に dirp/<lane>.parquet の 4 列を写した表"""
        out = {c: np.full(len(D), np.nan) for c in COLS4}
        for ln in sorted(set(lane_col)):
            ix = np.where(lane_col == ln)[0]
            F = pd.read_parquet(os.path.join(dirp, f'{ln}.parquet'), columns=['molecule_id', 'key'] + COLS4)
            F['molecule_id'] = F.molecule_id.astype(str); F['key'] = F.key.astype(str)
            J = D.iloc[ix][['molecule_id', 'key']].astype(str).merge(F, on=['molecule_id', 'key'], how='left', validate='many_to_one')
            assert J.fz.notna().all(), (ln, dirp, '学習の行が lane の表に無い', int(J.fz.isna().sum()))
            for c in COLS4:
                out[c][ix] = J[c].values
        return out

    TH_ = TT[hm].reset_index(drop=True)
    NP_ = NPR.reset_index(drop=True)
    npl = np.array(['ev1'] * len(NP_))
    for nm, D, lc in (('train', TH_, TH_.lane.values), ('np_rows', NP_, npl)):            # (c)
        o = map4(D, lc, FEAT134)
        d = {c: float(np.nanmax(np.abs(o[c] - D[c].values.astype(np.float64)))) for c in COLS4}
        log(nm, 'identity (c)', d)
        assert all(v <= 1e-5 for v in d.values()), (nm, 'identity (c) 不成立: NPX の表の 4 列が p134/feat の写しでない', d)
        rep[nm]['identity_c'] = d
    for alt in ALTS:
        fd = os.path.join(S1, f'feat_{alt}')
        pd_ = os.path.join(S1, f'p133_{alt}'); od = os.path.join(S1, f'fit_{alt}')
        os.makedirs(pd_, exist_ok=True); os.makedirs(od, exist_ok=True)
        T2 = TT.copy()
        o = map4(TH_, TH_.lane.values, fd)
        for c in COLS4:
            v = T2[c].values.copy(); v[hm] = o[c]; T2[c] = v.astype(TT[c].dtype)
        T2.to_parquet(os.path.join(pd_, 'train.parquet'), index=False)
        for f in ('arms.pkl', 'lanes_ymk.pkl'):
            lp = os.path.join(pd_, f)
            if os.path.lexists(lp):
                os.remove(lp)
            os.symlink(os.path.realpath(os.path.join(P133, f)), lp)
        N2 = NPR.copy()
        o = map4(NP_, npl, fd)
        for c in COLS4:
            N2[c] = o[c].astype(NPR[c].dtype)
        N2.to_parquet(os.path.join(od, 'np_rows.parquet'), index=False)
        ch = dict(train_fz_changed=float((T2.fz.values[hm] != TT.fz.values[hm]).mean()), np_fz_changed=float((N2.fz != NPR.fz).mean()))
        if alt != 'idu1':
            assert ch['train_fz_changed'] > 0.5 and ch['np_fz_changed'] > 0.5, (alt, ch)
        else:
            assert ch['train_fz_changed'] == 0 and ch['np_fz_changed'] == 0, (alt, ch)
        rep.setdefault('alt', {})[alt] = ch
        log(alt, '学習の表', ch)
    os.makedirs(EVD, exist_ok=True)
    json.dump(rep, open(os.path.join(EVD, 'tables.json'), 'w'), indent=1, ensure_ascii=False)
    log('tables 済み')


# ---------------------------------------------------------------- arm
def setup(alt):
    """fit_x の dir を腕 alt の表へ向ける (module の global を束縛し直す、関数は呼ぶ時に引く)"""
    import fit_x as FX
    assert alt in ALTS, alt
    tab = B5_TAB.get(alt, alt)
    FX.OUT = os.path.join(S1, f'fit_{alt}')
    FX.EV = os.path.join(EVD, f'fit_{alt}')
    FX.P133 = os.path.join(S1, f'p133_{tab}')
    FX.F4.FEAT = os.path.join(S1, f'feat_{tab}')
    FX.TRY = alt == 'idu1'           # identity の写しは台帳に足さない (sha は p137 の NPX と同じはず)
    FX._FE.clear(); FX._HX.clear()
    FA = FX.FA
    if not hasattr(FA, '_feats_mono0'):
        FA._feats_mono0 = FA.feats_mono
    if alt in B5_TAB:
        f0, m0 = FA._feats_mono0()
        drop = DROP_OF[alt]
        assert len(f0) == 150 and set(drop) <= set(f0), ('抜く列が C の 150 列に無い', alt, sorted(set(drop) - set(f0)))
        keep = [i for i, c in enumerate(f0) if c not in drop]
        fk, mk_ = [f0[i] for i in keep], [m0[i] for i in keep]
        assert len(fk) == 150 - len(drop) and len(drop) in (22, 29), (alt, len(fk))
        FA.feats_mono = lambda: (list(fk), list(mk_))
        npr = os.path.join(FX.OUT, 'np_rows.parquet')
        if not os.path.exists(npr):
            os.makedirs(FX.OUT, exist_ok=True)
            os.symlink(os.path.realpath(os.path.join(S1, f'fit_{tab}', 'np_rows.parquet')), npr)
    else:
        FA.feats_mono = FA._feats_mono0
    assert os.path.exists(os.path.join(FX.OUT, 'np_rows.parquet')) and os.path.exists(os.path.join(FX.P133, 'train.parquet'))
    return FX


def stage_arm(alt, name, nseed):
    FX = setup(alt)
    if os.path.exists(os.path.join(FX.OUT, 'arms', name, 'pred.pkl')):
        log(alt, name, '済み'); return
    FX.stage_arm(name, nseed, True)


def stage_idcheck():
    FX = setup('idu1')
    nm = 'NPX_r1_h0'
    a = pickle.load(open(os.path.join(FX.OUT, 'arms', nm, 'pred.pkl'), 'rb'))
    b = pickle.load(open(os.path.join(P137, 'arms', nm, 'pred.pkl'), 'rb'))
    rep = dict(n_trees=(a['n_trees'], b['n_trees']), seeds=a['seeds'])
    assert a['n_trees'] == b['n_trees'], rep
    d = 0.0
    for l in a['pred']:
        for sd in a['seeds']:
            for i in (0, 1):
                d = max(d, float(np.max(np.abs(a['pred'][l][sd][i] - b['pred'][l][sd][i]))))
    oa = pickle.load(open(os.path.join(FX.OUT, 'arms', nm, 'oof.pkl'), 'rb'))
    ob = pickle.load(open(os.path.join(P137, 'arms', nm, 'oof.pkl'), 'rb'))
    assert (oa['qid'] == ob['qid']).all() and (oa['key'] == ob['key']).all()
    do = max(float(np.max(np.abs(oa['oof'][sd][i] - ob['oof'][sd][i]))) for sd in oa['oof'] for i in (0, 1))
    rep.update(pred_maxabs=d, oof_maxabs=do)
    log('idcheck', rep)
    os.makedirs(EVD, exist_ok=True)
    json.dump(rep, open(os.path.join(EVD, 'idcheck.json'), 'w'), indent=1)
    assert d < 1e-9 and do < 1e-9, ('idu1 の NPX_r1_h0 が p137 と違う (器の向け替えの誤り)', rep)


# ---------------------------------------------------------------- 腕の集計 (judge・b5)
def arm_runner(FX, E, ke, lay, ss, X0):
    """judge・b5 で共通の腕の集計 (s1 の judge の中の関数を外に出しただけ、中身は同じ)"""
    from casmi import roles as R
    LAY = ('C1', 'C2a', 'C2b')

    def run_arm(alt, splits, base=False):
        """splits の 10 本 (または r1 の 2 本) の C: 8 seed 平均の RR (on・off) と seed ごとの RR (on)、守りの記録"""
        if base:
            setup('qps')                                  # 採点の表 (fe_lane) は 4 列を使わないので腕に依らない
            od = P137; TH = X0['TH']
        else:
            setup(alt); od = FX.OUT; TH = {}
        XR = {v: {} for v in ('on', 'off')}; XS = {i: {} for i in range(8)}; GREC = {}; USE = {}; PRD = {}
        for r in splits:
            C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
            n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
            rr, rs = {}, {i: {} for i in range(8)}
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                if not base:
                    TH[nm] = FX.theta_of(os.path.join(od, 'arms', nm, 'oof.pkl'))
                    Cx = C0 if h == 0 else C1_; nn = n0 if h == 0 else n1
                    use = ~np.isin(E.key.values, list(Cx.train_np | set(nn)))
                    js = json.load(open(os.path.join(FX.EV, 'arms', f'{nm}.json')))
                    for fn in list(js['models'])[:8]:
                        R.assert_scorable(os.path.join(od, 'arms', nm, 'models', fn), set(E.key.values[use]), learned=Cx.train_np,
                                          near=set(nn), where=f'p140 s1 {alt} {nm}')
                pr = pickle.load(open(os.path.join(od, 'arms', nm, 'pred.pkl'), 'rb')); PRD[nm] = pr
                sd = pr['seeds'][:8]
                P_ = np.vstack([pr['pred']['ev1'][x][0] for x in sd]); R_ = np.vstack([pr['pred']['ev1'][x][1] for x in sd])
                th = TH[nm]['theta_value']
                on, off, fire, p0 = FX.rr_agg(P_.mean(0), R_.mean(0), th, ke)
                rr[h] = dict(on=on, off=off, fire=fire, p0=p0, n_trees=pr['n_trees'])
                for i in range(8):
                    rs[i][h] = FX.rr_agg(P_[i], R_[i], th, ke)[0]
                log(alt, nm, 'θ', round(th, 4), TH[nm].get('theta_sel'))
            for v in ('on', 'off'):
                XR[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
            USE[r] = (u0, u1)
            for i in range(8):
                XS[i][r], _, _ = FX.combine(E, rs[i][0], rs[i][1], C0, C1_, n0, n1)
            for h, u in ((0, u0), (1, u1)):
                a = rr[h]
                GREC[f'NPX_{r}_h{h}'] = dict(fire_rate={c: float(a['fire'][(lay == c) & u].mean()) for c in LAY},
                                             overwrite={c: int(((a['p0'] == 1) & a['fire'] & u)[lay == c].sum()) for c in LAY},
                                             n_scored=int(u.sum()), n_trees=a['n_trees'])
        XB = {v: np.mean([XR[v][r] for r in splits], 0) for v in ('on', 'off')}
        XSB = np.vstack([np.mean([XS[i][r] for r in splits], 0) for i in range(8)])
        return dict(XR=XR, XB=XB, XS=XSB, GREC=GREC, TH=TH, PRD=PRD)

    return run_arm


# ---------------------------------------------------------------- judge
def stage_judge():
    import lightgbm as lgb  # noqa: F401
    from casmi import roles as R
    assert hashlib.sha256(open(RULE_P, 'rb').read()).hexdigest() == RULE_SHA, 'rule_s1.json が凍結の後に変わった'
    pj = os.path.join(EVD, 'judge.json'); assert not os.path.exists(pj), ('判定済み', pj)
    import fit_x as FX
    F4, FA = FX.F4, FX.FA
    LAY, SPL, W = ('C1', 'C2a', 'C2b'), FX.SPL, F4.W
    E, ke, mk = FX.frame(); lay = E.layer.values
    nl = {c: int((lay == c).sum()) for c in LAY}
    cells = FX.s1_cells(E, mk)
    X0 = pickle.load(open(os.path.join(P137, 's1/res.pkl'), 'rb'))
    assert list(X0['E'].molecule_id) == ke
    ss = FX.seal_sets()['near']

    def dev1(d, m=None):
        m = np.ones(len(d), bool) if m is None else m
        return float(sum(W[c] * d[(lay == c) & m].sum() / nl[c] for c in LAY))

    run_arm = arm_runner(FX, E, ke, lay, ss, X0)

    Bs = run_arm('base', SPL, base=True)
    d0 = max(float(np.max(np.abs(Bs['XB'][v] - X0['XB'][v]))) for v in ('on', 'off'))
    assert d0 < 1e-12, ('NPX+守りの作り直しが p137-s1 と違う', d0)
    Fq = run_arm('qps', SPL)
    Q7 = run_arm('qps7', ['r1']); Q17 = run_arm('qps17', ['r1'])
    # ---- 主
    d = Fq['XB']['on'] - Bs['XB']['on']
    pt = dev1(d)
    se = FX._se_cells(E, Fq['XB']['on'], Bs['XB']['on'], cells)
    lvF = np.array([dev1(Fq['XS'][i]) for i in range(8)]); lvB = np.array([dev1(Bs['XS'][i]) for i in range(8)])
    tauF = float(lvF.std(ddof=1) / np.sqrt(8)); tauB = float(lvB.std(ddof=1) / np.sqrt(8))
    tauC = max(0.0011, float(np.sqrt(tauF ** 2 + tauB ** 2)))
    tauQ = abs(dev1(Q7['XR']['on']['r1'] - Q17['XR']['on']['r1'])) / np.sqrt(2)
    d_split = np.array([dev1(Fq['XR']['on'][r] - Bs['XR']['on'][r]) for r in SPL])
    sd_split = float(d_split.std(ddof=1))
    s = float(np.sqrt(se['D_EV1x'] ** 2 + tauC ** 2 + tauQ ** 2 + sd_split ** 2 / 5))
    lo, hi = pt - 1.96 * s, pt + 1.96 * s
    verdict = 'positive' if (lo > 0 and pt >= TIE) else ('rejected' if hi < 0 else 'tie')
    d_seed_paired = np.array([dev1(Fq['XS'][i] - Bs['XS'][i]) for i in range(8)])
    main_ = dict(pt=round(pt, 5), lo_s=round(lo, 5), hi_s=round(hi, 5), s=round(s, 6), se_boot=round(se['D_EV1x'], 6),
                 tau_F=round(tauF, 6), tau_base=round(tauB, 6), tau_C=round(tauC, 6), tau_Q=round(float(tauQ), 6), sd_split=round(sd_split, 6),
                 by_split={r: round(float(x), 5) for r, x in zip(SPL, d_split)}, by_seed_paired=[round(float(x), 5) for x in d_seed_paired],
                 tau_seed_paired_desc=round(float(d_seed_paired.std(ddof=1) / np.sqrt(8)), 6),
                 r1_Q7=round(dev1(Q7['XR']['on']['r1'] - Bs['XR']['on']['r1']), 5), r1_Q17=round(dev1(Q17['XR']['on']['r1'] - Bs['XR']['on']['r1']), 5),
                 r1_F=round(dev1(Fq['XR']['on']['r1'] - Bs['XR']['on']['r1']), 5), verdict=verdict)
    log('主', json.dumps(main_, ensure_ascii=False))
    # ---- 記述: セル (守りつき・なし)
    desc = {}
    for v in ('on', 'off'):
        x, a = Fq['XB'][v], Bs['XB'][v]
        pts = FX.s1_points(x, a, cells, lay)
        sec = FX._se_cells(E, x, a, cells)
        desc[v] = {c: dict(pt=round(pts[c], 5), se=round(float(sec[c]), 5) if c in sec else None,
                           n=int(cells[c][0].sum()) if c in cells else None) for c in pts if not c.startswith('DfC1')}
        desc[v]['level'] = dict(F=FX.lvx(x, {**{c: lay == c for c in LAY}, 'np': mk['np'], 'unused': mk['unused']}),
                                base=FX.lvx(a, {**{c: lay == c for c in LAY}, 'np': mk['np'], 'unused': mk['unused']}))
    # ---- 守りの上書き・発火・θ・木
    def gsum(G):
        return dict(overwrite={c: float(np.mean([g['overwrite'][c] for g in G.values()])) for c in LAY},
                    fire_rate={c: float(np.mean([g['fire_rate'][c] for g in G.values()])) for c in LAY},
                    n_trees={k: g['n_trees'] for k, g in G.items()})
    guard_rec = dict(F=gsum(Fq['GREC']), base=gsum(Bs['GREC']),
                     theta=dict(F={k: dict(sel=t['theta_sel'], value=t['theta_value'], fallback=t['theta_fallback']) for k, t in Fq['TH'].items()},
                                base={k: dict(sel=t.get('theta_sel'), value=t['theta_value']) for k, t in Bs['TH'].items() if k.startswith('NPX')}),
                     note='上書き = C の 1 位が正解 ∧ 発火、10 本の C ごと (採点した分子) の平均')
    # ---- 守り 3 つ (MM2-A・MB32・E180): 10 本の C の RR の平均 (腕 F − base)。MB32 は正解 32 個が全部 PS に居る (旗、採否に使わない)
    G = F4.guard_frame()
    g3 = {}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        for v in ('on', 'off'):
            xa, xb = [], []
            for nm in Fq['PRD']:
                xa.append(FX.agg_arm(nm, Fq['TH'][nm]['theta_value'], kl, lane=l, pr=Fq['PRD'][nm])[v])
                xb.append(FX.agg_arm(nm, Bs['TH'][nm]['theta_value'], kl, lane=l, pr=Bs['PRD'][nm])[v])
            xa, xb = np.mean(xa, 0), np.mean(xb, 0)
            Gl = G[G.new_lane == l].set_index('molecule_id').reindex(kl)
            for c in sorted(set(Gl.layer)):
                m_ = (Gl.layer == c).values
                g3.setdefault(v, {})[f'{l}|{c}'] = dict(n=int(m_.sum()), F=round(float(xa[m_].mean()), 5), base=round(float(xb[m_].mean()), 5),
                                                         d=round(float((xa - xb)[m_].mean()), 5), flag_ps_truth=bool(l == 'mb32'))
        log('守り', l)
    # ---- 分子ごとの表 (遠い帯の併記の入力) と τ_Q の割り r1
    os.makedirs(S1, exist_ok=True)
    pm = E[['molecule_id', 'layer', 'source']].copy()
    pm['F'] = Fq['XB']['on']; pm['base'] = Bs['XB']['on']; pm['F_off'] = Fq['XB']['off']; pm['base_off'] = Bs['XB']['off']
    for i in range(8):
        pm[f'F_s{i}'] = Fq['XS'][i]; pm[f'base_s{i}'] = Bs['XS'][i]
    pm.to_parquet(os.path.join(S1, 'ev1_s1.parquet'), index=False)
    out = dict(prop='PROP-140', id='p140-s1', rule=os.path.relpath(RULE_P, ROOT), rule_sha=RULE_SHA,
               main_quantity='D_EV1^x の paired 差 (F+守り − NPX+守り)、割り 5 通りの分子ごとの平均、8 seed のまとめた C、θ は C ごとに規則',
               main=main_, verdict=verdict, cells=desc, guard=guard_rec, guards3=g3,
               identity=dict(base_rebuild_maxabs=d0, note='base の 10 本の C を p137 の pred.pkl・θ で採点し直すと p137-s1 の XB と一致'),
               secs=round(time.time() - T0, 1))
    json.dump(out, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('judge.json', verdict)


# ---------------------------------------------------------------- b5 (考察レビュー 1 巡目 B5、記述)
def _cl_boot(v, cl, nb=2000, seed=0):
    """分子ごとの値 v の平均の塊 (cl) の bootstrap の SD"""
    v = np.asarray(v, float); cl = np.asarray(cl)
    u, inv = np.unique(cl, return_inverse=True)
    s_ = np.bincount(inv, weights=v, minlength=len(u)); n_ = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(u), size=(nb, len(u)))
    return float((s_[b].sum(1) / n_[b].sum(1)).std(ddof=1))


def stage_b5(tag='b5'):
    """tag b5: 族 22 列を抜いた対 (考察レビュー 1 巡目 B5)。tag b6: 族 22 + views 7 の 29 列 (2 巡目 B6 (b))。式は同じ"""
    import lightgbm as lgb  # noqa: F401
    pj = os.path.join(EVD, f'{tag}.json'); assert not os.path.exists(pj), ('済み', pj)
    ab, af = f'{tag}base', f'{tag}F'; drop = DROP_OF[ab]
    import fit_x as FX
    F4 = FX.F4
    LAY, SPL, W = ('C1', 'C2a', 'C2b'), FX.SPL, F4.W
    E, ke, mk = FX.frame(); lay = E.layer.values
    nl = {c: int((lay == c).sum()) for c in LAY}
    cells = FX.s1_cells(E, mk)
    lc = {c: cells[c] for c in LAY}
    X0 = pickle.load(open(os.path.join(P137, 's1/res.pkl'), 'rb'))
    assert list(X0['E'].molecule_id) == ke
    ss = FX.seal_sets()['near']
    JG = json.load(open(os.path.join(EVD, 'judge.json')))
    tauQ = float(JG['main']['tau_Q'])

    def dev1(d):
        return float(sum(W[c] * d[lay == c].sum() / nl[c] for c in LAY))

    run_arm = arm_runner(FX, E, ke, lay, ss, X0)
    Bs = run_arm('base', SPL, base=True)
    d0 = max(float(np.max(np.abs(Bs['XB'][v] - X0['XB'][v]))) for v in ('on', 'off'))
    assert d0 < 1e-12, ('NPX+守りの作り直しが p137-s1 と違う', d0)
    Fq = run_arm('qps', SPL)
    dF = dev1(Fq['XB']['on'] - Bs['XB']['on'])
    assert abs(round(dF, 5) - JG['main']['pt']) < 1e-9, ('腕 F の作り直しが judge.json と違う', dF, JG['main']['pt'])
    Bm = run_arm(ab, SPL); Fm = run_arm(af, SPL)

    def lv_tau(A):
        lv = np.array([dev1(A['XS'][i]) for i in range(8)])
        return float(lv.std(ddof=1) / np.sqrt(8))

    def pair(X, A, tq, v='on'):
        """X − A。主と同じ式 (s = √(SE_boot² + τ_C² + τ_Q² + SD_split²/5)、τ_C は床 0.0011)"""
        d = X['XB'][v] - A['XB'][v]
        pt = dev1(d)
        se = FX._se_cells(E, X['XB'][v], A['XB'][v], lc)
        tc = max(0.0011, float(np.hypot(lv_tau(X), lv_tau(A))))
        dsp = np.array([dev1(X['XR'][v][r] - A['XR'][v][r]) for r in SPL])
        s = float(np.sqrt(se['D_EV1x'] ** 2 + tc ** 2 + tq ** 2 + dsp.std(ddof=1) ** 2 / 5))
        return dict(pt=round(pt, 5), lo_s=round(pt - 1.96 * s, 5), hi_s=round(pt + 1.96 * s, 5), s=round(s, 6),
                    se_boot=round(se['D_EV1x'], 6), tau_C=round(tc, 6), tau_Q=round(tq, 6), sd_split=round(float(dsp.std(ddof=1)), 6),
                    by_split={r: round(float(x), 5) for r, x in zip(SPL, dsp)},
                    layers={c: dict(pt=round(float(d[lay == c].mean()), 5), se=round(float(se[c]), 5)) for c in LAY})

    out = dict(prop='PROP-140', id=f'p140-{tag}', drop=drop, n_feats=150 - len(drop),
               note='判定 (p140-s1 = tie) は替えない記述。読み方は PROP-140 §7.6 に値の前に登録 (b5: commit 7706b96d、b6: commit f0668cb8)')
    for v in ('on', 'off'):
        o = {}
        o['D_minus'] = pair(Fm, Bm, tauQ, v)                       # F− − B−
        o['D'] = pair(Fq, Bs, tauQ, v)                              # F − base (judge と同じ量の作り直し)
        o['Bm_minus_base'] = pair(Bm, Bs, 0.0, v)                   # 族を抜く損 (Q_ps なし)
        o['Fm_minus_F'] = pair(Fm, Fq, 0.0, v)
        # I = (F− − B−) − (F − base): x = F− − B− + base、a = F として同じ器の SE
        x = Fm['XB'][v] - Bm['XB'][v] + Bs['XB'][v]; a = Fq['XB'][v]
        se = FX._se_cells(E, x, a, lc)
        ti = max(np.sqrt(2) * 0.0011, float(np.sqrt(sum(lv_tau(A) ** 2 for A in (Fm, Bm, Fq, Bs)))))
        dsp = np.array([dev1((Fm['XR'][v][r] - Bm['XR'][v][r]) - (Fq['XR'][v][r] - Bs['XR'][v][r])) for r in SPL])
        pi = dev1(x - a)
        si = float(np.sqrt(se['D_EV1x'] ** 2 + ti ** 2 + tauQ ** 2 + dsp.std(ddof=1) ** 2 / 5))
        o['I'] = dict(pt=round(pi, 5), lo_s=round(pi - 1.96 * si, 5), hi_s=round(pi + 1.96 * si, 5), s=round(si, 6),
                      se_boot=round(se['D_EV1x'], 6), tau_I=round(ti, 6), sd_split=round(float(dsp.std(ddof=1)), 6),
                      by_split={r: round(float(z), 5) for r, z in zip(SPL, dsp)},
                      layers={c: dict(pt=round(float((x - a)[lay == c].mean()), 5), se=round(float(se[c]), 5)) for c in LAY})
        out[v] = o
        log(v, json.dumps({k: (o[k]['pt'], o[k]['lo_s'], o[k]['hi_s']) for k in o}, ensure_ascii=False))
    on = out['on']
    what = '族' if tag == 'b5' else '族と views (Q_up1 由来の 29 列)'
    if on['D_minus']['pt'] >= TIE and on['I']['lo_s'] > 0:
        rd = f'(i) {what}が 4 列の新しい情報を打ち消した (分け合った) 読みを支持'
    elif on['I']['hi_s'] < 0:
        rd = f'(iii) 4 列は{what}と組んで効く形 (I が負)'
    elif on['I']['lo_s'] > 0:      # 考察レビュー 2 巡目 m19: I は正だが D− が線の下 (b5 では登録の外 = 該当なし、b6 で (iv) と名付けた)
        rd = '(iv) I は正だが D− は tie の線の下 (兆しのみ、記述)' if tag == 'b6' else '該当なし (I は正・D− は線の下)'
    else:
        rd = f'(ii) {what}を抜いても 4 列の差は C に伝わらない (打ち消しの読みは支持されない)'
    out['reading'] = rd

    def gsum(G):
        return dict(overwrite={c: float(np.mean([g['overwrite'][c] for g in G.values()])) for c in LAY},
                    fire_rate={c: round(float(np.mean([g['fire_rate'][c] for g in G.values()])), 4) for c in LAY},
                    n_trees={k: g['n_trees'] for k, g in G.items()})
    out['guard'] = {ab: gsum(Bm['GREC']), af: gsum(Fm['GREC']),
                    'theta': {ab: {k: t['theta_sel'] for k, t in Bm['TH'].items()}, af: {k: t['theta_sel'] for k, t in Fm['TH'].items()}}}
    # ---- 分子ごとの表と FP 単独の得との相関、C2a の遠い帯の gl_rank の分け
    pm = E[['molecule_id', 'layer']].copy()
    for nm, A in (('base', Bs), ('F', Fq), ('Bm', Bm), ('Fm', Fm)):
        pm[nm] = A['XB']['on']; pm[nm + '_off'] = A['XB']['off']
    pm.to_parquet(os.path.join(S1, f'ev1_{tag}.parquet'), index=False)
    G2 = pd.read_parquet(os.path.join(PR, 'p140/g02/g02_arms_per_mol_s1_80k.parquet')).set_index('molecule_id')
    P_ = pm.set_index('molecule_id').join(G2[['cl', 'far', 'gl_rank', 'd_out']], how='inner')
    assert len(P_) == len(pm), ('g02 の分子ごとの表と EV1 が合わない', len(P_), len(pm))
    P_['dD'] = P_.F - P_.base; P_['dDm'] = P_.Fm - P_.Bm; P_['dD_off'] = P_.F_off - P_.base_off; P_['dDm_off'] = P_.Fm_off - P_.Bm_off
    corr = {}
    for c in LAY:
        q = P_[P_.layer == c]
        corr[c] = {k: round(float(np.corrcoef(q.d_out, q[k])[0, 1]), 3) for k in ('dD', 'dDm', 'dD_off', 'dDm_off')}
    out['corr_fp_alone_vs_C'] = dict(note='分子ごとの FP 単独の得 (g02_80k の d_out、PS の外の窓) と C の差の相関', **corr)
    C = P_[(P_.layer == 'C2a') & P_.far.astype(bool)]
    assert len(C) == 302, len(C)
    glb = np.where(C.gl_rank <= 3, 'gl_le3', np.where(C.gl_rank > 3, 'gl_gt3', 'gl_na'))
    gs = {}
    for g in ('gl_le3', 'gl_gt3', 'gl_na'):
        q = C[glb == g]
        gs[g] = dict(n=int(len(q)), **{k: dict(pt=round(float(q[k].mean()), 5), se=round(_cl_boot(q[k], q.cl), 5))
                                       for k in ('d_out', 'dD', 'dD_off', 'dDm', 'dDm_off')})
    out['c2a_far_by_gl_rank'] = dict(note='レビュアの数え (考察レビュー 1 巡目 B4) の数え直し: C2a の遠い帯 302 分子、gl_na = 正解に GLACIER の点が無い。'
                                     'd_out = FP 単独 (80k)、dD = F − base、dDm = F− − B− (守りつき、_off は守りなし)、SE は塊 (cl) の bootstrap 2000', **gs)
    # ---- レビュアの数え: EV1 の候補の行で fz (上段) と e1__fz の Spearman
    T = pd.read_parquet(os.path.join(FEAT134, 'ev1.parquet'), columns=['molecule_id', 'fz', 'e1__fz'])
    ok = np.isfinite(T.fz.values) & np.isfinite(T.e1__fz.values)
    rho_all = float(T[ok][['fz', 'e1__fz']].rank().corr().iloc[0, 1])
    pr_ = T[ok].groupby('molecule_id').apply(lambda g: g.fz.rank().corr(g.e1__fz.rank()) if len(g) >= 3 else np.nan).dropna()
    out['spearman_fz_e1fz'] = dict(rows=int(ok.sum()), rows_nonfinite=int((~ok).sum()), all_rows=round(rho_all, 4),
                                   per_mol_median=round(float(pr_.median()), 4), per_mol_q10=round(float(pr_.quantile(0.1)), 4), n_mol=int(len(pr_)),
                                   src='data/processed/p134/feat/ev1.parquet (δ@up1、両列とも Q_up1 の点)')
    log('spearman', out['spearman_fz_e1fz'])
    if tag == 'b6':
        out['m21'] = m21_counts(P_)
    out['secs'] = round(time.time() - T0, 1)
    json.dump(out, open(pj, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log(f'{tag}.json', rd)


# ---------------------------------------------------------------- m21 (考察レビュー 2 巡目のレビュアの数えの数え直し、学習なし)
GAIN_GROUPS = dict(top4=COLS4, fam22=DROP_B5, views7=VIEWS7, A3=['A_a', 'A_a_rank', 'A_a_gap'],
                   fzABD2=['e1__model_views__fzABD_gap', 'e1__model_views__fzABD_rank'])


def m21_counts(P_=None):
    """B6・B7・M15 で使うレビュアの数えを数え直す: (a) 腕ごとの C の gain の分け前 (b) 上段の fz と views の列の分子の中の Spearman
    (c) C2a・C2b を base の C の RR (守りなし) で 3 つに分けた FP 単独と C の守りなし (d) 読み (i) の検出力の算術"""
    import glob
    import lightgbm as lgb
    out = {}
    # (a) gain の分け前
    gs = {}
    for alt in ('idu1', 'qps', 'b5base', 'b5F', 'b6base', 'b6F'):
        fs = sorted(glob.glob(os.path.join(S1, f'fit_{alt}', 'arms', 'NPX_*', 'models', '*.txt')))
        if not fs:
            continue
        sh = {g: [] for g in GAIN_GROUPS}
        for f in fs:
            b = lgb.Booster(model_file=f)
            g_ = dict(zip(b.feature_name(), b.feature_importance('gain')))
            tot = float(sum(g_.values())); assert tot > 0, f
            for g, cols in GAIN_GROUPS.items():
                sh[g].append(sum(g_.get(c, 0.0) for c in cols) / tot)
        r = {g: round(float(np.mean(v)), 4) for g, v in sh.items()}
        fzt = r['top4'] + r['fam22'] + r['views7']
        r.update(n_models=len(fs), top4_of_q_cols=round(r['top4'] / fzt, 3) if fzt > 0 else None)
        gs[alt] = r
    out['gain_share'] = dict(note='gain の総和に占める割合、腕の model 全部の平均。top4 = 上段 fz の 4 列、fam22 = e1 の fz の族、views7 = e1__model_views の 7 列、'
                             'A3 = A_a の 3 列、top4_of_q_cols = top4 / (top4 + fam22 + views7)', **gs)
    # (b) views の Spearman
    vc = ['e1__model_views__fzABD_rank', 'e1__model_views__fzD_z', 'e1__model_views__fzD_rank']
    T = pd.read_parquet(os.path.join(FEAT134, 'ev1.parquet'), columns=['molecule_id', 'fz'] + vc)
    sp = {}
    for c in vc:
        ok = np.isfinite(T.fz.values) & np.isfinite(T[c].values)
        pr_ = T[ok].groupby('molecule_id').apply(lambda g: g.fz.rank().corr(g[c].rank()) if len(g) >= 3 else np.nan).dropna()
        sp[c] = dict(per_mol_median=round(float(pr_.median()), 4), per_mol_q10=round(float(pr_.quantile(0.1)), 4),
                     per_mol_q90=round(float(pr_.quantile(0.9)), 4), n_mol=int(len(pr_)))
    out['spearman_fz_views'] = dict(src='data/processed/p134/feat/ev1.parquet', **sp)
    # (c) base の C の水準の帯
    if P_ is None:
        pm = pd.read_parquet(os.path.join(S1, 'ev1_b5.parquet')).set_index('molecule_id')
        G2 = pd.read_parquet(os.path.join(PR, 'p140/g02/g02_arms_per_mol_s1_80k.parquet')).set_index('molecule_id')
        P_ = pm.join(G2[['cl', 'far', 'gl_rank', 'd_out']], how='inner'); assert len(P_) == len(pm)
        P_['dD_off'] = P_.F_off - P_.base_off
    bands = {}
    for c in ('C2a', 'C2b', 'C1'):
        q = P_[P_.layer == c]
        bd = np.where(q.base_off >= 1 - 1e-12, 'eq1', np.where(q.base_off > 0.2, 'mid', 'le02'))
        r = dict(n=int(len(q)), base_off_mean=round(float(q.base_off.mean()), 4))
        for b in ('eq1', 'mid', 'le02'):
            z = q[bd == b]
            r[b] = dict(n=int(len(z)), fp=dict(pt=round(float(z.d_out.mean()), 4), se=round(_cl_boot(z.d_out, z.cl), 4)),
                        c_off=dict(pt=round(float(z.dD_off.mean()), 4), se=round(_cl_boot(z.dD_off, z.cl), 4)))
            r[b]['ratio'] = round(r[b]['c_off']['pt'] / r[b]['fp']['pt'], 3) if abs(r[b]['fp']['pt']) > 1e-9 else None
        bands[c] = r
    out['bands_by_base_off'] = dict(note='base の C の RR (守りなし、8 seed 平均) で eq1 = 1・mid = (0.2, 1)・le02 = ≤ 0.2。fp = FP 単独 (80k、PS の外の窓)、'
                                    'c_off = F_off − base_off。SE は塊 (cl) の bootstrap 2000', **bands)
    # (d) 検出力 (t が 0.3 に戻る場合)
    G = json.load(open(os.path.join(EVD, 'g02_80k/g02.json')))['by_cell']
    fp = {c: G[f'{c}_all']['out']['d'] for c in ('C1', 'C2a', 'C2b')}
    dm = 0.3 * (0.3 * fp['C2a']) + 0.3 * (0.3 * fp['C2b']) + 0.2 * (0.3 * fp['C1'])
    from scipy.stats import norm
    pw = {}
    for tag in ('b5', 'b6'):
        pj = os.path.join(EVD, f'{tag}.json')
        if not os.path.exists(pj):
            continue
        J = json.load(open(pj))['on']
        sI, sD, D0 = J['I']['s'], J['D_minus']['s'], J['D']['pt']
        I_h = dm - D0
        p_I = float(1 - norm.cdf(1.96 - I_h / sI)); p_D = float(1 - norm.cdf((TIE - dm) / sD))
        pw[tag] = dict(D_minus_h=round(dm, 5), I_h=round(I_h, 5), s_I=sI, s_D=sD, p_I=round(p_I, 3), p_D=round(p_D, 3),
                       p_reading_i_approx=round(min(p_I, p_D), 3))
    out['power_reading_i'] = dict(note='t = 0.3 (起案) に戻る仮定。D−_h = Σ w·0.3·FP 単独の層 (g02_80k の _all の out)。I と D− の同時は相関が高いので min で近似',
                                  fp_layers=fp, **pw)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['tables', 'arm', 'idcheck', 'judge', 'b5', 'b6', 'm21'])
    ap.add_argument('--alt', default=''); ap.add_argument('--arm', default=''); ap.add_argument('--nseed', type=int, default=8)
    a = ap.parse_args()
    if a.stage == 'tables':
        stage_tables()
    elif a.stage == 'arm':
        stage_arm(a.alt, a.arm, a.nseed)
    elif a.stage == 'idcheck':
        stage_idcheck()
    elif a.stage in ('b5', 'b6'):
        stage_b5(a.stage)
    elif a.stage == 'm21':
        print(json.dumps(m21_counts(None), indent=1, ensure_ascii=False))
    else:
        stage_judge()
