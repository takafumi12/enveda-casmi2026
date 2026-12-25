"""PROP-147 追加の analyze (addenda p147-rule-bshape 2 版 = 記述の読み、選びはユーザーが値を見て決める)。.venv、CPU。

3 つの形 (B2 守りなし・B3me 守りなし・B3mc 守りなし) と A+守り の欄ごとの 1 表を、既存の器の呼び直しで出す。
  --stage ev1    : EV1 の層 (D_EV1^x・C1・np 241・C2a・C2b・unused・D_EV1_mout) を fit_b.stage_score と同じ S2.pair_read で。
                   identity: score3 の θ・levels・pairs (B3me-B2|off・B3mc-B3me|off・B3me:off-on) と 5e-6、fixslot.json (B3mc_off-A_on) と 5e-6、
                   lb_band.json の B2off-Aon・B3mcoff-Aon の部分 (C1・C2a・C2b) と 1e-9、ev1_s3.parquet の列と全桁。
                   配線の止める線 (rule の wiring_stop): B3meoff − B2off の D_EV1^x の点が [−0.0010, −0.0006] の外 → 値を出さずに止める
  --stage guards : MM2-A・E180 兄弟なし (・MB32・E180 全体は記録) を s3_side.guards3 と同じ (10 本平均のまとめた C、分子の bootstrap 2000 回、
                   seed S1.BSEED)。guards_tau: s_split = √(SE_boot² + SD_split²/5) の CI も (SD_split = 5 つの割りの値の sd、自由度 4)。
                   identity: B3me+守り − B3mn+守り・B3mc 守りなし − A+守り が p147-s3/side.json の guards3、B2 守りなし − A+守り が p147-s2/side.json と 5e-6
  --stage dw     : D_EV1^w (casmi.zpopw.contrast、τ は同じ対の pair_read から借りる)。identity: τ を借りない読みの点が p147-s4prep/zpopw.json と 1e-9
  --stage g3p    : B3me_full (fit_b --stage final、16 seed) の θ (自分の H の OOF の q50 の規則) と G3′ d (s4_g3p.py と同じ計算)。
                   identity: B2_full の θ が final_theta.json と一致、B2_full・B3mc_full の d の点が g3p_final.json と 5e-6、当て直しの raw が保存の pred と < 1e-9、
                   B3me_full の学習の行の数 (rm の群) が B3me_r*_h* と同じで、B3mc_full との差が C1 の群、B3mn との差が enveda-180 の C2b の群
  --stage table  : 判断メモの欄ごとの 1 表 (マスごとの「既 / 新」の印、LB の注) → table.json
出力: experiments/evidence/p147-bshape/{pairs,guards,dw,g3p_b3me,table}.json (分子ごとの表は書かない)
usage: PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/bshape.py --stage ...
"""
import argparse, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136')); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_b as FB  # noqa: E402
import s1_side as S1  # noqa: E402
import s2_side as SS2  # noqa: E402
from casmi import zpopw as ZP  # noqa: E402

XR, FX, S2, FA = FB.XR, FB.FX, FB.S2, FB.FA
MAIN = XR.MAIN
EVR = os.path.join(ROOT, 'experiments/evidence')
OUT = os.path.join(EVR, 'p147-bshape')
PM = os.path.join(MAIN, 'processed/p147/fit_b/ev1_s3.parquet')
T0 = time.time()
# 列 (rule の columns): 名前 → (腕 a, 守り a, 腕 b, 守り b)
COLS = {'B2off-Aon': ('B2', 'off', 'A', 'on'), 'B3meoff-Aon': ('B3me', 'off', 'A', 'on'), 'B3mcoff-Aon': ('B3mc', 'off', 'A', 'on'),
        'B3meoff-B3mcoff': ('B3me', 'off', 'B3mc', 'off'), 'B3meoff-B2off': ('B3me', 'off', 'B2', 'off')}
MAINC = 'B3meoff-B3mcoff'
WIRE = (-0.0010, -0.0006)
TOL_R, TOL_F = 5e-6, 1e-9          # 5 桁に丸めた保存値 / 全桁の保存値 (レビュー R8)


def log(*a):
    print(f'[p147 bshape {time.time()-T0:.0f}s]', *a, flush=True)


def close(a, b, tol, where):
    """値を print せずに一致を確かめる (identity)。dict・list・数を再帰で"""
    if isinstance(a, dict):
        ks = set(a) & set(b)
        assert ks, ('identity: 共通の鍵が無い', where)
        for k in ks:
            close(a[k], b[k], tol, f'{where}/{k}')
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), ('identity: 長さ', where)
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, tol, f'{where}[{i}]')
    elif isinstance(a, (int, float, np.floating, np.integer)) and not isinstance(a, bool):
        if a is None or b is None:
            assert a is None and b is None, ('identity: 欠け', where)
        else:
            assert abs(float(a) - float(b)) <= tol, ('identity 外れ (値は出さない)', where)


def tau_cells():
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    return {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}


# ---------------------------------------------------------------- EV1 の層
def stage_ev1():
    pj = os.path.join(OUT, 'pairs.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    TAU = tau_cells()
    S3 = json.load(open(os.path.join(EVR, 'p147-s3/score.json')))
    AB = os.path.join(FB.OUTB, 'arms')
    R_ = {'A': XR.run_arms(E, ke, FB.ARMS_A)}
    for st in ('B2', 'B3me', 'B3mc'):
        R_[st] = XR.run_arms(E, ke, AB, prefix=st)
    # identity: θ・levels・分子ごとの表が score3 と同じ
    for st in R_:
        for nm, v in R_[st][0].items():
            assert abs(v['theta_value'] - S3['theta'][st][nm]['value']) < 1e-4 and v['theta_sel'] == S3['theta'][st][nm]['sel'], ('θ', nm)
        for v in ('on', 'off'):
            close(FX.lvx(R_[st][2][v], {c: lay == c for c in FX.LAY}), S3['levels'][st][v], TOL_R, f'levels/{st}/{v}')
    X = pd.read_parquet(PM)
    assert (X.molecule_id.astype(str).values == E.molecule_id.astype(str).values).all()
    for st in R_:
        for v in ('on', 'off'):
            assert float(np.abs(X[f'{st}_{v}'].values - R_[st][2][v]).max()) == 0, ('ev1_s3.parquet の列', st, v)

    def pr(a, va, b, vb):
        return S2.pair_read(E, R_[a][2][va], R_[b][2][vb], cells, lay, R_[a][1][va], R_[b][1][vb], TAU)
    res = dict(prop='PROP-147', id='p147-bshape (EV1 の層)', rule='experiments/evidence/p147-rule/rule.json の addenda p147-rule-bshape (2 版)',
               estimator='fit_b.stage_score と同じ S2.pair_read (交差 10 本 × 8 seed、θ は score3 と同じ、s = √(SE² + τ² + SD_split²/5)、CI 95%)',
               sign='列は a − b。主の列 B3meoff − B3mcoff は正 = B3me 守りなしが良い', tau=TAU, pairs={}, identity={})
    for k, (a, va, b, vb) in COLS.items():
        res['pairs'][k] = pr(a, va, b, vb)
    res['pairs']['B3me:off-on'] = pr('B3me', 'off', 'B3me', 'on')
    # identity (1)・C3 (ii): score3 の守りなし同士の対と off − on
    close(res['pairs']['B3meoff-B2off'], S3['pairs']['B3me-B2']['off'], TOL_R, 'score3 B3me-B2|off')
    neg = {c: {kk: (-vv if kk == 'pt' else vv) for kk, vv in d.items() if kk in ('pt', 'se', 's')}
           for c, d in S3['pairs']['B3mc-B3me']['off'].items() if c != 'by_split'}
    close({c: {kk: res['pairs'][MAINC][c][kk] for kk in ('pt', 'se', 's')} for c in neg}, neg, TOL_R, 'score3 −(B3mc-B3me|off)')
    close(res['pairs']['B3me:off-on'], S3['pairs']['B3me:off-on'], TOL_R, 'score3 B3me:off-on')
    # identity (2): fixslot・lb_band
    FS = json.load(open(os.path.join(EVR, 'p147-s3/fixslot.json')))
    close(res['pairs']['B3mcoff-Aon'], FS['pairs']['B3mc_off-A_on'], TOL_R, 'fixslot B3mc_off-A_on')
    LBB = json.load(open(os.path.join(EVR, 'p147-s4prep/lb_band.json')))
    for k, lk in (('B2off-Aon', 'B2off-Aon'), ('B3mcoff-Aon', 'B3mcoff-Aon')):
        for c in ('C1', 'C2a', 'C2b'):
            p = LBB['pairs'][lk]['parts'][c]
            pv = p['pt'] if isinstance(p, dict) else p
            assert abs(pv - res['pairs'][k][c]['pt']) <= TOL_R, ('identity 外れ lb_band', k, c)
    res['identity'] = dict(score3='θ・levels・B3me-B2|off・B3mc-B3me|off (符号を反転)・B3me:off-on が 5e-6 で一致', fixslot='B3mc_off-A_on が 5e-6 で一致',
                           lb_band='B2off-Aon・B3mcoff-Aon の C1・C2a・C2b が 5e-6 で一致', per_mol='ev1_s3.parquet の A・B2・B3me・B3mc の on・off の列と全桁一致', pass_=True)
    # 配線の止める線 (値を出さずに止める)
    w = res['pairs']['B3meoff-B2off']['D_EV1x']['pt']
    assert WIRE[0] <= w <= WIRE[1], '配線の止める線に当たった (B3meoff − B2off の D_EV1^x の点が [−0.0010, −0.0006] の外)。値を出さずに器を調べる'
    m = res['pairs'][MAINC]['D_EV1x']['pt']
    res['wiring'] = dict(rule='B3meoff − B2off の D_EV1^x の点 ∈ [−0.0010, −0.0006]', pass_=True,
                         main_also_recorded=dict(expect=0.0017, within_0002=bool(abs(m - 0.0017) <= 0.0002)))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('ev1 書いた (identity と配線の線は通過)', pj)


# ---------------------------------------------------------------- 守りの組
def guard_vecs(st, TH):
    """s2_side.guard_vec の 10 本を平均せずに返す (lane → (layer, molecule_id, {on, off} の (10, n)))"""
    d, p = SS2.arm_dir(st)
    G = FX.F4.guard_frame(); out = {}
    prs = {nm: pickle.load(open(os.path.join(d, nm, 'pred.pkl'), 'rb')) for nm in SS2.names(p)}
    for l in FX.GLANES:
        kl = list(G.molecule_id[G.new_lane == l])
        ag = [FX.agg_arm(nm, TH[nm]['theta_value'], kl, lane=l, pr=prs[nm]) for nm in SS2.names(p)]
        out[l] = (np.asarray(G.layer[G.new_lane == l].values), np.asarray(G.molecule_id[G.new_lane == l].astype(str).values),
                  {g: np.asarray([np.asarray(a[g]) for a in ag]) for g in ('on', 'off')})
    return out


def stage_guards():
    pj = os.path.join(OUT, 'guards.json'); assert not os.path.exists(pj), pj
    S2.set_partner(XR.E1W_R)
    SS2.EV = os.path.join(EVR, 'p147-s3')
    sts = ('A', 'B2', 'B3mn', 'B3me', 'B3mc')
    TH = SS2.thetas(sts)
    GV = {st: guard_vecs(st, TH) for st in sts}
    log('守りの組の 10 本', 'done')
    PRD = os.path.join(MAIN, 'processed')
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(tm) == 1572 and tm.molecule_id.nunique() == 1572
    is_sib = dict(zip(tm.molecule_id.astype(str), tm.tc_max >= 0.7))
    rng = np.random.default_rng(S1.BSEED)
    nsp = len(FX.SPL)
    pairs = dict(COLS)
    pairs.update({'B3meon-B3mnon': ('B3me', 'on', 'B3mn', 'on')})       # C3 (i) の identity
    res = dict(prop='PROP-147', id='p147-bshape (守りの組)', rule='addenda p147-rule-bshape (2 版) の estimator.guards・guards_tau',
               estimator='s3_side.guards3 と同じ (10 本平均のまとめた C、分子の bootstrap 2000 回、seed S1.BSEED)。ci_split = pt ± 1.96 √(SE_boot² + SD_split²/5)',
               note_ci='どちらの CI も EV1 の s にある τ (種の床) を持たないので、EV1 の CI より狭い側。割りの項は割り 5 つ (自由度 4) で 1.96 を使うのでさらに狭め (レビュー R8)',
               sign='列は a − b。主の列 B3meoff − B3mcoff は正 = B3me 守りなしが良い', pairs={})
    for k, (a, va, b, vb) in pairs.items():
        r = {}
        for p, ls in (('MM2-A', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('MB32', ['mb32']), ('E180', ['e180_400', 'e180_rest1172'])):
            assert all((GV[a][l][1] == GV[b][l][1]).all() for l in ls)
            lay = np.concatenate([GV[a][l][0] for l in ls]); mid = np.concatenate([GV[a][l][1] for l in ls])
            Da = np.concatenate([GV[a][l][2][va] for l in ls], 1); Db = np.concatenate([GV[b][l][2][vb] for l in ls], 1)   # (10, n)
            dd = Da.mean(0) - Db.mean(0)
            # 割りごと: 割り r の h0・h1 の C を平均 (names の並び = r × h)
            Ds = (Da.reshape(nsp, 2, -1).mean(1) - Db.reshape(nsp, 2, -1).mean(1))     # (5, n)
            subs = {p: np.ones(len(dd), bool)}
            if p == 'E180':
                assert len(mid) == 1572 and all(m in is_sib for m in mid)
                sm = np.array([bool(is_sib[m]) for m in mid])
                subs = {'E180': np.ones(len(dd), bool), 'E180_nosib': ~sm, 'E180_sib': sm}
            for q, msk in subs.items():
                x = S1.boot(dd[msk], rng)
                se = (x['hi'] - x['lo']) / (2 * 1.96)
                bs = Ds[:, msk].mean(1)
                sds = float(np.std(bs, ddof=1))
                ss = float(np.sqrt(se ** 2 + sds ** 2 / nsp))
                x['split_pt'] = [round(float(v), 5) for v in bs]
                x['sd_split'] = round(sds, 5); x['s_split'] = round(ss, 5)
                x['ci_split'] = [round(x['pt'] - 1.96 * ss, 5), round(x['pt'] + 1.96 * ss, 5)]
                if q == 'E180_nosib':
                    assert x['n'] == 1025, x['n']
                r[q] = x
            if p == 'MM2-A':
                r[p]['by_layer'] = {c: S1.boot(dd[lay == c], rng) for c in np.unique(lay)}
        res['pairs'][k] = r
    # identity (C3 (i)・(3)): 点・n・moved が既存の guards3 と同じ
    G3 = json.load(open(os.path.join(EVR, 'p147-s3/side.json')))['guards3']
    G2 = json.load(open(os.path.join(EVR, 'p147-s2/side.json')))['guards3']
    for mine, (src, key) in (('B3meon-B3mnon', (G3, 'B3me-B3mn')), ('B3mcoff-Aon', (G3, 'B3mc_off-A')), ('B2off-Aon', (G2, 'B2_off-A'))):
        for q in ('MM2-A', 'E180_nosib', 'E180', 'MB32'):
            for f in ('pt', 'n', 'moved'):
                assert abs(res['pairs'][mine][q][f] - src[key][q][f]) <= TOL_R, ('identity 外れ guards (値は出さない)', mine, q, f)
    res['identity'] = dict(rule='B3me+守り − B3mn+守り・B3mc 守りなし − A+守り (p147-s3/side.json)・B2 守りなし − A+守り (p147-s2/side.json) の guards3 と、'
                                'MM2-A・E180 兄弟なし・E180・MB32 の点・n・moved が 5e-6 で一致', pass_=True)
    del res['pairs']['B3meon-B3mnon']
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('guards 書いた (identity 通過)', pj)


# ---------------------------------------------------------------- D_EV1^w
def stage_dw():
    pj = os.path.join(OUT, 'dw.json'); assert not os.path.exists(pj), pj
    X = pd.read_parquet(PM); X['molecule_id'] = X.molecule_id.astype(str)
    P = json.load(open(os.path.join(OUT, 'pairs.json')))['pairs']
    ZJ = json.load(open(os.path.join(EVR, 'p147-s4prep/zpopw.json')))['pairs']
    res = dict(prop='PROP-147', id='p147-bshape (D_EV1^w)', estimator='casmi.zpopw.contrast (ZPOPW、lo_s・hi_s = τ 込み、τ は同じ対の pair_read の s² − se² から借りる)',
               sign='列は a − b。主の列 B3meoff − B3mcoff は正 = B3me 守りなしが良い', pairs={})
    for k, (a, va, b, vb) in COLS.items():
        ca, cb = f'{a}_{va}', f'{b}_{vb}'
        R = ZP.contrast(X[['molecule_id', 'layer', ca, cb]], ca, cb, extra_from=P[k])
        res['pairs'][k] = dict(D=R['D_EV1'], Dw=R['D_EV1w'], cells={c: dict(raw=R['cells'][c]['raw'], w=R['cells'][c]['w']) for c in ('C1', 'C2a', 'C2b')}, tau=R['tau'])
        if k in ZJ:     # identity: 点は τ に依らない
            R0 = ZP.contrast(X[['molecule_id', 'layer', ca, cb]], ca, cb, extra_from=None)
            assert abs(R0['D_EV1w']['pt'] - ZJ[k]['Dw']['pt']) <= TOL_F and abs(R['D_EV1w']['pt'] - R0['D_EV1w']['pt']) <= TOL_F, ('identity 外れ zpopw', k)
    res['identity'] = dict(rule='B2off-Aon・B3mcoff-Aon の D_EV1^w の点が p147-s4prep/zpopw.json と 1e-9 で一致', pass_=True)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('dw 書いた (identity 通過)', pj)


# ---------------------------------------------------------------- G3′ (提出の C)
def g3p_arm(nm, st, TH, W, base, rng, LANES):
    import lightgbm as lgb
    FB.bind(st, out=FB.OUTF, ev=FB.EV4D)
    feats, _ = FA.feats_mono(); assert feats[-1] == 'stk' and len(feats) == 156
    pr0 = FX.load_pred(nm)
    sds = pr0['seeds'][:8]
    BST = {sd: lgb.Booster(model_file=os.path.join(FB.OUTF, 'arms', nm, 'models', f'{nm}_finaltrain_s{sd}.txt')) for sd in sds}
    dd = {l: {} for l in LANES}; ident = 0.0
    for l in LANES:
        ke = sorted(set(FX.fe_lane(l).molecule_id))
        Fm = base[l].assign(stk=W[l]['stk_m'])[feats]; Fs = base[l].assign(stk=W[l]['stk_s'])[feats]
        pm = {sd: (b_.predict(Fm), b_.predict(Fm, raw_score=True)) for sd, b_ in BST.items()}
        ps = {sd: (b_.predict(Fs), b_.predict(Fs, raw_score=True)) for sd, b_ in BST.items()}
        if l in pr0['pred']:
            ident = max(ident, max(float(np.abs(pm[sd][1] - pr0['pred'][l][sd][1]).max()) for sd in pm))
        am = FX.agg_arm(nm, TH, ke, n=8, lane=l, pr=dict(seeds=sds, n_trees=pr0['n_trees'], pred={l: pm}))
        as_ = FX.agg_arm(nm, TH, ke, n=8, lane=l, pr=dict(seeds=sds, n_trees=pr0['n_trees'], pred={l: ps}))
        for g in ('on', 'off'):
            dd[l][g] = np.asarray(as_[g]) - np.asarray(am[g])
    assert ident < 1e-9, ('保存の pred と当て直しが合わない', nm)
    return dict(theta=TH, ident_saved_pred_maxabs=ident, ident_lanes=sorted(set(LANES) & set(pr0['pred'])),
                lanes={l: {g: SS2.boot2(v, rng) for g, v in dd[l].items()} for l in LANES},
                mm2a_pooled={g: SS2.boot2(np.concatenate([dd[l][g] for l in SS2.G3L]), rng) for g in ('on', 'off')})


def stage_g3p():
    pj = os.path.join(OUT, 'g3p_b3me.json'); assert not os.path.exists(pj), pj
    EV4 = FB.EV4D
    TJ = json.load(open(os.path.join(EV4, 'final_theta.json')))
    G0 = json.load(open(os.path.join(EV4, 'g3p_final.json')))
    # 学習の行の数 (C3 (iii))
    J = {a: json.load(open(os.path.join(EV4, 'arms', f'{a}_full.json')))['info'] for a in ('B2', 'B3mn', 'B3me', 'B3mc')}
    jx = [json.load(open(os.path.join(EVR, 'p147-s3/arms', f'B3me_{r}_h{h}.json')))['info'] for r in FX.SPL for h in (0, 1)]
    ie = J['B3me']
    assert ie['set'] == 'B3me' and ie['base'] == 'NP_full' and ie['n_np_q'] == 241 and ie['n_h_q'] == J['B2']['n_h_q']
    assert all(ie[k] == J['B2'][k] for k in ('n_hx_q', 'n_hx_rows', 'n_hx_q_by_kind', 'n_np_rows')), 'hx・np の行が B2_full と違う'
    assert all(ie[k] == x[k] for x in jx for k in ('n_rm_q', 'n_rm_rows', 'rm_rows_sha', 'n_rm_q_by_kind')), 'rm の行が B3me_r*_h* と違う'
    assert set(ie['n_rm_q_by_kind']) == {'rmc2an', 'rmc2bn', 'rmc2be'} and ie['t_layer'] == {'C2b': 0.25}
    dc = {k: J['B3mc']['n_rm_q_by_kind'][k] - ie['n_rm_q_by_kind'].get(k, 0) for k in J['B3mc']['n_rm_q_by_kind']}
    assert {k: v for k, v in dc.items() if v} .keys() == {'rmc1n', 'rmc1e'} and J['B3mc']['n_rm_q'] - ie['n_rm_q'] == dc['rmc1n'] + dc['rmc1e']
    dn = {k: ie['n_rm_q_by_kind'][k] - J['B3mn']['n_rm_q_by_kind'].get(k, 0) for k in ie['n_rm_q_by_kind']}
    assert {k: v for k, v in dn.items() if v}.keys() == {'rmc2be'} and ie['n_rm_q'] - J['B3mn']['n_rm_q'] == dn['rmc2be']
    rows = dict(n_h_q=ie['n_h_q'], n_np_q=ie['n_np_q'], n_hx_q=ie['n_hx_q'], n_rm_q=ie['n_rm_q'], n_rm_rows=ie['n_rm_rows'], n_rm_q_by_kind=ie['n_rm_q_by_kind'],
                rule='hx・np・H は B2_full と同じ、rm の行は B3me_r*_h* (10 本) と同じ、B3mc_full − B3me_full = rmc1n + rmc1e (C1 の群)、B3me_full − B3mn_full = rmc2be (enveda-180 の C2b の群)', pass_=True)
    log('学習の行の数', 'pass')
    # θ: 自分の H の OOF の q50 の規則 (stage_final_theta と同じ)。B2_full で final_theta.json と一致を先に
    S2.set_partner(XR.E1W_R)
    t2 = FX.theta_of(os.path.join(FB.OUTF, 'arms', 'B2_full', 'oof.pkl'))
    assert t2['theta_sel'] == TJ['arms']['B2_full']['theta_sel'] and abs(t2['theta_value'] - TJ['arms']['B2_full']['theta']) < 1e-12, 'identity: B2_full の θ'
    S2.set_partner(XR.E1W_R)
    te = FX.theta_of(os.path.join(FB.OUTF, 'arms', 'B3me_full', 'oof.pkl'))
    js = json.load(open(os.path.join(EV4, 'arms', 'B3me_full.json')))
    th = dict(theta_sel=te['theta_sel'], theta=te['theta_value'], theta_rule_value=te['theta_rule_value'], theta_q50=te['theta_q50'], fallback=te['theta_fallback'],
              n_trees=js['n_trees'], n_trees_by_fold=js['n_trees_by_fold'], models=js['models'],
              note='守りなしの d (off) には θ は効かない。final_theta.json は上書きしない作りなのでここに記録')
    # 窓 (s4_g3p と同じ)
    S2.set_partner(XR.E1W_R)
    LANES = SS2.G3L + ['mb32']
    FB.bind('B2', out=FB.OUTF, ev=FB.EV4D)
    feats, _ = FA.feats_mono()
    base = FB._lf0(feats[:-1]); W = {}
    for l in LANES:
        Wm = pd.read_parquet(os.path.join(XR.E1W_R, f'{l}_w.parquet')); Ws = pd.read_parquet(os.path.join(SS2.P145W, f'{l}_rs_w.parquet'))
        K = pd.read_parquet(os.path.join(FX.F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key'])
        for Wd in (Wm, Ws):
            Wd['molecule_id'] = Wd.molecule_id.astype(str)
            assert len(Wd) == len(K) == len(base[l]) and (Wd.molecule_id.values == K.molecule_id.astype(str).values).all() and (Wd.key.values == K.key.values).all()
        W[l] = dict(stk_m=FB.stk_q(Wm), stk_s=FB.stk_q(Ws))
    rng = np.random.default_rng(147)
    res = dict(prop='PROP-147', id='p147-bshape (G3′ d、B3me_full)', rule='addenda p147-rule-bshape (2 版) の estimator.g3p。s4_g3p.py と同じ計算',
               train_rows=rows, theta=th, arms={})
    for st in ('B2', 'B3mc', 'B3me'):
        nm = f'{st}_full'
        TH = TJ['arms'][nm]['theta'] if nm in TJ['arms'] else th['theta']
        res['arms'][nm] = g3p_arm(nm, st, float(TH), W, base, rng, LANES)
        if nm in G0['arms']:
            for g in ('on', 'off'):
                assert abs(res['arms'][nm]['mm2a_pooled'][g]['pt'] - G0['arms'][nm]['mm2a_pooled'][g]['pt']) <= TOL_R, ('identity 外れ g3p (値は出さない)', nm, g)
        log('G3′', nm, 'ident', res['arms'][nm]['ident_saved_pred_maxabs'])
    a = res['arms']['B3me_full']
    for g in ('on', 'off'):
        pt = a['mm2a_pooled'][g]['pt']
        a[f'verdict_{g}'] = 'block' if pt <= -0.010 else ('needs_fix' if abs(pt) >= 0.005 or abs(G0['mm2a_window_smd']) >= 0.2 else 'ok')
    res['identity'] = dict(rule='B2_full の θ が final_theta.json と一致、B2_full・B3mc_full の d の点 (on・off) が g3p_final.json と 5e-6、当て直しの raw が保存の pred と < 1e-9', pass_=True)
    res['note'] = 'verdict_* は p147-rule-g3p・lb4 の線の当て (提出の配線の線、形の選びの線にしない)。needs_fix に当たらず義務が外れることを、その形を採る理由に数えない (rule の obligation_not_a_reason)'
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('g3p 書いた', pj)


# ---------------------------------------------------------------- 1 表
def stage_table():
    pj = os.path.join(OUT, 'table.json')
    P = json.load(open(os.path.join(OUT, 'pairs.json')))['pairs']
    G = json.load(open(os.path.join(OUT, 'guards.json')))['pairs']
    D = json.load(open(os.path.join(OUT, 'dw.json')))['pairs']
    Q = json.load(open(os.path.join(OUT, 'g3p_b3me.json')))['arms']
    LB = {'B2': 0.401, 'B3mc': 0.403, 'A': 0.401}
    gd = {'B2': Q['B2_full']['mm2a_pooled']['off'], 'B3me': Q['B3me_full']['mm2a_pooled']['off'], 'B3mc': Q['B3mc_full']['mm2a_pooled']['off']}
    NEWCOLS = ('B3meoff-Aon', 'B3meoff-B3mcoff', 'B3meoff-B2off')

    def ci(x, lo='lo', hi='hi'):
        return dict(pt=x['pt'], ci=[x[lo], x[hi]])
    tab = {}
    for k, (a, va, b, vb) in COLS.items():
        new = k in NEWCOLS
        mk = (lambda: '新' if new else '既')
        c = {}
        c['D_EV1^x'] = dict(**ci(P[k]['D_EV1x']), mark='既')
        c['MM2-A'] = dict(**ci(G[k]['MM2-A']), ci_split=G[k]['MM2-A']['ci_split'], moved=G[k]['MM2-A']['moved'], mark=mk())
        c['D_EV1^w'] = dict(pt=D[k]['Dw']['pt'], ci=[D[k]['Dw']['lo_s'], D[k]['Dw']['hi_s']], mark=mk())
        c['EV1.C1'] = dict(**ci(P[k]['C1']), mark=mk())
        c['np 241'] = dict(**ci(P[k]['np']), mark=mk())
        c['C2a'] = dict(**ci(P[k]['C2a']), mark=mk())
        c['C2b'] = dict(**ci(P[k]['C2b']), mark=mk())
        c['E180 兄弟なし'] = dict(**ci(G[k]['E180_nosib']), ci_split=G[k]['E180_nosib']['ci_split'], moved=G[k]['E180_nosib']['moved'], n=G[k]['E180_nosib']['n'], mark=mk())
        if b == 'A':
            c['G3′ d'] = dict(pt=gd[a]['pt'], ci=gd[a]['ci95'], mark=mk(), what=f'{a}_full の守りなしの d (A+守り は stk を持たない)')
        else:
            c['G3′ d'] = dict(pt=round(gd[a]['pt'] - gd[b]['pt'], 5), ci=None, mark=mk(), what=f'{a}_full の d − {b}_full の d (点の差、CI なし)')
        la, lb_ = LB.get(a), LB.get(b if vb == 'off' or b == 'A' else None)
        c['LB'] = dict(pt=round(la - lb_, 3) if la is not None and lb_ is not None else None, mark='既' if la is not None and lb_ is not None else 'LB なし')
        if k == MAINC:
            c['EV1.C1']['mark'] = '新 (大半は既: 守りつきの B3me − B3mc +0.0115)'
            c['np 241']['mark'] = '新 (大半は既: 守りつきの B3me − B3mc +0.0181)'
        tab[k] = c
    # 主の列の分け (見えた守りつきの差 + B3me の off − on − B3mc の off − on)
    S3 = json.load(open(os.path.join(EVR, 'p147-s3/score.json')))['pairs']
    split_main = {c: dict(seen_on=round(-S3['B3mc-B3me']['on'][cc]['pt'], 5), new_B3me_offon=P['B3me:off-on'][cc]['pt'],
                          seen_B3mc_offon=S3['B3mc:off-on'][cc]['pt'])
                  for c, cc in (('D_EV1^x', 'D_EV1x'), ('EV1.C1', 'C1'), ('np 241', 'np'), ('C2a', 'C2a'), ('C2b', 'C2b'))}
    res = dict(prop='PROP-147', id='p147-bshape (判断メモの欄ごとの 1 表)', rule='addenda p147-rule-bshape (2 版)、記述の読み。推奨は書かない',
               sign='列は a − b。主の列 B3meoff − B3mcoff は正 = B3me 守りなしが良い (レビュー R10)',
               marks='既 = 既に見た値 (主の D +0.0017、§6.5 の B2 守りなし・B3mc 守りなしの − A+守り の列、守りつきの段の差) の足し算か再計算で決まる。新 = 未見の B3me 守りなし − 守りつき に依る (レビュー C1)',
               ci_note=dict(ev1='EV1 の層は s = √(SE² + τ² + SD_split²/5)', guards='MM2-A・E180 兄弟なしの ci は分子の bootstrap だけ、ci_split は割りの間の sd を足した物。どちらも種の床 (τ) を持たず EV1 の CI より狭い側 (レビュー R8)',
                            dw='ZPOPW の lo_s・hi_s (τ 込み)', g3p='分子の bootstrap'),
               lb_note=['LB は 3 桁表示。0.002 の差は丸めで +0.000〜+0.004 の幅、public 124 分子で ≈ 0.25 分子分',
                        '4 本 (B2+守り・B2 守りなし・B3mn+守り・B3mc 守りなし) は土台・学習の大半・NB を共有して実効 ~1 回。欄の間の対の帯は ±0.014〜0.030',
                        'B3me 守りなしの空欄は「LB が無い」の意味で、劣るという意味ではない。LB を基本に B3me と B3mc を比べる材料は今は無い',
                        'B3mc 守りなし 0.403 は今の版 (段 4 の final_train の C) の値で、最終の学習の版で作り直す C の LB ではない'],
               e180_note=['E180 兄弟なしの得は test への移りの証拠ではなく、library (enveda-180 = 同じ所・同じ装置の合成品) への慣れでも出る (§7 の 4)',
                          '− B2 守りなし・− A+守り の列では、enveda-180 の C2b を学習に持つ B3me・B3mc に有利に出やすい。主の列 (B3me − B3mc) は両方が enveda-180 の C2b を学習に持つので偏りの大半は打ち消し合い、「C1 の群を足すと E180 兄弟なしでどう動くか」の読みになる (レビュー R9)'],
               mm2a_note='守りつきの段の差 B3me − B3mn の MM2-A は −0.0074 (B3mc − B3me は +0.0081): +e の段で既に library の照合で届く C1 で損をしている (レビュー R2)',
               g3p_note='G3′ d は提出の配線の線 (点 <= −0.010 で出さない、|d| >= 0.005 で needs_fix)。ある形が needs_fix に当たらず水準合わせの義務が外れることを、その形を採る理由に数えない (rule の obligation_not_a_reason)',
               table=tab, main_split=split_main)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=float)
    log('table 書いた', pj)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['ev1', 'guards', 'dw', 'g3p', 'table'])
    a = ap.parse_args()
    dict(ev1=stage_ev1, guards=stage_guards, dw=stage_dw, g3p=stage_g3p, table=stage_table)[a.stage]()
