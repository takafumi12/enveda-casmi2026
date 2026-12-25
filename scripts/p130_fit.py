"""PROP-130 の規則の段 (rules.json) と段 2 (.venv、CPU)。p128_fit の器 (train・mono_vec・thin_ranker_oof・ranked_oof) を
H ∪ J の表に向けて再利用する。H は p123_fit.h_table (δ の表 = p128/feat) のまま、J は p130/feat/{j_alt,j_e180,j_np} と
p128/feat/{j_c1x,j_c1np} に p130/q/questions.parquet の旗・split の cid・f を付ける。
  --stage rule : panel の点 (9 lane・J-c1np・tims300 の順位・RR) を見る前に固定する物 → experiments/evidence/p130-rule/rules.json (上書き禁止)
                 腕ごとの問い・木の数 (rules_pre_v4 の trees: seed 7・H ∪ J の f の 5 割りの早期停止の中央値、δ は 251 のまま)・
                 δ_J の H ∪ J の OOF (8 seed、割りごとの早期停止) → θ の格子 (J (c2) の e_pos = 0 を assert)・予測の登録し直し
                 (P4 = 0.158·ΔH_C2b、ΔH は H の jsib07 なしの層の δ_J − δ の OOF の差、δ の OOF は p128/fit/oof.pkl)。
                 分子ごとの OOF は data/processed/p130/fit/ (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p130_fit.py --stage rule
"""
import argparse, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_fit as F8  # noqa: E402  (P.FEAT120・P.FEATC を p128/feat に向ける)
P = F8.P

PR = P.PR
EVR = os.environ.get('P130_EVR', os.path.join(ROOT, 'experiments/evidence/p130-rule'))
OUT = os.environ.get('P130_OUT', os.path.join(PR, 'p130/fit'))
SMOKE = os.environ.get('P130_SMOKE') == '1'       # 試し: 問いを 1/8 に・seed 2 本 (P130_EVR・P130_OUT を scratchpad に)
SEEDS8 = [7, 17] if SMOKE else P.SEEDS8
JSRC = {'j_alt': 'p130/feat/j_alt', 'j_e180': 'p130/feat/j_e180', 'j_np': 'p130/feat/j_np',
        'j_c1x': 'p128/feat/j_c1x', 'j_c1np': 'p128/feat/j_c1np'}
GLICE8 = ['gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'gl_mrank', 'gl_mgap', 'ice_mrank', 'ice_mgap']   # δ_Jm で MSG の内を欠けに
KEEP = ['qid', 'molecule_id', 'lane', 'layer', 'cid', 'f', 'y', 'mkey', 'key', 'e1_rank', 'e1_raw', 'smiles']   # A_a_rank は F_D に在る
T0 = time.time()


def log(*a):
    print(f'[p130 fit {time.time()-T0:.0f}s]', *a, flush=True)


def half10(cid):
    return zlib.crc32(str(cid).encode()) % 10 % 2 == 0


def j_table(F_D):
    """J の 5 set を 1 つの表に。旗は questions.parquet、j_c1np (問いの表に無い) は同じ分子の j_np の cid"""
    Q = pd.read_parquet(os.path.join(PR, 'p130/q/questions.parquet'))
    Q['molecule_id'] = Q.molecule_id.astype(str)
    assert (Q.f == Q.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)).all(), 'H4: J の f が crc32(cid) % 5 でない'
    dec = Q.inset & ~Q.msg_in & ~Q.lane_ov & ~Q.h085 & ~Q.pc_truth
    nj = Q.set != 'j_np'                                              # J-np は学習外の副 (keep 0 が定義)
    assert (Q.keep[nj] == dec[nj]).all() and not Q.keep[~nj].any(), ('keep の分解が合わない', int((Q.keep != dec)[nj].sum()))
    Q['extra_m'] = Q.inset & Q.msg_in & ~Q.lane_ov & ~Q.h085 & ~Q.pc_truth & ~Q.h8 & Q.set.isin(['j_alt', 'j_c1x', 'j_e180'])
    out = []
    for s, f in JSRC.items():
        T = pd.read_parquet(os.path.join(PR, f + '.parquet'))
        T['molecule_id'] = T.molecule_id.astype(str)
        if 'qid' in T.columns:
            assert (T.qid == s + ':' + T.molecule_id).all(), (s, 'qid の表記')
        T['qid'] = s + ':' + T.molecule_id; T['lane'] = s
        if s == 'j_c1np':
            q = Q[Q.set == 'j_np'].set_index('molecule_id')
            assert T.molecule_id.isin(q.index).all(), 'j_c1np の分子が j_np に居ない'
            T['layer'] = 'C1'; T['cid'] = T.molecule_id.map(q.cid)
            T['f'] = T.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)
            for c in ('main', 'desc_h8', 'extra_m', 'msg_in', 'inset'):
                T[c] = False
            T['inset'] = T.qid.isin(set(T.qid[T.y]))
            T['np_b'] = T.inset
        else:
            q = Q[Q.set == s].set_index('molecule_id')
            assert T.molecule_id.isin(q.index).all(), (s, '表の分子が問いの表に居ない')
            for c in ('layer', 'cid', 'f', 'main', 'desc_h8', 'extra_m', 'msg_in', 'inset'):
                T[c] = T.molecule_id.map(q[c]).values
            T['np_b'] = (s == 'j_np') & T.inset.astype(bool)
            # 問いの表で学習に使う問い (main・desc・extra) は全部表に居る
            for c in ('main', 'desc_h8', 'extra_m'):
                assert set(q.index[q[c]]) <= set(T.molecule_id), (s, c, '表に居ない問い')
        out.append(T[[c for c in KEEP + F_D if c in T.columns] + ['main', 'desc_h8', 'extra_m', 'msg_in', 'inset', 'np_b']])
    J = pd.concat(out, ignore_index=True)
    assert J.columns.is_unique
    for c in F_D:
        assert c in J.columns, ('J に列が無い', c)
    pos = set(J.qid[J.y])
    for c in ('main', 'desc_h8', 'extra_m', 'np_b'):
        J[c] = J[c].astype(bool)
        assert set(J.qid[J[c]]) <= pos, (c, '正解の行の無い問い')
    assert J.groupby('qid').y.sum().reindex(list(pos)).eq(1).all(), '正解は分子に 1 行'
    return J


def build():
    """H ∪ J の表と腕の問いの選択 (rule と run の段で共通)"""
    R8 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    F_D = R8['arms']['delta']['feats']; mv_d = R8['arms']['delta']['mono']
    assert len(F_D) == 150 and mv_d == F8.mono_vec(F_D)
    E1 = R8['features']['e1']; assert len(E1) == 121
    XH, baseH, cnt = P.h_table()
    assert sum(cnt.values()) == 1143 and cnt == R8['train']['queries']['base'], cnt
    S = pd.read_parquet(os.path.join(PR, 'p130/q/split.parquet'))
    sH = S[S.set.isin(['h', 'h_c1'])].set_index('qid')
    hq = XH.qid[baseH].unique()
    assert set(hq) == set(sH.index[sH.main]), 'H4: split の H の問いが h_table の base と違う'
    assert (XH.f[baseH] == XH.qid[baseH].map(sH.f)).all() and (XH.cid[baseH] == XH.qid[baseH].map(sH.cid)).all(), 'H4: H の割りが δ と違う'
    H = XH[baseH][[c for c in KEEP + F_D if c in XH.columns]].copy()
    for c in ('main', 'desc_h8'):
        H[c] = True
    for c in ('extra_m', 'msg_in', 'np_b'):
        H[c] = False
    H['inset'] = True; H['jsib07'] = H.qid.map(sH.jsib07).astype(bool)
    J = j_table(F_D)
    sJ = S.set_index('qid')
    J['jsib07'] = False; J['hsib07'] = J.qid.map(sJ.hsib07).fillna(False).astype(bool); H['hsib07'] = False
    rel_diff = 'J の表は p128 の lane の表と同じく保存の値のまま (rel の列は F_D に無い)'
    X = pd.concat([H, J], ignore_index=True)
    assert X.groupby('cid').f.nunique().max() == 1
    # H と J の割りは同じ番号で 1 つの割りに。同じ構造 (metric key の正解) が別の割りに居ないか
    tk = X[X.y].assign(k=lambda d: d.mkey.fillna('#' + d.key)).groupby('k').f.nunique()
    n_key_multi_f = int((tk > 1).sum())
    if SMOKE:
        X = X[X.qid.map(lambda q: zlib.crc32(q.encode()) % 8) == 0].reset_index(drop=True)
    for c in F_D:
        assert np.isfinite(X[c].fillna(0).values).all(), ('無限の値', c)
    isH = X.lane.isin(['h', 'h_c1']).values
    isJ = ~isH
    jm = X.main.values & isJ
    sel = {
        'delta_J': isH | jm,
        'delta_Ja': isH | (jm & X.lane.isin(['j_alt', 'j_c1x']).values),
        'delta_Jc2': isH | (jm & X.lane.isin(['j_alt', 'j_e180']).values),
        'delta_J_h8': isH | (X.desc_h8.values & isJ),
        'delta_Je_half': isH | (jm & (X.lane.isin(['j_alt', 'j_c1x']).values | X.cid.map(half10).values)),
        'delta_J_half': isH | (jm & X.cid.map(half10).values),
        'delta_Jm': isH | jm | X.extra_m.values,
        'delta_JmB': isH | jm | X.extra_m.values | X.np_b.values,
    }
    msk = (X.extra_m | ((X.np_b) & X.msg_in)).values
    Xm = X.copy(); Xm.loc[msk, GLICE8] = np.nan                     # δ_Jm・δ_JmB′: MSG の内の J の GL/ICE 由来 8 列を欠けに
    assert not (X.msg_in.values & sel['delta_J'] & isJ).any(), 'H5: MSG の内の J が主の学習に居る'
    return dict(R8=R8, F_D=F_D, mv_d=mv_d, E1=E1, X=X, Xm=Xm, sel=sel, isH=isH, isJ=isJ, n_key_multi_f=n_key_multi_f, rel_diff=rel_diff)


def stage_rule():
    os.makedirs(EVR, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    p = os.path.join(EVR, 'rules.json')
    assert not os.path.exists(p), f'{p} は書き済み (上書きしない)'
    assert SMOKE or 'scratchpad' not in EVR
    B = build()
    R8, F_D, mv_d, E1, X, Xm, sel, isH, isJ = (B[k] for k in ('R8', 'F_D', 'mv_d', 'E1', 'X', 'Xm', 'sel', 'isH', 'isJ'))
    n_key_multi_f, rel_diff = B['n_key_multi_f'], B['rel_diff']
    qcount = {a: {ly: int(n) for ly, n in X[s].groupby('layer').qid.nunique().items()} for a, s in sel.items()}
    qcount_src = {a: {l: int(n) for l, n in X[s].groupby('lane').qid.nunique().items()} for a, s in sel.items()}
    log('問い', json.dumps(qcount, ensure_ascii=False))
    if not SMOKE:
        assert qcount['delta_J'] == {'C1': 349, 'C2a': 1008, 'C2b': 1678}, qcount['delta_J']
    # 木の数 (seed 7・H ∪ J の f の 5 割りの早期停止の中央値、評価の行は外した割りのその腕の問い)
    trees = {}

    def ntrees(T, feats, mv):
        nb = []
        for k in range(5):
            bst = F8.train(T[T.f != k], feats, mv, SEEDS8[0], None, V=T[T.f == k])
            nb.append(int(bst.best_iteration))
        return dict(n_trees=int(np.median(nb)), n_trees_by_fold=nb, spread=float(max(nb) / max(min(nb), 1)))
    for a, s in sel.items():
        src = Xm if a in ('delta_Jm', 'delta_JmB') else X
        trees[a] = ntrees(src[s].reset_index(drop=True), F_D, mv_d)
        log('trees', a, trees[a])
    trees['delta_J_251'] = dict(n_trees=251, rule='δ_J と同じ問い、木 251 に固定')
    trees['delta'] = dict(n_trees=R8['arms']['delta']['n_trees'], rule='p128-rule の保存の値 (学び直さない)')
    assert SMOKE or trees['delta']['n_trees'] == 251
    # δ_thin_J: e1 の点 (A の集合の窓で学び直す ranker) を H ∪ J の主の問いで、C の木は thin の 26 列で
    bJ = pd.Series(sel['delta_J'], index=X.index)
    raw_thin, thin = F8.thin_ranker_oof(X, bJ, E1)
    Xt = F8.thin_cols(X, raw_thin, 'qid')
    F_TH = F8.COMMON + F8.THIN3
    trees['delta_thin_J'] = ntrees(Xt[sel['delta_J']].reset_index(drop=True), F_TH, F8.mono_vec(F_TH))
    log('trees delta_thin_J', trees['delta_thin_J'])
    # δ_J の H ∪ J の OOF (8 seed、割りごとの早期停止)
    T = X[sel['delta_J']].reset_index(drop=True)
    oof = {}
    for sd in SEEDS8:
        pr_, rw_ = np.full(len(X), np.nan), np.full(len(X), np.nan)
        for k in range(5):
            bst = F8.train(T[T.f != k], F_D, mv_d, sd, None, V=T[T.f == k])
            ev = X.index[sel['delta_J'] & (X.f == k).values]
            pr_[ev] = bst.predict(X.loc[ev, F_D], num_iteration=bst.best_iteration)
            rw_[ev] = bst.predict(X.loc[ev, F_D], num_iteration=bst.best_iteration, raw_score=True)
        oof[sd] = (pr_, rw_)
        log('oof', sd)
    pickle.dump(dict(oof=oof, qid=X.qid.values, sel=sel, raw_thin=raw_thin), open(os.path.join(OUT, 'oof.pkl'), 'wb'))
    # δ の H の OOF (p128/fit/oof.pkl、同じ H の割り) との差: 予測の登録し直しの入力 (H の行だけ、J は見ない)
    o8 = pickle.load(open(os.path.join(PR, 'p128/fit/oof.pkl'), 'rb'))
    bH = pd.Series(isH, index=X.index)
    nH = int(isH.sum())
    if not SMOKE:
        assert (o8['qid'][o8['base']] == X.qid.values[:nH]).all(), 'H の行の並びが p128 の oof と違う'
    qH = {}
    for sd in SEEDS8:
        pJ = pd.Series(oof[sd][0], index=X.index)
        p8 = np.full(len(X), np.nan)
        if not SMOKE:
            p8[:nH] = o8['oof']['delta'][sd][0][o8['base']]
        qH[sd] = (P.qrr(X, pJ, bH), P.qrr(X, pd.Series(p8, index=X.index), bH))
    lay = X[isH].drop_duplicates('qid').set_index('qid')
    dH, Dm = {}, {}
    for ly in ('C1', 'C2a', 'C2b'):
        for tag, m in (('nosib', ~lay.jsib07), ('all', lay.jsib07 | ~lay.jsib07)):
            qs = lay.index[(lay.layer == ly) & m]
            d = np.stack([(qH[sd][0][qs] - qH[sd][1][qs]).values for sd in SEEDS8])
            if tag == 'nosib':
                Dm[ly] = d
            dH[f'{ly}_{tag}'] = P.boot_ci(d, seed=1)
    log('H の OOF の δ_J − δ', json.dumps(dH, default=float))
    # 予測 (rules_pre_v4 の forecast)
    sb = 0.158
    db = Dm['C2b'].mean(0)
    se_b = float(dH['C2b_nosib']['s'])                              # 問いの bootstrap と τ (P.boot_ci)
    P4c = sb * float(db.mean()); P4h = max(0.0095, 1.96 * sb * se_b)
    P2 = dict(d=0.0, lo=-0.02, hi=0.02, reading='K0a ≤ +0.03 → 起案のまま。C1 の傾きは p123-s0 で見込みに入れない (記述も無し)')
    P3 = dict(d=0.0, lo=-0.03, hi=0.04, desc_s_dH=1.218 * float(Dm['C2a'].mean()), reading='K0b の C2a は読めない → 中心 0')
    P4 = dict(d=P4c, lo=P4c - P4h, hi=P4c + P4h, slope=sb, dH=float(db.mean()), se_dH=se_b)
    P1c = 0.2 * P2['d'] + 0.3 * P3['d'] + 0.3 * P4['d']
    lo1 = P1c - np.sqrt(sum((w * (c['d'] - c['lo'])) ** 2 for w, c in ((0.2, P2), (0.3, P3), (0.3, P4))))
    hi1 = P1c + np.sqrt(sum((w * (c['hi'] - c['d'])) ** 2 for w, c in ((0.2, P2), (0.3, P3), (0.3, P4))))
    P5 = dict(d=-0.01, lo=-0.05, hi=0.03)
    P6c = 0.2 * P5['d'] + 0.3 * P3['d'] + 0.3 * P4['d']
    lo6 = P6c - np.sqrt(sum((w * (c['d'] - c['lo'])) ** 2 for w, c in ((0.2, P5), (0.3, P3), (0.3, P4))))
    hi6 = P6c + np.sqrt(sum((w * (c['hi'] - c['d'])) ** 2 for w, c in ((0.2, P5), (0.3, P3), (0.3, P4))))
    from scipy.stats import norm
    rowp = {}
    for s in (0.006, 0.010):
        r1 = float(1 - norm.cdf((max(0.004, 1.96 * s) - P1c) / s)); r3 = float(norm.cdf((-1.96 * s - P1c) / s))
        rowp[str(s)] = dict(row1=r1, row3=r3, row2=1 - r1 - r3)
    fc = dict(P1=dict(d=P1c, lo=float(lo1), hi=float(hi1), formula='0.2·P2 + 0.3·P3 + 0.3·P4、半幅は √Σ(重み × 半幅)² (側ごと)'),
              P2=P2, P3=P3, P4=P4, P5=dict(**P5, reading='K0a ≤ +0.03 → 起案のまま'), P6=dict(d=P6c, lo=float(lo6), hi=float(hi6)),
              row_prob=rowp, others='P7〜P14 は起案のまま (§3.2)。P12 は段 2 のまとめた C の再生で', dH=dH)
    log('forecast P1', fc['P1'], 'P4', P4)
    # θ の格子: δ_J の H ∪ J の OOF のまとめた C の gap (e_pos ≥ 2)
    pm = np.mean([oof[sd][0] for sd in SEEDS8], 0); rm = np.mean([oof[sd][1] for sd in SEEDS8], 0)
    Rr, info = F8.ranked_oof(X, bJ, pm, rm)
    jc2 = [q for q in info.index if q.split(':')[0] in ('j_alt', 'j_e180')]
    assert (info.loc[jc2, 'e_pos'] == 0).all(), 'J (c2) で e_pos ≠ 0 (e1_rank が在る)'
    g = info.gap[(info.e_pos >= 2) & info.gap.notna()]
    src_of = pd.Series([q.split(':')[0] for q in g.index], index=g.index)
    qv = {f'q{int(q*100)}': float(np.quantile(g, q)) for q in (0.25, 0.5, 0.75, 0.9)}
    grid = [0.0, qv['q25'], qv['q50'], qv['q75'], qv['q90'], float('inf')]
    th = dict(grid=grid, labels=['0', 'q25', 'q50', 'q75', 'q90', 'inf'], quantiles=qv, n_q_epos_ge2=int(len(g)),
              n_q_epos_ge2_by_src={k: int(v) for k, v in src_of.value_counts().items()}, n_q=int(len(info)), n_q_jc2_epos0=len(jc2),
              source='δ_J の H ∪ J の OOF のまとめた C (8 seed の確率・raw の平均)', delta_theta=R8['theta']['grid'],
              delta_theta_rule='δ+守りの θ は p128 の選んだ値のまま (選び直さない)',
              choose='選ぶ半分 (p128 の half_of) の (δ_J+守り − δ_J) の D3_tt′ が最大の θ (同点は小さい θ)。D3_tt′ = 0.2·J-c1np + 0.3·C2a + 0.3·C2b',
              guard_jc2='J (c2) の OOF・J-np(c2) では δ_J+守り = δ_J (e1_rank が全部 NaN、段 2 で全分子一致を assert)')
    log('θ の格子', grid, th['n_q_epos_ge2_by_src'])
    R_ = dict(
        smoke=SMOKE, prop='PROP-130', stage='p130-rule', frozen_before='δ_J 等の panel の点 (9 lane・J-c1np・J-np(c2)・tims300 の順位・RR) を見る前',
        created=time.strftime('%Y-%m-%d %H:%M'), rules_pre=['rules_pre.json', 'rules_pre_v2.json', 'rules_pre_v3.json', 'rules_pre_v4.json', 'rules_pre_v5.json'],
        features=dict(delta=F_D, n=len(F_D), mono=mv_d, thin=F_TH, glice8_masked_in_Jm=GLICE8, src='p128-rule の arms.delta のまま'),
        arms={a: dict(**trees[a], queries=qcount.get(a), queries_by_src=qcount_src.get(a)) for a in trees},
        arm_defs=dict(delta_J='主: H + J の主 (keep ∧ ¬h8: J-alt (c2)・J-e180 (c2)・J-c1x (c1))', delta_Ja='H + J-alt (c2) + J-c1x (c1) の主',
                      delta_Jc2='H + J-alt (c2) + J-e180 (c2) の主', delta_J_h8='記述: H8 の読み替え (J-c1x の 38 問いを戻す、C1 137)',
                      delta_Je_half='δ_Ja + J-e180 の半分 (cid の crc32 % 10 が偶数)', delta_J_half='H + J の主の半分 (cid の crc32 % 10 が偶数)',
                      delta_Jm='δ_J + MSG の内の J (keep の他の除外は通る、¬h8)、GL/ICE 由来 8 列を欠けに',
                      delta_JmB='δ_Jm + J-np (c2) 245 + J-c1np (c1) (jnp_c1 と同じ分子 = 学習内になる、記述)',
                      delta_J_251='δ_J と同じ問い・木 251', delta_thin_J='δ_thin の 26 列、e1 の点は H ∪ J の主で学び直す ranker の OOF',
                      delta='PROP-128 の保存の ranks (木 251)'),
        thin=thin, split=dict(h='p123_fit.h_table の cid・f (split.parquet と一致を assert)', j='questions.parquet の cid・f (crc32 % 5 を assert)',
                              n_key_multi_f=n_key_multi_f, rel_recheck_maxdiff=rel_diff),
        train=dict(weights='C1 0.25・C2a 0.375・C2b 0.375 (問いに等しく、行数で割る、p123_fit.weights)', seeds=SEEDS8, params='p117-rule の lgbm',
                   n_trees_rule='seed 7・H ∪ J の f の 5 割り、早期停止 (100) の best_iteration の中央値、腕ごと'),
        forecast=fc, theta=th,
        lines=dict(main='δ_J − δ の D3 (9 lane)。s = √(SE_boot² + τ²)', row1='点 ≥ +0.004 かつ下端 > 0 → positive (local)',
                   row3='上端 < 0 → rejected (local)、LB に出さない', row2='他 → tie (local)、LB に出す'),
        lb_arm=json.load(open(os.path.join(EVR, 'rules_pre.json')))['lb_arm_and_candidate_weight'] if not SMOKE else None,
        d_handoff=dict(j_tables={s: f'data/processed/{f}.parquet' for s, f in JSRC.items()}, questions='data/processed/p130/q/questions.parquet',
                       split='data/processed/p130/q/split.parquet', ranks='data/processed/p130/pred/ranks.pkl (段 2)', oof='data/processed/p130/fit/oof.pkl'),
    )
    json.dump(R_, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('rules.json を書いた', p)


# ---------------------------------------------------------------- 段 2
ARMS_RUN = ['delta', 'delta_J', 'delta_Ja', 'delta_Jc2', 'delta_J_h8', 'delta_Je_half', 'delta_J_half', 'delta_Jm', 'delta_JmB',
            'delta_J_251', 'delta_thin_J']
SETS_EVAL = F8.LANES9 + ['j_c1np', 'j_c1x', 'j_np', 'tims300']      # 全腕で採点
SETS_XR = ['j_alt', 'j_e180']                                       # δ だけ採点 (交差の読みの相手、δ_J は rule の段の OOF)
SET_SRC = dict(**{l: f'p128/feat/{l}' for l in F8.LANES9 + ['j_c1np', 'j_c1x']}, j_np='p130/feat/j_np', tims300='p130/feat/tims300',
               j_alt='p130/feat/j_alt', j_e180='p130/feat/j_e180')
ENS_ARMS = ['delta', 'delta_J', 'delta_Ja']                         # まとめた C (8 seed の確率・raw の平均) も作る
BINS = [(1, 1, '1'), (2, 3, '2-3'), (4, 10, '4-10'), (11, 25, '11-25')]


def FT_rr(r):
    return F8.FT.rr(r)


def rbin(r):
    for lo, hi, nm in BINS:
        if lo <= r <= hi:
            return nm
    return 'out'


def h1_mismatch(ref, d, sets):
    """保存の δ の順位 (25 以内の正解だけ在る辞書) と学び直しの順位を、両方に在る set で key ごとに比べる"""
    L = {k[0] for k in ref} & set(sets)
    a = {k: v for k, v in ref.items() if k[0] in L}
    b = {k: v for k, v in d.items() if k[0] in L}
    return len(set(a) | set(b)), int(sum(a.get(k, 0) != b.get(k, 0) for k in set(a) | set(b)))


def pc2_marker(X, rows_by_arm, FJ, F_D):
    """論点 7 (iii): C の 150 列の分子単位の集約で層 (C1 vs C2) の判別器を各腕の学習の問いで学び (層の重み、3 seed、K0a の型)、
    jnp_c1・J-c1np の P(C2) = 1 − P(C1) を腕どうしで比べる"""
    import lightgbm as lgb
    NW = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    pr = lambda sd: dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,  # noqa: E731
                         bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1, num_threads=NW)
    AJ = {}
    for l, F in FJ.items():
        G = F.copy(); G['qid'] = G.molecule_id; G['layer'] = 'C1'; G['f'] = -1
        AJ[l], _ = P.agg_feats(G, pd.Series(True, index=G.index), F_D)
    out, PJ = {}, {}
    for a, rows in rows_by_arm.items():
        A, meta = P.agg_feats(X, pd.Series(rows, index=X.index), F_D)
        y = (meta.layer == 'C1').values
        w = P.weights(pd.DataFrame(dict(qid=meta.index.values, layer=meta.layer.values)))
        ms = [lgb.train(pr(sd), lgb.Dataset(A, y.astype(int), weight=w), num_boost_round=200) for sd in (7, 17, 27)]
        PJ[a] = {l: pd.Series(np.mean([1 - m.predict(AJ[l][A.columns]) for m in ms], 0), index=AJ[l].index) for l in AJ}
        out[a] = dict(n_q=int(len(A)), n_c1=int(y.sum()), **{l: float(PJ[a][l].mean()) for l in AJ})
    a0, a1 = list(rows_by_arm)
    for l in AJ:
        d = (PJ[a1][l] - PJ[a0][l].reindex(PJ[a1][l].index)).values
        mu, b = F8.bdiff(d, 20261106)
        out[f'{a1}-{a0}_{l}'] = dict(d=mu, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(d)))
    return out


def stage_run():
    """段 2: 10 腕 (+ δ の学び直し = H1) × 8 seed を各腕の問い全体で学び、9 lane・J-c1np・J-c1x・J-np(c2)・tims300 を採点 →
    experiments/evidence/p130-s1/s1.json、順位は data/processed/p130/pred/ranks.pkl (PROP-129 の段 4 = D に渡す)"""
    import p119_score as PS
    R = json.load(open(os.path.join(EVR, 'rules.json')))
    assert not R['smoke'], 'rules.json が smoke のもの'
    EVS = os.environ.get('P130_EVS', os.path.join(ROOT, 'experiments/evidence/p130-s1'))
    PRED = os.path.join(OUT if SMOKE else os.path.join(PR, 'p130'), 'pred')
    assert SMOKE or 'scratchpad' not in EVS
    os.makedirs(EVS, exist_ok=True); os.makedirs(PRED, exist_ok=True)
    ps1 = os.path.join(EVS, 's1.json')
    assert not os.path.exists(ps1), f'{ps1} は書き済み (上書きしない)'
    B = build()
    F_D, mv_d, E1, X, Xm, sel, isH = (B[k] for k in ('F_D', 'mv_d', 'E1', 'X', 'Xm', 'sel', 'isH'))
    assert F_D == R['features']['delta'] and mv_d == R['features']['mono']
    o = pickle.load(open(os.path.join(PR, 'p130/fit/oof.pkl'), 'rb'))
    if not SMOKE:
        assert (o['qid'] == X.qid.values).all(), 'oof.pkl の行の並びが表と違う'
        for a in sel:
            assert (o['sel'][a] == sel[a]).all(), ('腕の問いが rule の段と違う', a)
        raw_thin = o['raw_thin']
    else:
        raw_thin = np.zeros(len(X))
    Xt = F8.thin_cols(X, raw_thin, 'qid')
    F_TH = R['features']['thin']
    assert F_TH == F8.COMMON + F8.THIN3
    # ---- 採点の表
    FL = {}
    for l in SETS_EVAL + SETS_XR:
        F = pd.read_parquet(os.path.join(PR, SET_SRC[l] + '.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), (l, '正解の行が 0')
        for c in F_D:
            assert c in F.columns, (l, c)
        if l in SETS_XR:                                             # 交差の読みは δ_J の主の問い (OOF が在る分子) だけ
            mq = set(X.molecule_id[(X.lane == l).values & sel['delta_J']])
            F = F[F.molecule_id.isin(mq)].reset_index(drop=True)
            assert F.molecule_id.nunique() == len(mq), (l, '主の問いが表に居ない')
        FL[l] = F
    assert FL['tims300'].molecule_id.nunique() == 300
    # δ_thin_J の lane の e1 の点: H ∪ J の主の全体で学んだ ranker (rules の木の数・4 seed の raw の平均)
    Tb = X[sel['delta_J']].reset_index(drop=True)
    tb = [F8.train(Tb, E1, [0] * len(E1), sd, R['thin']['n_trees']) for sd in R['thin']['seeds']]
    FLt = {l: F8.thin_cols(FL[l], np.mean([b.predict(FL[l][E1], raw_score=True) for b in tb], 0), 'molecule_id') for l in SETS_EVAL}
    log('thin ranker 済み')
    gridJ = R['theta']['grid']; TL = R['theta']['labels']
    s128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1/s1.json')))['guard']
    gridD = R['theta']['delta_theta']; iD = TL.index(s128['theta_sel'])
    assert abs(gridD[iD] - s128['theta_value']) < 1e-12
    rk128 = pickle.load(open(os.path.join(PR, 'p128/pred/ranks.pkl'), 'rb'))
    rk, GP, GF, ENS = {}, {}, {}, {}
    seeds = SEEDS8
    H1 = dict(n_keys=0, mismatch=0)
    for a in ARMS_RUN:
        n = R['arms'][a]['n_trees']
        if a == 'delta':
            src, rows, feats = X, isH, F_D
        elif a == 'delta_thin_J':
            src, rows, feats = Xt, sel['delta_J'], F_TH
        else:
            src = Xm if a in ('delta_Jm', 'delta_JmB') else X
            rows, feats = sel['delta_J' if a == 'delta_J_251' else a], F_D
        mv = F8.mono_vec(feats)
        T = src[rows].reset_index(drop=True)
        FS = FLt if a == 'delta_thin_J' else FL
        sets = SETS_EVAL + (SETS_XR if a == 'delta' else [])
        acc = {l: [0.0, 0.0] for l in sets}
        for sd in seeds:
            bst = F8.train(T, feats, mv, sd, n)
            assert bst.current_iteration() == n
            d = {}
            for l in sets:
                F = FS[l]
                pr = bst.predict(F[feats])
                t = F8.FT.ranks(F, pr)
                d.update({(l, m): int(v) for m, v in t.items()})
                if a in ENS_ARMS:
                    rw = bst.predict(F[feats], raw_score=True)
                    acc[l][0] = acc[l][0] + pr / len(seeds); acc[l][1] = acc[l][1] + rw / len(seeds)
                    if a in ('delta', 'delta_J') and l in SETS_EVAL:
                        g = gridJ if a == 'delta_J' else [0.0, gridD[iD]]
                        mids, gp, gf = F8.guard_pos(F, pr, rw, g)
                        t0 = t.reindex(mids).fillna(0).astype(int).values
                        assert (gp[0] == t0).all(), ('H6: θ = 0 が腕と違う', a, l, sd)
                        if l == 'j_np':
                            assert all((gp[i] == t0).all() for i in gp), ('J (c2) で守りが動いた', a, l)
                        for i in range(len(g)):
                            GP[(a, i, sd, l)] = dict(zip(mids, gp[i])); GF[(a, i, sd, l)] = dict(zip(mids, gf[i]))
            rk[(a, sd)] = d
            if a == 'delta' and not SMOKE:                           # H1: 保存の δ の順位と全 lane 全分子一致
                nk, mm = h1_mismatch(rk128['rk'][('delta', sd)], d, SETS_EVAL)
                H1['n_keys'] += nk; H1['mismatch'] += mm
                assert H1['mismatch'] == 0 and nk > 0, ('H1: δ の学び直しが保存の順位と違う', sd, H1)
        if a in ENS_ARMS:
            ENS[a] = {}
            for l in sets:
                F = FS[l]
                t = F8.FT.ranks(F, acc[l][0])
                ENS[a].update({(l, m): int(v) for m, v in t.items()})
                if a in ('delta', 'delta_J') and l in SETS_EVAL:
                    g = gridJ if a == 'delta_J' else [0.0, gridD[iD]]
                    mids, gp, _ = F8.guard_pos(F, acc[l][0], acc[l][1], g)
                    ENS.setdefault(a + '_guard_all', {}).update({(i, l, m): int(v) for i in range(len(g)) for m, v in zip(mids, gp[i])})
                    if a == 'delta':
                        ENS.setdefault('delta+guard', {}).update({(l, m): int(v) for m, v in zip(mids, gp[1])})
        log(a, f'{len(seeds)} seed 済み', 'n_trees', n, '問い', int(T.qid.nunique()), 'H1' if a == 'delta' else '', H1 if a == 'delta' else '')
    pickle.dump(dict(rk=rk, GP=GP, GF=GF, ENS=ENS, gridJ=gridJ, gridD=[0.0, gridD[iD]], seeds=seeds,
                     qids={a: sorted(X.qid[isH if a == 'delta' else sel['delta_J' if a in ('delta_J_251', 'delta_thin_J') else a]].unique())
                           for a in ARMS_RUN},
                     mids={l: sorted(FL[l].molecule_id.unique()) for l in FL}), open(os.path.join(PRED, 'ranks.pkl'), 'wb'))
    log('ranks.pkl を書いた')
    res = dict(prop='PROP-130', stage='p130-s1', smoke=SMOKE, H1=H1, n_trees={a: R['arms'][a]['n_trees'] for a in ARMS_RUN},
               vs_v5={}, vs={}, layers={}, j={}, xread={})
    # ---- 9 lane
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    key = list(zip(S1.lane, S1.molecule_id))
    tin = {(l, m) for l in F8.LANES9 for m in set(FL[l].molecule_id[FL[l].y])}
    H1['truth_in_set_mismatch'] = int(sum(((l, m) in tin) != bool(t) for l, m, t in zip(S1.lane, S1.molecule_id, S1.truth_in_set)))
    assert SMOKE or H1['truth_in_set_mismatch'] == 0, H1
    for a in ARMS_RUN:
        per = np.array([FT_rr([rk[(a, sd)].get(k, 0) for k in key]) for sd in seeds])
        S1[a] = per.mean(0)
        for i, sd in enumerate(seeds):
            S1[f'{a}_s{sd}'] = per[i]
        S1['r_post_' + a] = np.round(np.array([[rk[(a, sd)].get(k, 0) for k in key] for sd in seeds]).mean(0), 3)
    for e in ENS:
        if e.endswith('_guard_all'):
            continue
        S1[e + '_ens'] = FT_rr([ENS[e].get(k, 0) for k in key]); S1['r_post_' + e + '_ens'] = [ENS[e].get(k, 0) for k in key]
    for i in range(len(gridJ)):
        S1[f'delta_J+guard{i}_ens'] = FT_rr([ENS['delta_J_guard_all'].get((i,) + k, 0) for k in key])

    def cellpt(col, c, ref):
        mk_ = PS.cell_mask(S1, c)
        return float((S1.loc[mk_, col] - S1.loc[mk_, ref]).mean())

    def d3pt(col, ref):
        return sum(PS.W[c] * cellpt(col, c, ref) for c in PS.W)

    def vs(a, b, per_seed=True):
        c = PS.contrast(S1, a, b)
        c.pop('grid27', None)
        if per_seed:
            ps = np.array([d3pt(f'{a}_s{sd}', f'{b}_s{sd}' if b != 'base' else 'base') for sd in seeds])
            tau = float(ps.std(ddof=1) / np.sqrt(len(seeds))) if len(seeds) > 1 else 0.0
        else:
            ps, tau = None, 0.0
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2))
        lo, hi = c['D3']['d'] - 1.96 * s, c['D3']['d'] + 1.96 * s
        row = 1 if (c['D3']['d'] >= 0.004 and lo > 0) else 3 if hi < 0 else 2
        return dict(D3=c['D3']['d'], se_boot=c['D3']['s'], tau=tau, s=s, lo=lo, hi=hi, row=row,
                    verdict={1: 'positive (local)', 2: 'tie (local)', 3: 'rejected (local)'}[row],
                    **{cc: c[cc] for cc in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1')}, mb32_loo=c['mb32_loo'],
                    x2a=float(PS.W['C1'] * c['C1']['d'] + PS.W['C2b'] * c['C2b']['d']),
                    seed_points=None if ps is None else [float(v) for v in ps])
    for a in ARMS_RUN:
        res['vs_v5'][a] = vs(a, 'base')
        res['layers'][a] = {cc: PS.split_mrr(S1, a, cc) for cc in PS.CELLS}
        if a != 'delta':
            res['vs'][f'{a}-delta'] = vs(a, 'delta')
    res['layers']['base'] = {cc: PS.split_mrr(S1, 'base', cc) for cc in PS.CELLS}
    res['vs']['delta_J-delta_Ja'] = vs('delta_J', 'delta_Ja')
    res['vs']['delta_J_251-delta_J'] = vs('delta_J_251', 'delta_J')
    for e in ('delta_J_ens', 'delta_Ja_ens'):
        res['vs'][f'{e}-delta_ens'] = vs(e, 'delta_ens', per_seed=False)
    res['main'] = res['vs']['delta_J-delta']
    log('δ_J − δ', json.dumps({k: res['main'][k] for k in ('D3', 'lo', 'hi', 'row')}, default=float))
    # ---- J・tims300 (分子の bootstrap + τ)
    for l in ('j_c1np', 'j_c1x', 'j_np', 'tims300'):
        mids = sorted(FL[l].molecule_id.unique())
        PER = {a: np.array([FT_rr([rk[(a, sd)].get((l, m), 0) for m in mids]) for sd in seeds]) for a in ARMS_RUN}
        rec = dict(n=len(mids), mrr={a: float(PER[a].mean()) for a in ARMS_RUN})
        for a in ARMS_RUN:
            if a != 'delta':
                rec[f'{a}-delta'] = P.jpair(PER[a] - PER['delta'] + PER['delta'].mean(0), PER['delta'].mean(0))
        rec['delta_J-delta_Ja'] = P.jpair(PER['delta_J'] - PER['delta_Ja'] + PER['delta_Ja'].mean(0), PER['delta_Ja'].mean(0))
        res['j'][l] = rec
    # 交差の読み (記述): δ_J の rule の段の OOF (割りごとの早期停止) vs δ (H 全体) の J の主の問い
    if not SMOKE:
        for l in SETS_XR + ['j_c1x']:
            rowsl = (X.lane == l).values & sel['delta_J']
            Fx = X[rowsl]
            mids = sorted(Fx.molecule_id.unique())
            perJ = np.array([FT_rr(F8.FT.ranks(Fx, o['oof'][sd][0][rowsl]).reindex(mids).fillna(0).values) for sd in seeds])
            perD = np.array([FT_rr([rk[('delta', sd)].get((l, m), 0) for m in mids]) for sd in seeds])
            res['xread'][l] = P.jpair(perJ - perD + perD.mean(0), perD.mean(0))
    # D3_tt′ = 0.2·J-c1np + 0.3·C2a + 0.3·C2b (s は層が独立として合成)
    for nm, v in res['vs'].items():
        a, b = nm.split('-', 1)
        jj = res['j']['j_c1np'].get(f'{a}-{b}')
        if jj is None:
            continue
        v['D3_tt'] = float(0.2 * jj['d'] + 0.3 * v['C2a']['d'] + 0.3 * v['C2b']['d'])
        v['D3_tt_s'] = float(np.sqrt((0.2 * jj['s']) ** 2 + (0.3 * v['C2a']['se']) ** 2 + (0.3 * v['C2b']['se']) ** 2))
        v['j_c1np'] = jj
    # I_dev = tims300 の (腕 − 相手) − MM2-A の同じ 300 分子の (腕 − 相手)
    T3 = FL['tims300'].drop_duplicates('molecule_id').set_index('molecule_id').src_lane
    m3 = sorted(T3.index)
    idev = {}
    for a, b in (('delta_J', 'delta'), ('delta_Ja', 'delta'), ('delta_J', 'delta_Ja')):
        dt = np.array([FT_rr([rk[(a, sd)].get(('tims300', m), 0) for m in m3]) - FT_rr([rk[(b, sd)].get(('tims300', m), 0) for m in m3]) for sd in seeds])
        dm = np.array([FT_rr([rk[(a, sd)].get((T3[m], m), 0) for m in m3]) - FT_rr([rk[(b, sd)].get((T3[m], m), 0) for m in m3]) for sd in seeds])
        z = np.zeros(len(m3))
        idev[f'{a}-{b}'] = dict(tims=P.jpair(dt, z), mm2a300=P.jpair(dm, z), I_dev=P.jpair(dt - dm, z))
    res['I_dev'] = idev
    # ---- J の段の二重差 DD = (δ_J − δ_Ja) の C2b の e180_400 − rest_0〜2 (分子の bootstrap を群ごと + τ)
    mk = PS.cell_mask(S1, 'C2b')
    ge, gr = mk & (S1.lane == 'e180_400'), mk & S1.lane.str.startswith('rest_')
    De = np.array([(S1.loc[ge, f'delta_J_s{sd}'] - S1.loc[ge, f'delta_Ja_s{sd}']).values for sd in seeds])
    Dr = np.array([(S1.loc[gr, f'delta_J_s{sd}'] - S1.loc[gr, f'delta_Ja_s{sd}']).values for sd in seeds])
    rng = np.random.default_rng(20261106)
    de, dr = De.mean(0), Dr.mean(0)
    bb = np.array([de[rng.integers(0, len(de), len(de))].mean() - dr[rng.integers(0, len(dr), len(dr))].mean() for _ in range(2000)])
    br = np.array([dr[rng.integers(0, len(dr), len(dr))].mean() for _ in range(2000)])
    ns = len(seeds)
    tau = float((De.mean(1) - Dr.mean(1)).std(ddof=1) / np.sqrt(ns)) if ns > 1 else 0.0
    taur = float(Dr.mean(1).std(ddof=1) / np.sqrt(ns)) if ns > 1 else 0.0
    s = float(np.sqrt(bb.std() ** 2 + tau ** 2)); dd = float(de.mean() - dr.mean()); sr = float(np.sqrt(br.std() ** 2 + taur ** 2))
    voc = lambda d_, s_: '得' if d_ - 1.96 * s_ > 0 else '損' if d_ + 1.96 * s_ < 0 else '読めない'  # noqa: E731
    wDD, wR = voc(dd, s), voc(float(dr.mean()), sr)
    res['j_stage_DD'] = dict(n_e=int(ge.sum()), n_r=int(gr.sum()), d_e=float(de.mean()), d_r=float(dr.mean()), s_r=sr, DD=dd, s=s,
                             lo=dd - 1.96 * s, hi=dd + 1.96 * s, mde80=float(2.8 * s), DD_word=wDD, r_word=wR,
                             reading='偏りの側' if wDD == '得' else '量の側' if (wDD == '読めない' and wR == '得') else '読めない')
    # ---- P(C2) (論点 7 (iii)、LB の腕の条件 2)
    res['pc2'] = pc2_marker(X, {'delta': isH, 'delta_J': sel['delta_J']}, {'jnp_c1': FL['jnp_c1'], 'j_c1np': FL['j_c1np']}, F_D)
    log('P(C2)', json.dumps(res['pc2'], default=float))
    # ---- 守り (δ_J+守り − δ_J、θ ごと、選ぶ半分 0 → 読む半分 1、D3_tt′ = 0.2·J-c1np + 0.3·C2a + 0.3·C2b)
    hv = {}
    for l in SETS_EVAL:
        hv.update({(l, m): h for m, h in F8.half_of(FL[l]).items()})
    cells = {c: PS.cell_mask(S1, c) for c in ('C1', 'C2a', 'C2b')}
    rrg = {i: {} for i in range(len(gridJ))}
    for i in range(len(gridJ)):
        for l in SETS_EVAL:
            for m in GP[('delta_J', i, seeds[0], l)]:
                rrg[i][(l, m)] = float(np.mean([FT_rr([GP[('delta_J', i, sd, l)][m]])[0] for sd in seeds]))

    def gcell(i, hs, boot=False, bseed=20261106):
        o_ = {}
        for c, mk_ in cells.items():
            k = [kk for kk in zip(S1.lane[mk_], S1.molecule_id[mk_]) if hv[kk] in hs]
            o_[c] = np.array([rrg[i][kk] - rrg[0][kk] for kk in k])
        for l in ('j_c1np', 'j_c1x', 'j_np', 'tims300'):
            k = [(l, m) for m in sorted(FL[l].molecule_id.unique()) if hv[(l, m)] in hs]
            o_[l] = np.array([rrg[i][kk] - rrg[0][kk] for kk in k])
        m_ = {k: float(v.mean()) if len(v) else 0.0 for k, v in o_.items()}
        m_['D3_tt'] = 0.2 * m_['j_c1np'] + 0.3 * m_['C2a'] + 0.3 * m_['C2b']
        m_['D3'] = 0.2 * m_['C1'] + 0.3 * m_['C2a'] + 0.3 * m_['C2b']
        m_['n'] = {k: int(len(v)) for k, v in o_.items()}
        if boot:
            rg = np.random.default_rng(bseed)
            bs = {k: np.array([v[rg.integers(0, len(v), len(v))].mean() if len(v) else 0.0 for _ in range(2000)]) for k, v in o_.items()}
            for k, b in (('D3_tt', 0.2 * bs['j_c1np'] + 0.3 * bs['C2a'] + 0.3 * bs['C2b']), ('j_c1np', bs['j_c1np']), ('C1', bs['C1'])):
                m_[f'{k}_ci'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        return m_
    curve = {TL[i]: dict(choose=gcell(i, [0]), read=gcell(i, [1]), both=gcell(i, [0, 1])) for i in range(len(gridJ))}
    ch = [curve[TL[i]]['choose']['D3_tt'] for i in range(len(gridJ))]
    isel = next(i for i in range(len(gridJ)) if ch[i] >= max(ch) - 1e-12)
    res['guard'] = dict(theta_sel=TL[isel], theta_value=gridJ[isel], choose_D3_tt=dict(zip(TL, ch)), read=gcell(isel, [1], boot=True), curve=curve,
                        moved_frac={TL[i]: float(np.mean([v for (a_, ii, sd, l), d_ in GF.items() if a_ == 'delta_J' and ii == i for v in d_.values()]))
                                    for i in range(len(gridJ))},
                        j_np_unmoved=bool(all(curve[TL[i]]['both']['j_np'] == 0 for i in range(len(gridJ)))), delta_theta_used=gridD[iD])
    S1['delta_J+guard_ens'] = S1[f'delta_J+guard{isel}_ens']
    res['vs']['delta_J+guard_ens-delta+guard_ens'] = vs('delta_J+guard_ens', 'delta+guard_ens', per_seed=False)
    res['vs']['delta_J_ens-delta+guard_ens'] = vs('delta_J_ens', 'delta+guard_ens', per_seed=False)
    # ---- 正解の順位の移り (まとめた C、A の集合に正解が居る分子。居ない分子は数だけ)
    lay = {(l, m): (p_, y_) for l, m, p_, y_ in zip(S1.lane, S1.molecule_id, S1.panel, S1.layer)}

    def grp(l, m):
        if l in F8.LANES9:
            p_, y_ = lay.get((l, m), (None, None))
            return {'mm2a': 'C1', 'mb32': 'C2a', 'jnp_c1': 'jnp_c1'}.get(p_, 'C2b' if y_ == 'C2b' else None)
        return l
    agree = {}
    for l in SETS_EVAL:
        t = FL[l][FL[l].y]
        agree.update({(l, m): bool(v) for m, v in ((t.e1_rank == 1) & (t.lib_rank == 1)).groupby(t.molecule_id).max().items()})
    trans = {}
    for a, b in (('delta', 'delta_J'), ('delta', 'delta_Ja'), ('delta_Ja', 'delta_J')):
        tab = {}
        for l in SETS_EVAL:
            for m in sorted(FL[l].molecule_id.unique()):
                g_ = grp(l, m)
                if g_ is None:
                    continue
                T_ = tab.setdefault(g_, dict(n_not_in_set=0))
                if (l, m) not in agree:
                    T_['n_not_in_set'] += 1
                    continue
                r0, r1 = ENS[a].get((l, m), 0), ENS[b].get((l, m), 0)
                cell = f'{rbin(r0)}>{rbin(r1)}'
                T_[cell] = T_.get(cell, 0) + 1
                ag = 'agree' if agree[(l, m)] else 'nonagree'
                if r0 == 1 and r1 != 1:
                    T_[f'lost1_{ag}'] = T_.get(f'lost1_{ag}', 0) + 1
                if r0 != 1 and r1 == 1:
                    T_[f'gain1_{ag}'] = T_.get(f'gain1_{ag}', 0) + 1
        trans[f'{a}>{b}'] = tab
    res['rank_moves'] = trans
    res['forecast'] = R['forecast']['P1']
    # ---- LB の腕 (§3.4、上から)
    mv_ = res['main']; ja = res['vs']['delta_Ja-delta']
    c2 = bool(res['I_dev']['delta_J-delta']['I_dev']['hi'] < 0 or
              (res['pc2']['delta_J-delta_jnp_c1']['d'] > 0.03 and res['j']['j_c1np']['delta_J-delta']['hi'] < 0))
    if mv_['row'] == 3:
        lb = dict(arm='delta', step=1, cand_weight='delta')
    elif c2:
        lb = dict(arm='delta_Ja' if ja['hi'] >= 0 else 'delta', step=2, cand_weight='delta')
    else:
        ok = bool(mv_['D3'] > 0 and mv_['D3_tt'] > 0 and res['j']['j_c1np']['delta_J-delta']['d'] > -0.008)
        lb = dict(arm='delta_J', step=3, cand_weight='delta_J' if ok else 'delta',
                  cond3=dict(D3=mv_['D3'], D3_tt=mv_['D3_tt'], j_c1np=res['j']['j_c1np']['delta_J-delta']['d']))
    lb['cond2'] = c2; lb['guard'] = '論点 10 (PROP-128 の採用の形) に従う。δ_J の守りの θ = ' + TL[isel]
    res['lb_arm'] = lb
    keep = (['lane', 'molecule_id', 'panel', 'layer', 'base'] + ARMS_RUN + ['r_post_' + a for a in ARMS_RUN]
            + [f'{a}_s{sd}' for a in ARMS_RUN for sd in seeds] + [c for c in S1.columns if c.endswith('_ens')])
    S1[keep].to_parquet(os.path.join(PRED, 's1_per_mol.parquet'))
    json.dump(res, open(ps1, 'w'), indent=1, ensure_ascii=False, default=float)
    log('δ_J − δ D3', round(mv_['D3'], 4), [round(mv_['lo'], 4), round(mv_['hi'], 4)], mv_['verdict'], '| D3_tt′', round(mv_['D3_tt'], 4))
    log('LB の腕', lb)
    log('s1.json を書いた', ps1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['rule', 'run'])
    a = ap.parse_args()
    dict(rule=stage_rule, run=stage_run)[a.stage]()
