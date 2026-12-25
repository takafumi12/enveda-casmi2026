"""PROP-133 段 2 (.venv、CPU): 学習の表の器・A′ のビット一致・腕ごとの学習と予測 (判定の集計は別の段)。規則は
experiments/evidence/p133-rule/rules.json (凍結) のとおり。scripts/p134/fit.py (δ@up1) の器を包み、p128_fit・p123_fit は変えない。

  --stage prep : 学習の行 (H の base + 試す問い hx の使える問い) を 1 つの表に → data/processed/p133/fit/train.parquet、腕の定義 arms.pkl、
                 lane (EV1・守り 6) の y を casmi.metric の key で付け直した旗 lanes_ymk.pkl → evidence p133-s2/prep.json
                 y = 候補の mkey ∈ 正解の SMILES の metric key の集合 (分子ごと)。H の base は δ@up1 の base ∧ 付け直した正解の行が在る問い。
                 hx の使える問い = 付け直した正解の行が在る ∧ e1_ok の行が在る (noe1 でない)。割り = rules.split。封印 = assert_sealed_queries
                 (roles_v2、FC1・EV1 の塊) と守り 3 つ (p114/member) の metric key・Tc ≥ 0.85 が 0
  --stage bit  : A′ のビット一致 (M2): H だけ・付け直す前の y・新しい重みの関数で、重みの配列が P.weights と同じ・木の数の規則が δ@up1 の 191 を
                 再現・8 seed の木が p134/fit/models/delta_up1_s*.txt と同じ文字列 → evidence p133-s2/bit.json (崩れたら assert で落ちる)
  --stage arm --arm NAME : 腕 1 本: 木の数 (seed 7 の 5 割りの早期停止の中央値、valid = その割りの腕自身の問い)・5 割りの OOF (8 seed、H の base の行
                 の確率と raw、守りの θ の選びと H の OOF の記録に)・8 seed の全部の学習 → EV1・守り 6 lane の確率と raw
                 → data/processed/p133/fit/arms/NAME/{pred.pkl,oof.pkl,models/}・evidence p133-s2/arms/NAME.json
  --stage sync : (考察レビュー 1 巡目) make_arms を作り直し、既存の腕と中身が同じことを確かめて K2_*・B_ctx0 を足す (旧は arms_v1.pkl)
                 → evidence p133-s2/arms_sync.json (腕ごとの sha・新しい割りと既存の割りの 2×2 の独立)
  --stage fc   : P3 の確率の計算し直し (腕の差の前): A′ と K-LC の腕 (A′ の H を r 0.71・0.50 に間引いた Ar71・Ar50) の EV1.C1 の対の SE
                 → experiments/evidence/p133-rule/forecast_p3.json (A′・Ar の点だけを見る。他の腕は読まない)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p133/fit_arms.py --stage prep|bit|fc
       CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p133/fit_arms.py --stage arm --arm X
試し: P133F_SMOKE=1 P133F_OUT=<scratchpad> P133F_EV=<scratchpad> (問い 1/8・seed 2 本・木の上限 60)
"""
import argparse, hashlib, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134')); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit as F4  # noqa: E402  (scripts/p134/fit.py)

D, P, FT = F4.D, F4.P, F4.FT
PR = P.PR
SMOKE = os.environ.get('P133F_SMOKE') == '1'
OUT = os.environ.get('P133F_OUT', os.path.join(PR, 'p133/fit'))
EV = os.environ.get('P133F_EV', os.path.join(ROOT, 'experiments/evidence/p133-s2'))
RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-rule/rules.json')))
FIT_RULE = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-base/fit_rule.json')))
SEEDS8 = [7, 17] if SMOKE else [7, 17, 27, 37, 47, 57, 67, 77]
LANES = F4.LANES
LW = {'C1': 0.25, 'C2a': 0.375, 'C2b': 0.375}
CTX_T = np.array(RULES['weights']['ctx_target'])
T_E180 = 0.25
HX = os.path.join(PR, 'p133/hx/panel')
KIND_LAYER = {'c1q': 'C1', 'c1s': 'C1', 'e180c1': 'C1', 'c2a': 'C2a', 'c2b': 'C2b', 'e180c2b': 'C2b'}
NAT = ('c1q', 'c1s', 'c2a', 'c2b')
GUARD_TRUTH_LANE = {'mm2a_0': 'mm2a_0', 'mm2a_1': 'mm2a_1', 'mm2a_2': 'mm2a_2', 'mb32': 'mb32', 'e180_400': 'e180_400',
                    'rest_0': 'e180_rest1172', 'rest_1': 'e180_rest1172', 'rest_2': 'e180_rest1172'}
T0 = time.time()


def log(*a):
    print(f'[p133 fit {time.time() - T0:.0f}s]', *a, flush=True)


def _j(o):
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def crc(s):
    return zlib.crc32(str(s).encode())


def sha_bit(s):
    """sha256 の上位 1 ビット。crc32 は同じ長さの入力で affine なので、同じ長さの接尾辞の crc の偶奇は前の割りの偶奇と連動する
    (考察レビュー 1 巡目 M1: K-set の `#p133k` が構造ごとの側の `#p134h` と連動し [0, 515] に潰れた)。新しい割りはこちらで"""
    return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], 'big') >> 63


def half_ok(n0, n1):
    """二つの半分が両方 > 0 で、二項 (p = 0.5) の 3σ の内"""
    n = n0 + n1
    return n0 > 0 and n1 > 0 and abs(n0 - n / 2) <= 3 * np.sqrt(n / 4)


# ---------------------------------------------------------------- 重みと学習 (p128_fit.train と同じ手順、重みの関数だけ替える)
def weights(T, t_layer):
    """層 L の重み LW[L] を、層の中で enveda-180 の問い (grp 1) に t_L、それ以外 (grp 0) に 1 − t_L で配り、群の中は問いの重み wq に比例、
    行は問いの行数で割る (平均 1 に正規化)。群が T に居ないときは居る群で割合を正規化。wq ≡ 1・t ≡ 0 で P.weights とビットで同じ"""
    uq = T.drop_duplicates('qid')
    S = uq.groupby(['layer', 'grp']).wq.sum().to_dict()
    sh = {}
    for (ly, g) in S:
        t = t_layer.get(ly, 0.0)
        a = {0: 1.0 - t, 1: t}
        tot = sum(a[gg] for gg in (0, 1) if (ly, gg) in S)
        sh[(ly, g)] = a[g] / tot
    nrow = T.groupby('qid').qid.transform('size').values
    lw = np.array([LW[ly] for ly in T.layer.values])
    k = list(zip(T.layer.values, T.grp.values))
    w = (lw * np.array([sh[x] for x in k]) * T.wq.values) / np.array([S[x] for x in k]) / nrow
    return w / w.mean()


def train(T, feats, mv, seed, n, t_layer, V=None, ycol='y_mk', max_round=None):
    import lightgbm as lgb
    dtr = lgb.Dataset(T[feats], T[ycol].astype(int), weight=weights(T, t_layer), free_raw_data=False)
    if V is None:
        return lgb.train(D.prm(feats, seed, mv), dtr, num_boost_round=n)
    dva = lgb.Dataset(V[feats], V[ycol].astype(int), weight=weights(V, t_layer), reference=dtr)
    L = FT.lgbm_rules()
    return lgb.train(D.prm(feats, seed, mv), dtr, num_boost_round=max_round or L['num_boost_round_max'], valid_sets=[dva],
                     callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])


def feats_mono():
    return FIT_RULE['features'], FIT_RULE['mono']


# ---------------------------------------------------------------- prep
def mkey_sets(pairs, cache):
    """[(molecule_id, smiles)] → {molecule_id: frozenset(metric key)} (cache は smiles → key)"""
    from multiprocessing import Pool
    from casmi import metric
    todo = sorted({s for _, s in pairs if s not in cache})
    if todo:
        with Pool(int(os.environ.get('CASMI_MAX_WORKERS', 8))) as pool:
            ks = pool.map(metric.metric_key, todo, chunksize=50)
        cache.update(dict(zip(todo, ks)))
    out = {}
    for m, s in pairs:
        k = cache[s]
        assert k, ('正解の SMILES に metric key が付かない', m, s)
        out.setdefault(str(m), set()).add(k)
    return {m: frozenset(v) for m, v in out.items()}


def ymk(F, TS):
    mid = F.molecule_id.astype(str).values
    mk = F.mkey.values
    miss = set(mid) - set(TS)
    assert not miss, ('正解の表に居ない分子', len(miss), sorted(miss)[:3])
    return np.array([(isinstance(k, str) and k in TS[m]) for m, k in zip(mid, mk)])


def stage_prep():
    import u_k4
    from casmi import roles as CR
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    rep = dict(prop='PROP-133', stage='段 2 prep (学習の表・腕・y の付け直し)', smoke=SMOKE)
    cpath = os.path.join(PR, 'p133/fit_truth_mkey_cache.pkl')
    cache = pickle.load(open(cpath, 'rb')) if os.path.exists(cpath) else {}
    # ---- 正解の metric key
    trh = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
    trx = pd.read_parquet(os.path.join(HX, 'truth.parquet'))
    tre = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/truth.parquet'))
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'), columns=['lane', 'molecule_id', 'smiles'])
    mem = mem[mem.lane.isin(GUARD_TRUTH_LANE)]
    TS = {}
    for nm, tr in (('h', trh), ('hx', trx), ('ev1', tre), ('guard', mem)):
        TS[nm] = mkey_sets(list(zip(tr.molecule_id.astype(str), tr.smiles.astype(str))), cache)
        log('正解の metric key', nm, len(TS[nm]))
    pickle.dump(cache, open(cpath, 'wb'))
    # ---- H (δ@up1 の表)
    X, base, cnt = F4.h_table(F4.FEAT)
    X['y_mk'] = ymk(X, TS['h'])
    pos_mk = set(X.qid[X.y_mk])
    base_mk = base & X.qid.isin(pos_mk)
    qd = X[base].drop_duplicates('qid')
    rep['h'] = dict(base_queries=cnt, base_mk_queries={ly: int(n) for ly, n in X[base_mk].groupby('layer').qid.nunique().items()},
                    dropped_no_truth_mk=sorted(set(qd.qid) - set(X.qid[base_mk])),
                    rows_y_ne_ymk=int((X.y != X.y_mk).sum()), rows_y_ne_ymk_base=int((X.y != X.y_mk)[base].sum()),
                    q_y_ne_ymk_base=sorted(set(X.qid[base & (X.y != X.y_mk)]))[:20])
    log('H', rep['h']['base_queries'], '→', rep['h']['base_mk_queries'], rep['h']['dropped_no_truth_mk'])
    # ---- hx (試す問い)
    H = pd.read_parquet(os.path.join(PR, 'p133/feat/hx.parquet'))
    H['molecule_id'] = H.molecule_id.astype(str)
    R3 = pd.read_parquet(os.path.join(PR, 'p133/feat/hx_r3.parquet'))
    assert (R3.molecule_id.astype(str).values == H.molecule_id.values).all() and (R3.key.values == H.key.values).all(), '③ の表の行の並びが違う'
    H['e1__mass_ppm_r3'] = R3.e1__mass_ppm.values; H['e1__mass_ppm_rank_r3'] = R3.e1__mass_ppm_rank.values; H['r3'] = R3.r3.values
    M = pd.read_parquet(os.path.join(HX, 'meta.parquet'), columns=['molecule_id', 'group_id', 'key', 'kind', 'layer', 'source'])
    M['molecule_id'] = M.molecule_id.astype(str)
    assert (M.layer == M.kind.map(KIND_LAYER)).all()
    te = pd.read_parquet(os.path.join(HX, 'test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    te['molecule_id'] = te.molecule_id.astype(str)
    C = u_k4.ctx_tab(te)
    M = M.merge(C[['molecule_id', 'ctx_q']], on='molecule_id', how='left', validate='1:1')
    assert M.ctx_q.notna().all(), '問いに spectrum が無い'
    S1 = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'key', 'cluster', 'e1_sib', 'source'])
    cl = dict(zip(S1.group_id, S1.cluster))
    M['cluster'] = [cl.get(g) if isinstance(cl.get(g), str) else f'g{g}' for g in M.group_id]
    rep['hx_cluster_missing'] = int(sum(not isinstance(cl.get(g), str) for g in M.group_id))
    H = H.merge(M, on='molecule_id', how='left', validate='many_to_one', suffixes=('', '_q'))
    assert H.kind.notna().all(), '表の問いが panel に居ない'
    H['y_mk'] = ymk(H, TS['hx'])
    H['qid'] = 'hx:' + H.molecule_id
    qq = H.groupby('qid').agg(pos=('y_mk', 'any'), pos_old=('y', 'any'), e1=('e1_ok', 'any'),
                              pos_e1=('y_mk', lambda s: bool((s & H.loc[s.index, 'e1_ok'].astype(bool)).any())), kind=('kind', 'first'))
    use = qq.pos & qq.e1
    rep['hx'] = dict(table_queries=int(len(qq)), panel_queries=int(len(M)),
                     usable={k: int(v) for k, v in qq[use].kind.value_counts().items()}, usable_n=int(use.sum()),
                     usable_prev_def={k: int(v) for k, v in qq[qq.pos_e1].kind.value_counts().items()},
                     q_pos_old_not_mk=sorted(qq.index[qq.pos_old & ~qq.pos])[:20], q_pos_mk_not_old=sorted(qq.index[qq.pos & ~qq.pos_old])[:20],
                     rows_y_ne_ymk=int((H.y != H.y_mk).sum()), q_two_truth_rows_mk=sorted(H[H.y_mk].groupby('qid').size().pipe(lambda s: s[s > 1]).index)[:20],
                     not_in_table=sorted(set(M.molecule_id) - set(H.molecule_id)),
                     notes=dict(Xc2a_266469_0='p117_feat が Q の z の全ゼロで飛ばした (p133/feat117/meta.json の skip_zero_z、問いの spectrum の z = 0)。1 問い、記録だけ',
                                gen51='hx には旧の e1h の生成の印が無い (gen51 は H の旧の器の印) → hx では掛けない'))
    log('hx usable', rep['hx']['usable'], 'prev', rep['hx']['usable_prev_def'])
    H = H[H.qid.isin(set(qq.index[use]))].reset_index(drop=True)
    H['lane'] = 'hx'
    H = P.rel(H, 'qid')
    # 1 構造 1 問い (C1)
    for k in ('c1q', 'c1s', 'e180c1'):
        g = H[H.kind == k].drop_duplicates('qid')
        assert g.group_id.is_unique, (k, '1 構造に 2 問い')
    # ---- 割り
    hk = trh.assign(molecule_id=trh.molecule_id.astype(str))
    kcl = dict(zip(S1.key, S1.cluster))
    hf = X.drop_duplicates('molecule_id').set_index('molecule_id').f
    cf = {}
    nmiss = 0
    for m, k in zip(hk.molecule_id, hk.key):
        c = kcl.get(k)
        if not isinstance(c, str):
            nmiss += 1; continue
        if m in hf.index:
            cf.setdefault(c, []).append(int(hf[m]))

    def fold_of(c):
        if c in cf:
            v = np.bincount(cf[c], minlength=5)
            return int(np.argmax(v))          # 同数は小さい f
        return crc(f'{c}#p133f') % 5
    H['f'] = H.cluster.map(fold_of).astype(int)
    assert H.groupby('group_id').f.nunique().max() == 1
    rep['split'] = dict(h_structs_without_cluster=nmiss, hx_clusters_with_h=int(sum(c in cf for c in set(H.cluster))),
                        hx_clusters=int(H.cluster.nunique()), f_by_kind={k: g.drop_duplicates('qid').f.value_counts().sort_index().tolist()
                                                                         for k, g in H.groupby('kind')})
    # ---- 封印 (学習の問いの入口)
    tq = trx.assign(molecule_id=trx.molecule_id.astype(str)); tq = tq[tq.molecule_id.isin(set(H.molecule_id))]
    rep['seal'] = CR.assert_sealed_queries(list(tq.key), where='p133 段 2 の学習の問い (hx)', smiles=dict(zip(tq.key, tq.smiles)))
    gk = set().union(*TS['guard'].values())
    hxk = {m: TS['hx'][m] for m in set(H.molecule_id)}
    gkey_hit = sorted(m for m, ks in hxk.items() if ks & gk)
    from rdkit import DataStructs
    gfp = [f for f in CR._fps(list(mem.smiles.astype(str))) if f is not None]
    tc_hit = []
    for m, f in zip(tq.molecule_id, CR._fps(list(tq.smiles.astype(str)))):
        if f is not None and max(DataStructs.BulkTanimotoSimilarity(f, gfp), default=0.0) >= CR.TC_SIB:
            tc_hit.append(m)
    rep['seal_guard'] = dict(key_hits=len(gkey_hit), tc_hits=len(tc_hit), n_guard=int(len(mem)), n_q=int(len(hxk)))
    assert not gkey_hit and not tc_hit, ('守り 3 つの正解と学習の問いが触れる', gkey_hit[:5], tc_hit[:5])
    log('封印', rep['seal'], rep['seal_guard'])
    # ---- 1 つの表
    feats, _ = feats_mono()
    Xh = X[base_mk].copy()
    Xh['kind'] = 'H'; Xh['grp'] = 0; Xh['group_id'] = -1; Xh['cluster'] = ''; Xh['ctx_q'] = -1; Xh['r3'] = False
    Xh['e1__mass_ppm_r3'] = Xh.e1__mass_ppm; Xh['e1__mass_ppm_rank_r3'] = Xh.e1__mass_ppm_rank
    H['grp'] = H.kind.str.startswith('e180').astype(int)
    keep = ['qid', 'lane', 'molecule_id', 'kind', 'layer', 'f', 'grp', 'group_id', 'cluster', 'ctx_q', 'y', 'y_mk', 'mkey', 'key', 'A_a_rank',
            'r3', 'e1__mass_ppm_r3', 'e1__mass_ppm_rank_r3'] + feats
    keep = list(dict.fromkeys(keep))
    for c in feats:
        assert c in H.columns, ('hx の表に無い列', c)
    TT = pd.concat([Xh[keep], H[keep]], ignore_index=True)
    TT['group_id'] = TT.group_id.astype('int64'); TT['ctx_q'] = TT.ctx_q.astype(int)
    for c in feats:
        assert np.isfinite(TT[c].fillna(0).values).all(), ('無限の値', c)
    assert TT.groupby('qid').y_mk.any().all(), '正解の行の無い学習の問い'
    if SMOKE:
        TT = TT[TT.qid.map(lambda q: crc(q) % 8 == 0)].reset_index(drop=True)
    TT.to_parquet(os.path.join(OUT, 'train.parquet'), index=False)
    # ---- 腕
    arms = make_arms(TT)
    pickle.dump(arms, open(os.path.join(OUT, 'arms.pkl'), 'wb'))
    rep['arms'] = {a: arm_summary(TT, d) for a, d in arms.items()}
    # ---- lane の y の付け直し
    LY = {}
    rep['lanes'] = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y'])
        ts = TS['ev1'] if l == 'ev1' else {m: v for m, v in TS['guard'].items()}
        y2 = ymk(F, ts)
        LY[l] = y2
        F['y2'] = y2
        g = F.groupby(F.molecule_id.astype(str)).agg(a=('y', 'any'), b=('y2', 'any'))
        rep['lanes'][l] = dict(rows_diff=int((F.y.values != y2).sum()), mols_old_only=sorted(g.index[g.a & ~g.b]), mols_new_only=sorted(g.index[~g.a & g.b]),
                               mols_truth_old=int(g.a.sum()), mols_truth_new=int(g.b.sum()))
        assert y2.any(), (l, '付け直した正解の行が 0')
    pickle.dump(LY, open(os.path.join(OUT, 'lanes_ymk.pkl'), 'wb'))
    log('lanes', {l: (v['rows_diff'], v['mols_old_only'], v['mols_new_only']) for l, v in rep['lanes'].items()})
    rep['r3_outliers'] = ('③ の正解の rec の mass_ppm と K5 の ppm の差 > 1 ppm は 15 問い (最大 2,243 ppm)。中身 = 永久の陽イオン (flavylium・'
                          'phosphocholine 等) で、engine 1 の候補の SMILES が正解と電荷の書き方が違い (O- / O の 1 H の差 ≈ 1 Da)、式の質量が ~1,000〜2,200 ppm '
                          'ずれる。③ の配線の外れではない (ずらしは K5 の ppm に対して足すので、その行は元のずれを保つ)。記録だけ')
    json.dump(rep, open(os.path.join(EV, 'prep.json'), 'w'), indent=1, ensure_ascii=False, default=_j)
    log('prep.json を書いた')


def c1_order(TT, kind):
    g = TT[TT.kind == kind].drop_duplicates('qid')
    o = sorted(zip(g.cluster, g.group_id, g.qid), key=lambda r: (crc(f'{r[0]}#p133n'), crc(r[1])))
    return [r[2] for r in o], {r[2]: r[0] for r in o}, {r[2]: r[1] for r in o}


def ctx_w(TT, qids):
    """源 (kind) ごとに ctx のセルの重み (u_k4.weights と同じ関数、目標 = rules の ctx_target)。H は 1"""
    import u_k4
    q = TT[TT.qid.isin(qids)].drop_duplicates('qid')
    w = {}
    for k, g in q.groupby('kind'):
        if k == 'H':
            w.update(dict.fromkeys(g.qid, 1.0)); continue
        u_k4.CAP = 10.0
        ww, _, _ = u_k4.weights(g.ctx_q.values.astype(int), CTX_T)
        w.update(dict(zip(g.qid, ww)))
    return w


def make_arms(TT):
    q = TT.drop_duplicates('qid').set_index('qid')
    Hq = list(q.index[q.kind == 'H'])
    Hc1 = list(q.index[(q.kind == 'H') & (q.layer == 'C1')])
    oq, _, _ = c1_order(TT, 'c1q')
    os_, cl_s, g_s = c1_order(TT, 'c1s')
    N = min(len(oq), len(os_))
    c2 = list(q.index[q.kind.isin(['c2a', 'c2b'])])
    cC1 = os_[:N]; dC1 = oq[:N]
    gC = {g_s[x] for x in cC1}
    c2m = [x for x in c2 if q.group_id[x] not in gC]
    e1 = list(q.index[q.kind == 'e180c1']); e2 = list(q.index[q.kind == 'e180c2b'])
    half = {x: crc(f'{cl_s[x]}#p133k') % 2 for x in cC1}
    nB = 248 if not SMOKE else min(248, N // 2)
    A = {}

    def arm(name, qids, t=None, r3=False, ones=(), oof=True, n_from=None, valid_h=False, thin=None):
        qids = list(dict.fromkeys(qids))
        w = ctx_w(TT, qids)
        for x in ones:
            w[x] = 1.0
        A[name] = dict(qids=qids, wq=w, t=t or {}, r3=r3, oof=oof, n_from=n_from, valid_h=valid_h, thin=thin)
    HnoC1 = [x for x in Hq if x not in set(Hc1)]
    arm('A_prime', Hq)
    arm('Ar71', Hq, oof=False, thin=0.71)
    arm('Ar50', Hq, oof=False, thin=0.50)
    arm('B', HnoC1 + oq[:nB], ones=oq[:nB])
    arm('B_s', HnoC1 + os_[:nB], ones=os_[:nB])
    arm('C', Hq + cC1 + c2)
    arm('C_c1', Hq + cC1)
    arm('D', Hq + dC1 + c2)
    arm('C_minus', Hq + cC1 + c2m)
    arm('D_minus', Hq + dC1 + c2m)
    tt = {'C1': T_E180, 'C2b': T_E180}
    arm('D_T', Hq + dC1 + c2 + e1 + e2, t=tt)
    arm('D_T_minus_c1', Hq + dC1 + c2 + e2, t={'C2b': T_E180})
    arm('X', Hq + dC1 + c2 + e1 + e2, t=tt, r3=True)
    for h, nm in ((0, 'a'), (1, 'b')):
        hc = [x for x in cC1 if half[x] == h]
        arm(f'C_{nm}', Hq + hc + c2, oof=False)
        arm(f'C_{nm}_minus', Hq + hc + c2m, oof=False)
    arm('X_nH', Hq + dC1 + c2 + e1 + e2, t=tt, r3=True, oof=False, valid_h=True)
    arm('X_nA', Hq + dC1 + c2 + e1 + e2, t=tt, r3=True, oof=False, n_from='A')
    arm('D_nC', Hq + dC1 + c2, oof=False, n_from='C')
    arm('D_minus_nCm', Hq + dC1 + c2m, oof=False, n_from='C_minus')
    # ---- 考察レビュー 1 巡目 (11-09) で足した腕。既存の腕は変えない (stage sync が arms.pkl の既存の腕と一致を確かめる)
    # M1: K-set を sha256 の上位ビットで割り直す (旧の C_a・C_b は [0, 515] に潰れ、C_a = H + C2・C_b = C と同じ中身)
    half2 = {x: sha_bit(f'{cl_s[x]}#p133k2') for x in cC1}
    for h, nm in ((0, 'a'), (1, 'b')):
        hc = [x for x in cC1 if half2[x] == h]
        arm(f'K2_{nm}', Hq + hc + c2, oof=False)
        arm(f'K2_{nm}_minus', Hq + hc + c2m, oof=False)
    # S4: r3 の替えの腕 (= D + ③。判定の後に arms.pkl へ D の写しで足した物をコードに)
    arm('D_r3', Hq + dC1 + c2, r3=True)
    # S3: B_ctx0 = B の HOLDX の C1 を ctx 0 (正イオンだけ) の問いに替える (c1q・c1s の ctx 0 を合わせ、sha256 の順に nB)
    q0 = q[q.kind.isin(['c1q', 'c1s']) & (q.ctx_q == 0)]
    b0 = sorted(q0.index, key=lambda x: hashlib.sha256(f'{q0.cluster[x]}#{q0.group_id[x]}#p133b0'.encode()).hexdigest())[:nB]
    arm('B_ctx0', HnoC1 + b0, ones=b0, oof=False)
    A['_meta'] = dict(N=N, n_c1q=len(oq), n_c1s=len(os_), c2=len(c2), c2_minus=len(c2m), c2_removed=len(c2) - len(c2m),
                      e180c1=len(e1), e180c2b=len(e2), kset=[int(sum(v == 0 for v in half.values())), int(sum(v == 1 for v in half.values()))],
                      nB=nB, B_subset_D=bool(set(oq[:nB]) <= set(dC1)), Bs_subset_C=bool(set(os_[:nB]) <= set(cC1)))
    assert A['_meta']['B_subset_D'] and A['_meta']['Bs_subset_C']
    k2 = [int(sum(v == 0 for v in half2.values())), int(sum(v == 1 for v in half2.values()))]
    A['_meta2'] = dict(kset2=k2, kset2_rule="sha_bit(f'{cluster}#p133k2')", B_ctx0_pool=int(len(q0)), B_ctx0_n=len(b0),
                       B_ctx0_by_kind={k: int(v) for k, v in q.loc[b0].kind.value_counts().items()})
    assert half_ok(*k2) or SMOKE, ('K-set の半分の数が二項の 3σ の外', k2)
    assert len(b0) == nB or SMOKE
    return A


def arm_summary(TT, d):
    if not isinstance(d, dict) or 'qids' not in d:
        return d
    q = TT[TT.qid.isin(d['qids'])].drop_duplicates('qid')
    w = np.array([d['wq'][x] for x in q.qid])
    o = dict(n_q=int(len(q)), by_kind={k: int(v) for k, v in q.kind.value_counts().items()},
             by_layer={k: int(v) for k, v in q.layer.value_counts().items()}, t=d['t'], r3=d['r3'], oof=d['oof'], n_from=d['n_from'],
             valid_h=d['valid_h'], thin=d['thin'],
             n_eff_by_kind={k: round(float(w[(q.kind == k).values].sum() ** 2 / (w[(q.kind == k).values] ** 2).sum()), 1) for k in q.kind.unique()})
    return o


# ---------------------------------------------------------------- bit (M2)
def stage_bit():
    import lightgbm as lgb
    feats, mv = feats_mono()
    X, base, cnt = F4.h_table(F4.FEAT)
    assert cnt == FIT_RULE['train']['queries']
    T = X[base].reset_index(drop=True)
    T['wq'] = 1.0; T['grp'] = 0
    w_old, w_new = P.weights(T), weights(T, {})
    assert np.array_equal(w_old, w_new), ('重みの配列が P.weights と違う', float(np.abs(w_old - w_new).max()))
    rep = dict(prop='PROP-133', stage='段 2 A′ のビット一致 (M2)', weights_equal=True, threads=int(os.environ.get('CASMI_MAX_WORKERS', 0)))
    nb = []
    for k in range(5):
        b = train(T[T.f != k], feats, mv, 7, None, {}, V=T[T.f == k], ycol='y')
        nb.append(int(b.best_iteration))
    n = int(np.median(nb))
    rep['n_trees'] = n; rep['n_trees_by_fold'] = nb
    assert n == FIT_RULE['n_trees'] and nb == FIT_RULE['n_trees_by_fold'], ('木の数の規則が δ@up1 と違う', nb, FIT_RULE['n_trees_by_fold'])
    same = {}
    for sd in SEEDS8:
        b = train(T, feats, mv, sd, n, {}, ycol='y')
        ref = lgb.Booster(model_file=os.path.join(PR, 'p134/fit/models', f'delta_up1_s{sd}.txt'))
        a_s, r_s = b.model_to_string(), ref.model_to_string()
        tr = lambda s: s[s.index('Tree=0'):s.index('end of trees')]   # noqa: E731
        same[sd] = dict(full=a_s == r_s, trees=tr(a_s) == tr(r_s))
        log('seed', sd, same[sd])
    rep['by_seed'] = same
    rep['pass'] = all(v['trees'] for v in same.values())
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'bit.json'), 'w'), indent=1, ensure_ascii=False)
    assert rep['pass'], 'A′ の木が delta_up1 とビットで一致しない (M2)'
    log('bit 通過')


# ---------------------------------------------------------------- arm
def lane_frames(feats):
    FL = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'), columns=feats)
        FL[l] = F
    return FL


def stage_arm(name):
    feats, mv = feats_mono()
    arms = pickle.load(open(os.path.join(OUT, 'arms.pkl'), 'rb'))
    d = arms[name]
    TT = pd.read_parquet(os.path.join(OUT, 'train.parquet'))
    T = TT[TT.qid.isin(set(d['qids']))].reset_index(drop=True)
    assert T.qid.nunique() == len(set(d['qids'])) or SMOKE
    T['wq'] = T.qid.map(d['wq']).astype(float)
    assert T.wq.notna().all() and (T.wq > 0).all()
    if d['r3']:
        m = T.r3.values.astype(bool)
        assert m.any(), '③ の行が 0'
        T.loc[m, 'e1__mass_ppm'] = T.loc[m, 'e1__mass_ppm_r3']; T.loc[m, 'e1__mass_ppm_rank'] = T.loc[m, 'e1__mass_ppm_rank_r3']
    t = d['t']
    AD = os.path.join(OUT, 'arms', name); MD = os.path.join(AD, 'models')
    os.makedirs(MD, exist_ok=True); os.makedirs(os.path.join(EV, 'arms'), exist_ok=True)
    mr = 60 if SMOKE else None
    res = dict(arm=name, smoke=SMOKE, summary=arm_summary(TT, d), threads=int(os.environ.get('CASMI_MAX_WORKERS', 0)))

    def thin_mask(Tx, sd):
        if not d['thin']:
            return np.ones(len(Tx), bool)
        return (Tx.qid.map(lambda q: crc(f'{sd}:{q}') / 2 ** 32).values < d['thin']) | (Tx.kind.values != 'H')
    # ---- 木の数
    if d['n_from']:
        if d['n_from'] == 'A':
            n, nb = FIT_RULE['n_trees'], FIT_RULE['n_trees_by_fold']
        else:
            r0 = json.load(open(os.path.join(EV, 'arms', f'{d["n_from"]}.json')))
            n, nb = r0['n_trees'], r0['n_trees_by_fold']
    else:
        nb = []
        tm = thin_mask(T, 7)
        for k in range(5):
            V = T[(T.f == k) & ((T.kind == 'H') if d['valid_h'] else True)]
            b = train(T[(T.f != k).values & tm], feats, mv, 7, None, t, V=V, max_round=mr)
            nb.append(int(b.best_iteration))
        n = max(1, int(np.median(nb)))
    res.update(n_trees=n, n_trees_by_fold=nb)
    log(name, 'trees', n, nb)
    # ---- OOF (H の base の行)
    if d['oof']:
        hi = np.where(T.kind.values == 'H')[0]
        oof = {}
        for sd in SEEDS8:
            pr_, rw_ = np.full(len(T), np.nan), np.full(len(T), np.nan)
            for k in range(5):
                b = train(T[T.f != k], feats, mv, sd, None, t, V=T[T.f == k], max_round=mr)
                ev = np.where(T.f.values == k)[0]
                pr_[ev] = b.predict(T.iloc[ev][feats], num_iteration=b.best_iteration)
                rw_[ev] = b.predict(T.iloc[ev][feats], num_iteration=b.best_iteration, raw_score=True)
            oof[sd] = (pr_[hi], rw_[hi])
            log(name, 'oof', sd)
        assert all(np.isfinite(v[0]).all() for v in oof.values())
        pickle.dump(dict(oof=oof, qid=T.qid.values[hi], key=T.key.values[hi], molecule_id=T.molecule_id.values[hi]),
                    open(os.path.join(AD, 'oof.pkl'), 'wb'))
    # ---- 全部の学習と予測
    FL = lane_frames(feats)
    pred = {l: {} for l in LANES}
    for sd in SEEDS8:
        tm = thin_mask(T, sd)
        b = train(T[tm], feats, mv, sd, n, t)
        assert b.current_iteration() == n
        b.save_model(os.path.join(MD, f's{sd}.txt'))
        for l, F in FL.items():
            pred[l][sd] = (b.predict(F[feats]), b.predict(F[feats], raw_score=True))
        log(name, 'seed', sd)
    pickle.dump(dict(pred=pred, seeds=SEEDS8, n_trees=n), open(os.path.join(AD, 'pred.pkl'), 'wb'))
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(os.path.join(EV, 'arms', f'{name}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(name, '済み')


# ---------------------------------------------------------------- sync (考察レビュー 1 巡目の M1・S3・S4)
NEW_ARMS_R1 = ('K2_a', 'K2_b', 'K2_a_minus', 'K2_b_minus', 'B_ctx0')


def arm_sig(d):
    """腕の中身 (問い・重み・設定) の sha256"""
    o = json.dumps(dict(qids=list(d['qids']), wq=sorted((k, repr(float(v))) for k, v in d['wq'].items()),
                        **{k: d[k] for k in ('t', 'r3', 'oof', 'n_from', 'valid_h', 'thin')}), sort_keys=True, default=str)
    return hashlib.sha256(o.encode()).hexdigest()


def file_sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def stage_sync():
    """make_arms を train.parquet から作り直し、既存の arms.pkl の腕 (判定の後に手で足した D_r3 を含む) と中身が全部同じことを確かめてから、
    考察レビューで足す腕 (NEW_ARMS_R1) だけを加えて書き直す。新しい K-set の割りが既存の割りと独立なことを 2×2 で確かめる"""
    from scipy.stats import chi2_contingency
    pa = os.path.join(OUT, 'arms.pkl')
    pv1 = os.path.join(OUT, 'arms_v1.pkl')
    pj = os.path.join(EV, 'arms_sync.json')
    assert not os.path.exists(pj), f'{pj} は書き済み'
    old = pickle.load(open(pa, 'rb'))
    TT = pd.read_parquet(os.path.join(OUT, 'train.parquet'))
    new = make_arms(TT)
    rep = dict(prop='PROP-133', stage='考察レビュー 1 巡目の腕の追加 (M1 K-set の割り直し・S3 B_ctx0・S4 D_r3 をコードに)',
               arms_pkl_sha_before=file_sha(pa), sig={}, same={}, added=list(NEW_ARMS_R1))
    for k, d in old.items():
        if k.startswith('_'):
            continue
        a, b = arm_sig(d), arm_sig(new[k])
        rep['sig'][k] = a; rep['same'][k] = a == b
    bad = [k for k, v in rep['same'].items() if not v]
    assert not bad, ('make_arms の作り直しが既存の腕と違う', bad)
    assert set(k for k in new if not k.startswith('_')) - set(k for k in old if not k.startswith('_')) == set(NEW_ARMS_R1)
    rep['meta_same'] = {k: old['_meta'][k] == new['_meta'][k] for k in old['_meta']}
    assert all(rep['meta_same'].values()), rep['meta_same']
    rep['C_b_equals_C_qids'] = set(old['C_b']['qids']) == set(old['C']['qids'])
    rep['C_a_has_holdx_c1'] = int(TT[TT.qid.isin(old['C_a']['qids'])].kind.isin(['c1q', 'c1s']).any())
    # ---- 新しい割りの独立 (C1 の材料の塊 = c1q ∪ c1s、構造ごとの側か = #p134h の割り)
    q = TT[TT.kind.isin(['c1q', 'c1s'])].drop_duplicates('qid')
    cl = q.drop_duplicates('cluster')
    nb = cl.cluster.map(lambda c: sha_bit(f'{c}#p133k2')).values
    tabs = {}
    for nm, ob in (('side_p134h (c1s か)', (cl.kind == 'c1s').values.astype(int)),
                   ('crc #p133k (旧の K-set)', cl.cluster.map(lambda c: crc(f'{c}#p133k') % 2).values),
                   ('crc #p133n の偶奇 (C1 の並び)', cl.cluster.map(lambda c: crc(f'{c}#p133n') % 2).values),
                   ('crc #p133f % 5 (5 割り)', cl.cluster.map(lambda c: crc(f'{c}#p133f') % 5).values)):
        ct = pd.crosstab(ob, nb)
        p = float(chi2_contingency(ct.values)[1]) if ct.shape[1] > 1 and ct.shape[0] > 1 else float('nan')
        tabs[nm] = dict(table={str(i): {str(j): int(ct.loc[i, j]) for j in ct.columns} for i in ct.index}, chi2_p=p)
    # 旧の K-set の割りは構造ごとの側と同じ (M1 の再現)
    old_k = cl.cluster.map(lambda c: crc(f'{c}#p133k') % 2).values
    rep['old_kset_equals_side'] = dict(c1s=sorted(set(old_k[(cl.kind == 'c1s').values].tolist())), c1q=sorted(set(old_k[(cl.kind == 'c1q').values].tolist())))
    rep['indep'] = tabs
    for nm, t in tabs.items():
        assert t['chi2_p'] > 1e-3, ('新しい K-set の割りが既存の割りと独立でない', nm, t)
    # K-set の中 (C の C1 の構造ごとの側の問い) の半分
    rep['kset2'] = new['_meta2']
    rep['kset_old'] = old['_meta']['kset']
    if not os.path.exists(pv1):
        pickle.dump(old, open(pv1, 'wb'))
    rep['arms_v1_pkl_sha'] = file_sha(pv1)
    assert rep['arms_v1_pkl_sha'] == rep['arms_pkl_sha_before'], 'arms_v1.pkl が今の arms.pkl と違う'
    pickle.dump(new, open(pa, 'wb'))
    rep['arms_pkl_sha_after'] = file_sha(pa)
    rep['sig_new'] = {k: arm_sig(new[k]) for k in NEW_ARMS_R1}
    rep['summary_new'] = {k: arm_summary(TT, new[k]) for k in NEW_ARMS_R1}
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=_j)
    log('sync', rep['kset2'], {k: v['chi2_p'] for k, v in tabs.items()})


# ---------------------------------------------------------------- fc (P3 の計算し直し)
def ev1_rr(LY, pred):
    """EV1 の分子ごとの RR (seed ごと) → (E の枠, per[seed, mol])"""
    E = F4.ev1_frame()
    F = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=['molecule_id', 'key', 'mkey', 'A_a_rank'])
    F['molecule_id'] = F.molecule_id.astype(str); F['y'] = LY['ev1']
    per = []
    for sd in sorted(pred['ev1']):
        r = FT.ranks(F, pred['ev1'][sd][0])
        per.append(FT.rr(pd.Series(r).reindex(E.molecule_id).fillna(0).values))
    return E, np.array(per)


def stage_fc():
    import p114_map as MP
    import p119_score as PS
    J = PS._J
    LY = pickle.load(open(os.path.join(OUT, 'lanes_ymk.pkl'), 'rb'))
    E = None
    R = {}
    for a in ('A_prime', 'Ar71', 'Ar50'):
        pr = pickle.load(open(os.path.join(OUT, 'arms', a, 'pred.pkl'), 'rb'))['pred']
        E, per = ev1_rr(LY, pr)
        R[a] = per
    for a in R:
        E[a] = R[a].mean(0)
    cells = {'C1': (['ev1'], 'C1')}
    out = dict(prop='PROP-133', stage='p133-rule-fc の追記 (P3 の確率を A′ と K-LC の腕の EV1.C1 の対の SE で計算し直す、腕の差の前)',
               read='A′・Ar71・Ar50 (A′ の H を K-LC の規則で間引いた腕) の EV1 の点だけ。他の腕の予測は読まない', pairs={})
    c1 = E.layer == 'C1'
    for b in ('Ar71', 'Ar50'):
        bb, s = J.boot_cell_v119(E.assign(_d=E.A_prime - E[b]), 'C1', '_d', cells, F4.NB, F4.BSEED, MP.Boot)
        dsd = float((E.A_prime - E[b])[c1].std(ddof=1))
        out['pairs'][f'A_prime-{b}'] = dict(C1_pt=s['d'], C1_se_cluster=s['se'], C1_sd_mol=dsd, n=s['n'])
    out['A_prime_C1_level'] = float(E.A_prime[c1].mean())
    out['A_prime_C1_sd_mol'] = float(E.A_prime[c1].std(ddof=1))
    sig = sorted({round(v['C1_se_cluster'], 4) for v in out['pairs'].values()})
    out['sigma_c_measured'] = sig
    rng = np.random.default_rng(1)
    n_sim = 400_000
    sim = {}
    for sc in sig:
        for mu in (0.010, 0.007, 0.0):
            znp, zu, zw = (rng.standard_normal(n_sim) for _ in range(3))
            dnp = mu + sc * np.sqrt(2) * znp; du = mu + sc * np.sqrt(2) * zu
            dd = (241 * dnp + 250 * du) / 491
            w = sc * np.abs(zw)
            sim[f'sc{sc}_mu{mu}'] = dict(gt_2w=round(float((dd > 2 * w).mean()), 3), revert_with_np_exception=round(float(((dd < -2 * w) & (dnp < 0)).mean()), 3))
    out['p_gt_2w'] = sim
    out['p_gt_2w_registered'] = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-rule/forecast.json')))['predictions']['P3']['p_gt_2w']
    out['method'] = ('o_rule_power2.revert() と同じ模型 (EV1.C1 全体 = (241 np + 250 未使用) / 491、各側の SE = σ_c √2、w = σ_c |z|)。'
                     'σ_c = A′ − Ar の EV1.C1 の塊の bootstrap の SE (8 seed の平均どうし)')
    p = os.path.join(ROOT, 'experiments/evidence/p133-rule/forecast_p3.json') if not SMOKE else os.path.join(EV, 'forecast_p3.json')
    assert not os.path.exists(p), f'{p} は書き済み'
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('forecast_p3', json.dumps(out['pairs']), json.dumps(sim))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prep', 'bit', 'arm', 'fc', 'sync'])
    ap.add_argument('--arm')
    a = ap.parse_args()
    if a.stage == 'arm':
        stage_arm(a.arm)
    else:
        dict(prep=stage_prep, bit=stage_bit, fc=stage_fc, sync=stage_sync)[a.stage]()
