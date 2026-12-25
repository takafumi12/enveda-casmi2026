"""PROP-134 段 3 (c): 守りの e1 の窓 (e1w) の終端の確認・θ の選び直し・δ+守り@up1 の測定 (.venv、CPU)。

δ@up1 (scripts/p134/fit.py、Data Registry `delta_up1`) に c127.guard を掛ける。e1 の点は案 (i) の engine 1 自身の窓
(scripts/p134/e1_up1.py --stage wlanes|wh → data/processed/p134/e1_up1/<lane>_w.parquet、δ の表と同じ行の順) を表の行に付ける。
  --stage check  : (1) H の C2b の正解が engine 1 の窓の pool の行 (pid ≥ 0) に居ないこと (旧 p120_e1h の H2 (b) と同じ検査を窓の全体で)
                   (2) 表の上で C2b の正解の行に e1 の点が付く分子を数え、生成 (pid < 0) の分だけであること → e1w_check.json
  --stage freeze : 値 (EV1・守りの組の δ+守り) を見る前に θ の格子・選び方・読み方・予測を固定 → guard_rule.json (上書き禁止)
                   格子 = p128 freeze と同じ式 (δ@up1 の H の OOF の 8 seed の確率・raw の平均の「C の 1 位 − e1 の元の 1 位」の raw の差、
                   e の pos ≥ 2 の問いの分位 q25〜q90 + 0・∞)
  --stage run    : H の OOF で θ を選び (選ぶ半分 = p128_fit.half_of の 0)、読む半分で確かめ、θ_sel を δ@up1 の先頭 8 本に掛けて
                   EV1・守り 3 つで δ+守り − δ (塊の paired bootstrap・τ・hi_s)・上書き数 (C の 1 位が正解 ∧ 発火) を旧 δ と並べる → guard.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/guard.py --stage check|freeze|run
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit as FIT  # noqa: E402  (scripts/p134/fit.py)

D, P, FT = FIT.D, FIT.P, FIT.FT
PR = P.PR
FEAT, FEAT_OLD = FIT.FEAT, FIT.FEAT_OLD
E1W = os.path.join(PR, 'p134/e1_up1')
POOL_META = os.path.join(PR, 'kaggle_assets/casmi26-p103-assets/casmi26-v2-pool/pool_meta.parquet')   # engine 1 の pool (712,916 行)
EVR = FIT.EVR
OUT = FIT.OUT
SEEDS8 = FIT.SEEDS8
W = FIT.W
LANES = FIT.LANES
NB, BSEED = 2000, 20261108
T0 = time.time()


def log(*a):
    print(f'[p134 guard {time.time()-T0:.0f}s]', *a, flush=True)


def attach_e1(F, lane):
    """δ の表 (p134/feat/<lane>、e1 の列は NaN) に e1w の点を行の順で付ける"""
    E = pd.read_parquet(os.path.join(E1W, f'{lane}_w.parquet'))
    assert len(E) == len(F), (lane, len(E), len(F))
    assert (E.molecule_id.astype(str).values == F.molecule_id.astype(str).values).all(), (lane, '分子の並びが違う')
    assert (E.key.values == F.key.values).all(), (lane, 'key の並びが違う')
    assert F.e1_rank.isna().all(), (lane, '表に e1 の点が既にある')
    F = F.copy()
    for c in ('e1_raw', 'e1_rank', 'e1_gap'):
        F[c] = E[c].values
    assert (F.e1_rank == 1).any(), (lane, 'e1top が 0')
    return F


def h_x():
    X, base, cnt = FIT.h_table(FEAT)
    parts = []
    for ln in ('h', 'h_c1'):
        m = (X.lane == ln).values
        ix = np.where(m)[0]
        assert (np.diff(ix) == 1).all(), 'h_table の行が lane ごとに連続でない'
        parts.append(attach_e1(X.iloc[ix], ln))
    X2 = pd.concat(parts)
    assert (X2.index == X.index).all()
    return X2, base, cnt


def guard_pos_ids(ids, F, pr, rw, grid):
    """c127.guard を 1 本の (確率, raw) に掛け、id ごとの正解の位置 (25 超・居ない = 0)・発火・C の 1 位が正解を θ ごとに"""
    from c127.guard import ranked_table, guard
    Dd = pd.DataFrame(dict(m=ids, s=pr, r=rw, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                           e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values))
    Rt = ranked_table(Dd, drop_nosmiles=False)
    mids = sorted(set(ids))
    pos, fire = {}, {}
    for i, th in enumerate(grid):
        Xg, info = guard(Rt, th)
        t = Xg[Xg.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
        pos[i] = np.where((t >= 1) & (t <= 25), t, 0)
        fire[i] = info.fire.reindex(mids).fillna(False).values.astype(bool)
    return mids, pos, fire


# ---------------------------------------------------------------- check
def stage_check():
    import e1_up1 as E1U
    from p120_feat import mkeys
    X, base, _ = h_x()
    q = X.drop_duplicates('qid').set_index('qid')
    PM = pd.read_parquet(POOL_META, columns=['key', 'src', 'pid'])
    assert (PM.pid.values == np.arange(len(PM))).all() and len(PM) == 712916
    res = dict(prop='PROP-134', stage='p134-base 段 3 (c) e1w の終端の確認', pool_meta=os.path.relpath(POOL_META, PR), lanes={})
    for ln in ('h', 'h_c1'):
        R, _ = E1U.recs(ln, '_up1_e1w')
        F = X[X.lane == ln]
        tru = F[F.y].groupby('molecule_id').mkey.apply(lambda s: set(s.dropna()))
        lay = q[q.lane == ln].set_index('molecule_id').layer
        out = {}
        for ly in sorted(lay.unique()):
            ms = [m for m in lay.index[lay == ly] if m in R]
            smi, own, isg = [], [], []
            for m in ms:
                _, ks, pid, _, s = R[m]
                smi += list(s); own += [m] * len(s); isg += list(np.asarray(pid) < 0)
            mk = mkeys(smi) if smi else []
            hit_pool, hit_gen, hit_pool_rows = set(), set(), []
            pids = [p for m in ms for p in np.asarray(R[m][2])]
            for m, k, g, pp in zip(own, mk, isg, pids):
                if k is not None and k in tru.get(m, set()):
                    (hit_gen if g else hit_pool).add(m)
                    if not g:
                        hit_pool_rows.append(dict(molecule_id=m, pid=int(pp), src=int(PM.src.values[pp]), pool_key=str(PM.key.values[pp]),
                                                  truth_keys=sorted(F[(F.molecule_id == m) & F.y].key.astype(str)), mkey=k))
            Fl = F[F.molecule_id.isin(lay.index[lay == ly])]
            tab = Fl[Fl.y & Fl.e1_raw.notna()].molecule_id.unique()
            tab_top = Fl[Fl.y & (Fl.e1_rank == 1)].molecule_id.unique()
            out[ly] = dict(mols=int((lay == ly).sum()), mols_in_window=len(ms), window_rows=len(smi),
                           truth_in_window_pool_mols=len(hit_pool), truth_in_window_gen_mols=len(hit_gen),
                           table_truth_with_e1_mols=int(len(tab)), table_truth_e1top_mols=int(len(tab_top)),
                           table_truth_with_e1_not_gen=int(len(set(tab) - hit_gen)),
                           pool_hits=hit_pool_rows if ly == 'C2b' else len(hit_pool_rows))
            log(ln, ly, out[ly])
        res['lanes'][ln] = out
    c2b = res['lanes']['h'].get('C2b', {})
    hits = c2b.get('pool_hits', [])
    # 旧 p120_e1h の窓に同じ pid が居たか (旧の H2 (b) は IK14 の Y の印で数えたので、互変異性体で IK14 が違う行は数えていない)
    e_old = pickle.load(open(os.path.join(PR, 'p120/e1h/e1h.pkl'), 'rb'))['res']
    for h in hits:
        o = e_old.get(('h', h['molecule_id'])) or {}
        pid_o = np.asarray(o.get('pid', []))
        top = set(np.asarray(o.get('top_idx', [])).tolist())
        h['in_old_window'] = bool((pid_o == h['pid']).any())
        h['in_old_top60'] = bool(any(i in top for i in np.where(pid_o == h['pid'])[0]))
    train_only = [h for h in hits if h['src'] == 1]
    unexplained = [h for h in hits if not (h['src'] != 1 and h['pool_key'] not in h['truth_keys'] and h['in_old_window'])]
    res['H2b'] = dict(pool_hits_train_only=len(train_only), pool_hits_coconut_tautomer=len(hits) - len(train_only), unexplained=len(unexplained))
    res['H2b_pass'] = bool(not train_only and not unexplained)
    res['reading'] = ('H の C2b の正解が engine 1 の窓の pool の行に居るかを metric key で窓の全体で数えた (旧 p120_e1h の H2 (b) は IK14 の Y の印で上位 60)。'
                      'up1 で落とすべき pool の train だけの行 (src = 1) は 0 であること、残りは COCONUT の行 (src 2/3) で IK14 が正解と違う互変異性体 '
                      '(metric key では同じ) かつ旧の窓にも居た物だけであることを確かめる (層の印が IK14 で付いた旧からの癖、up1 の漏れではない)。'
                      '表で C2b の正解に e1 の点が付くのは、それと生成 (pid < 0) で正解が出た分子 (旧の gen51 の型)')
    os.makedirs(EVR, exist_ok=True)
    json.dump(res, open(os.path.join(EVR, 'e1w_check.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    assert res['H2b_pass'], ('H2 (b): H の C2b の正解が pool の train だけの行 / 説明できない pool の行に居る → 司令へ', res['H2b'], hits)
    log('check 通過', c2b)


# ---------------------------------------------------------------- freeze
def stage_freeze():
    p = os.path.join(EVR, 'guard_rule.json')
    assert not os.path.exists(p), f'{p} は書き済み (上書きしない)'
    assert not os.path.exists(os.path.join(EVR, 'guard.json'))
    chk = json.load(open(os.path.join(EVR, 'e1w_check.json')))
    assert chk['H2b_pass']
    X, base, cnt = h_x()
    R134 = json.load(open(os.path.join(EVR, 'fit_rule.json')))
    assert cnt == R134['train']['queries']
    o = pickle.load(open(os.path.join(OUT, 'oof.pkl'), 'rb'))
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
    pm = np.mean([o['oof'][sd][0] for sd in FIT.OOF_SEEDS], 0); rm = np.mean([o['oof'][sd][1] for sd in FIT.OOF_SEEDS], 0)
    _, info = D.ranked_oof(X, base, pm, rm)
    g = info.gap[(info.e_pos >= 2) & info.gap.notna()]
    qv = {f'q{int(q*100)}': float(np.quantile(g, q)) for q in (0.25, 0.5, 0.75, 0.9)}
    grid = [0.0, qv['q25'], qv['q50'], qv['q75'], qv['q90'], float('inf')]
    R128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    S128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1/s1.json')))
    hv = D.half_of(X[base])
    nh = {h: int(sum(v == h for v in hv.values())) for h in (0, 1)}
    R_ = dict(
        prop='PROP-134', stage='p134-base 段 3 (c) 守りの規則', created=time.strftime('%Y-%m-%d %H:%M'),
        frozen_before='EV1・守り 3 つの δ+守り@up1 の順位・RR と H の OOF の守りの曲線を見る前 (格子は H の OOF の gap の分位だけ、p128 freeze と同じ)',
        e1='案 (i): engine 1 自身の窓 (hinj --mode identity、up1 の部品・除き) の 9c′ の点 (H は 5 割りの OOF) の上位 60 を metric key で表の行へ '
           '(p134/e1_up1/<lane>_w.parquet、Data Registry e1_up1_w)。e1top = e1_rank == 1',
        theta=dict(grid=grid, labels=['0', 'q25', 'q50', 'q75', 'q90', 'inf'], quantiles=qv, n_q_epos_ge2=int(len(g)), n_q=int(len(info)),
                   n_q_no_e=int((info.e_pos == 0).sum()), old_grid=R128['theta']['grid'], old_theta_sel=S128['guard']['theta_sel'],
                   old_theta_value=S128['guard']['theta_value'],
                   source='δ@up1 の H の OOF (p134/fit/oof.pkl、8 seed の確率・raw の平均) の「C の 1 位 − e1 の元の 1 位」の raw の差、e の pos ≥ 2'),
        half=dict(rule='p128_fit.half_of を H の base の問いに (正解の metric key の crc32 % 2、同じ構造の h と h_c1 は同じ半分)。0 = 選ぶ・1 = 読む',
                  n_struct=nh),
        choose=('H の OOF の選ぶ半分の (δ+守り − δ) の D_H = 0.2·C1 + 0.3·C2a + 0.3·C2b (問いの RR を 8 seed の (確率, raw) ごとに守りを掛けて平均、'
                'base の問い = OOF の在る問い) が最大の θ (同点は小さい θ = 格子の先)。EV1・FC1・守りの組は選択に使わない (§2.2)'),
        read_check=('読む半分の D_H(θ_sel) > 0 なら δ+守り@up1 = θ_sel。θ_sel = 0 なら δ+守り@up1 = δ@up1 (守り off) と記す。'
                    'θ_sel ≠ 0 で読む半分の D_H ≤ 0 なら θ を替えず EV1 の数は記述にして司令へ (自動で切り替えない、p127 の (b) の型)'),
        apply=('δ@up1 の先頭 8 本 (p134/fit/models/delta_up1_s{7..77}.txt) の (確率, raw) に seed ごとに c127.guard(θ_sel) を掛け、分子の RR を 8 本で平均 '
               '(p128 stage_run・p126_s0 と同じ)。θ = 0 の位置が fit の ranks.pkl と全分子・全 seed で一致を assert (H4)。'
               '記述: まとめた C (8 本の確率・raw の平均に守り = LB の実物の形) の D_EV1'),
        measure=dict(main='δ+守り@up1 − δ@up1 の D_EV1 とセル (EV1 1,571、塊の paired bootstrap 2,000 回・層ごとに独立に引いて足す、judge.contrast_v119)、'
                          'τ = SD_seed(D_EV1 の差) / √8、CI = hi_s。この対の差の SE を §3.1 の SE の目標 (≤ 0.0035) の実測として記す '
                          '(守りの差は層に偏るので目標の読みに使わない、§3.1)',
                     guards='守り 3 つ (p119 の D3 のセル、旧と同じ分子) で δ+守り@up1 − δ@up1 と旧 (p128 の δ+守り(θ q50) − δ、p128/pred/ranks.pkl の GP)',
                     overwrite='上書き = C の 1 位が正解 ∧ 発火 (正解を 2 位へ落とす)・救い = C の 1 位が正解でない ∧ 発火 ∧ 守りの後の 1 位が正解。'
                               '8 seed の平均の分子数を層 (EV1 のセル・守りの lane) ごとに、両腕 (旧 δ の θ q50・δ@up1 の θ_sel) で並べる',
                     K5='守りの e1_raw (e1top の行) の分布と θ_sel での発火の割合を旧と up1 で (MM2-A・E180・H)',
                     h_old='記述: 旧 δ の H の OOF (p128/fit/oof.pkl・旧の e1) に旧の格子で同じ曲線'),
        forecast=dict(D_EV1_guard_minus_delta=[0.005, -0.005, 0.015], C1=[0.02, 0.0, 0.05], C2a=[0.01, -0.01, 0.03], C2b=[-0.005, -0.02, 0.0],
                      theta_sel='q50 か q75', fire_rate_ev1=[0.12, 0.05, 0.2],
                      src='[仮] p128-s1 の読む半分 (J-c1np +0.089・MB32 +0.069・C2b −0.007)・p134-audit-c (守りは C1・C2a で得・C2b で損)。'
                          'EV1 の C1 は J-c1np より e1 の 1 位の正解率が高い見込みで得は小さめ、C2b は E180 より recall が高く損が出やすい'),
    )
    os.makedirs(EVR, exist_ok=True)
    json.dump(R_, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('guard_rule.json を書いた', grid, nh)


# ---------------------------------------------------------------- run
def curve_h(X, base, oofd, seeds, grid, hv):
    """H の OOF の問いごとの RR (θ ごと、seed 平均)・発火・上書き"""
    F = X[base]
    ids = F.qid.values
    RR, FI, OW = {}, {}, {}
    for sd in seeds:
        pr, rw = oofd[sd]
        mids, pos, fire = guard_pos_ids(ids, F, pr[F.index], rw[F.index], grid)
        for i in range(len(grid)):
            RR.setdefault(i, []).append(FT.rr(pos[i])); FI.setdefault(i, []).append(fire[i])
            OW.setdefault(i, []).append((pos[0] == 1) & fire[i])
    qa = pd.Series(mids)
    lay = F.drop_duplicates('qid').set_index('qid').layer.reindex(mids).values
    mol = F.drop_duplicates('qid').set_index('qid').molecule_id.reindex(mids).values
    half = np.array([hv[m] for m in mol])
    out = {}
    for i in range(len(grid)):
        rr = np.mean(RR[i], 0); rr0 = np.mean(RR[0], 0)
        d = rr - rr0
        o = {}
        for h, hs in (('choose', [0]), ('read', [1]), ('both', [0, 1])):
            mk = np.isin(half, hs)
            cl = {ly: float(d[mk & (lay == ly)].mean()) for ly in W}
            o[h] = dict(**cl, D_H=float(sum(W[ly] * cl[ly] for ly in W)), n={ly: int((mk & (lay == ly)).sum()) for ly in W})
        o['fire_rate'] = float(np.mean(FI[i])); o['overwrite_mean'] = {ly: float(np.mean([ow[lay == ly].sum() for ow in OW[i]])) for ly in W}
        out[i] = o
    return out, qa


def per_seed_lanes(FL, grid, iset, models, feats):
    """lane ごと・seed ごとの守りの位置 (θ の添字 iset)。戻り {(i, sd, l): {m: pos}}・発火・θ=0 の位置"""
    GP, GF = {}, {}
    for sd, bst in models.items():
        for l, F in FL.items():
            pr = bst.predict(F[feats]); rw = bst.predict(F[feats], raw_score=True)
            mids, pos, fire = guard_pos_ids(F.molecule_id.values, F, pr, rw, [grid[i] for i in iset])
            for j, i in enumerate(iset):
                GP[(i, sd, l)] = dict(zip(mids, pos[j])); GF[(i, sd, l)] = dict(zip(mids, fire[j]))
    return GP, GF


def stage_run():
    import lightgbm as lgb
    import p114_map as MP
    import p119_score as PS
    J = PS._J
    R = json.load(open(os.path.join(EVR, 'guard_rule.json')))
    RF = json.load(open(os.path.join(EVR, 'fit_rule.json')))
    pout = os.path.join(EVR, 'guard.json')
    assert not os.path.exists(pout), f'{pout} は書き済み (上書きしない)'
    grid, TL = R['theta']['grid'], R['theta']['labels']
    feats, n_trees = RF['features'], RF['n_trees']
    # ---- H の OOF で θ を選ぶ
    X, base, cnt = h_x()
    o = pickle.load(open(os.path.join(OUT, 'oof.pkl'), 'rb'))
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
    hv = D.half_of(X[base])
    cur, _ = curve_h(X, base, o['oof'], FIT.OOF_SEEDS, grid, hv)
    ch = [cur[i]['choose']['D_H'] for i in range(len(grid))]
    isel = next(i for i in range(len(grid)) if ch[i] >= max(ch) - 1e-12)
    ifull = next(i for i in range(len(grid)) if cur[i]['both']['D_H'] >= max(cur[j]['both']['D_H'] for j in range(len(grid))) - 1e-12)
    rd = cur[isel]['read']['D_H']
    if isel == 0:
        outcome = 'θ_sel = 0 → δ+守り@up1 = δ@up1 (守り off)'
    elif rd > 0:
        outcome = 'θ_sel ≠ 0 かつ読む半分の D_H > 0 → δ+守り@up1 = θ_sel'
    else:
        outcome = '外れ: θ_sel ≠ 0 だが読む半分の D_H ≤ 0 → EV1 の数は記述、司令へ'
    log('θ', TL[isel], grid[isel], outcome, 'choose', [round(x, 4) for x in ch], 'read', round(rd, 4))
    # 記述: 旧 δ の H の OOF (旧の e1・旧の格子)
    Xo, base_o, _ = FIT.h_table(FEAT_OLD)
    oo = pickle.load(open(os.path.join(PR, 'p128/fit/oof.pkl'), 'rb'))
    assert (oo['qid'] == Xo.qid.values).all() and (oo['base'] == base_o.values).all()
    cur_old, _ = curve_h(Xo, base_o, oo['oof']['delta'], P.SEEDS8, R['theta']['old_grid'], D.half_of(Xo[base_o]))
    # ---- 守りを δ@up1 の先頭 8 本に
    models = {}
    for sd in SEEDS8:
        b = lgb.Booster(model_file=os.path.join(OUT, 'models', f'delta_up1_s{sd}.txt'))
        assert b.current_iteration() == n_trees
        models[sd] = b
    FL = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        FL[l] = attach_e1(F, l)
    iset = sorted({0, isel, TL.index('q50')})
    GP, GF = per_seed_lanes(FL, grid, iset, models, feats)
    rk = pickle.load(open(os.path.join(OUT, 'pred', 'ranks.pkl'), 'rb'))['rk']
    for sd in SEEDS8:
        for l in LANES:
            for m, v in GP[(0, sd, l)].items():
                assert v == rk.get((sd, l, m), 0), ('H4: θ = 0 が fit の順位と違う', sd, l, m)
    log('H4 通過 (θ = 0 = fit の ranks.pkl)')

    def rrmat(keys, i):
        return np.array([FT.rr([GP[(i, sd, l)].get(m, 0) for l, m in keys]) for sd in SEEDS8])

    def firemat(keys, i):
        return np.array([[bool(GF[(i, sd, l)].get(m, False)) for l, m in keys] for sd in SEEDS8])

    def posmat(keys, i):
        return np.array([[GP[(i, sd, l)].get(m, 0) for l, m in keys] for sd in SEEDS8])
    # ---- EV1
    E = FIT.ev1_frame()
    ke = list(zip(E.lane, E.molecule_id))
    res = dict(prop='PROP-134', stage='p134-base 段 3 (c) δ+守り@up1', theta=dict(sel=TL[isel], value=grid[isel], outcome=outcome,
               choose_D_H=dict(zip(TL, ch)), read_D_H=rd, full_H_sel=TL[ifull], curve_H={TL[i]: cur[i] for i in range(len(grid))},
               curve_H_old={R['theta']['labels'][i]: cur_old[i] for i in range(len(R['theta']['old_grid']))}), ev1={}, guards={}, overwrite={})
    E['d8'] = rrmat(ke, 0).mean(0)
    for i in iset:
        if i == 0:
            continue
        nm = 'g8' if i == isel else f'g8_{TL[i]}'
        perg = rrmat(ke, i); per0 = rrmat(ke, 0)
        E[nm] = perg.mean(0)
        c = J.contrast_v119(E, nm, 'd8', FIT.CELLS_EV1, W, NB, BSEED, MP.Boot)
        ds = np.array([sum(W[cc] * float((perg[k] - per0[k])[E.layer.values == cc].mean()) for cc in W) for k in range(len(SEEDS8))])
        tau = float(ds.std(ddof=1) / np.sqrt(len(ds)))
        reps = {cc: J.boot_cell_v119(E.assign(_d=E[nm] - E.d8), cc, '_d', FIT.CELLS_EV1, NB, BSEED, MP.Boot)[0] for cc in W}
        Db = J.d3_v119(reps, W)
        fire = firemat(ke, i); p0 = posmat(ke, 0); pg = posmat(ke, i)
        lay = E.layer.values
        res['ev1'][TL[i]] = dict(
            D_EV1_level=FIT.d_ev1(E, nm), D_EV1_level_delta=FIT.d_ev1(E, 'd8'),
            diff=J.summ_v117(c['D3']['d'], Db, tau=tau), tau_seed=tau,
            cells={cc: dict(n=c[cc]['n'], pt=c[cc]['d'], lo=c[cc]['lo'], hi=c[cc]['hi'], se=c[cc]['se'],
                            level=float(E.loc[lay == cc, nm].mean()), level_delta=float(E.loc[lay == cc, 'd8'].mean())) for cc in W},
            fire_rate=float(fire.mean()), fire_rate_by_cell={cc: float(fire[:, lay == cc].mean()) for cc in W},
            overwrite={cc: float(((p0 == 1) & fire)[:, lay == cc].sum(1).mean()) for cc in W},
            rescue={cc: float(((p0 != 1) & fire & (pg == 1))[:, lay == cc].sum(1).mean()) for cc in W},
            by_source={f'{ly}|{s}': float((g[nm] - g.d8).mean()) for (ly, s), g in E.groupby(['layer', 'source'])})
        log('EV1', TL[i], json.dumps(res['ev1'][TL[i]]['diff'], default=float), {cc: round(c[cc]['d'], 4) for cc in W})
    # 記述: まとめた C (8 本の確率・raw の平均) に守り (LB の実物の形)
    if isel != 0:
        Fe = FL['ev1']
        pm = np.mean([models[sd].predict(Fe[feats]) for sd in SEEDS8], 0)
        rm = np.mean([models[sd].predict(Fe[feats], raw_score=True) for sd in SEEDS8], 0)
        mids, pos, _ = guard_pos_ids(Fe.molecule_id.values, Fe, pm, rm, [0.0, grid[isel]])
        a0 = pd.Series(FT.rr(pos[0]), index=mids).reindex(E.molecule_id).fillna(0).values
        a1 = pd.Series(FT.rr(pos[1]), index=mids).reindex(E.molecule_id).fillna(0).values
        res['ev1_agg'] = dict(D_EV1_delta=FIT.d_ev1(E.assign(_a=a0), '_a'), D_EV1_guard=FIT.d_ev1(E.assign(_a=a1), '_a'),
                              note='まとめた C (8 本の確率・raw の平均) に守り。seed ごとの平均とは別の量 (記述)')
    # ---- 守り 3 つ (旧と同じ分子)
    G = FIT.guard_frame()
    kg = list(zip(G.new_lane, G.molecule_id))
    G['new'] = rrmat(kg, 0).mean(0)
    old = pickle.load(open(os.path.join(PR, 'p128/pred/ranks.pkl'), 'rb'))
    R128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    io = R128['theta']['labels'].index('q50')
    ko = list(zip(G.lane, G.molecule_id))
    po0 = np.array([[old['GP'][(0, sd, l)].get(m, 0) for l, m in ko] for sd in P.SEEDS8])
    pog = np.array([[old['GP'][(io, sd, l)].get(m, 0) for l, m in ko] for sd in P.SEEDS8])
    fo = np.array([[bool(old['GF'][(io, sd, l)].get(m, False)) for l, m in ko] for sd in P.SEEDS8])
    G['old0'] = FT.rr(po0).mean(0); G['oldg'] = FT.rr(pog).mean(0)
    assert np.allclose(G.old0.values, G.old.values), '旧 δ の θ = 0 が p128 の s1_per_mol と違う'
    co = PS.contrast(G, 'oldg', 'old0'); co.pop('grid27', None)
    gl = G.lane.map(lambda l: 'mm2a' if l.startswith('mm2a') else 'mb32' if l == 'mb32' else 'e180').values
    res['guards']['old_q50'] = dict(contrast={cc: co[cc] for cc in ('C1', 'C2a', 'C2b')}, D3=co['D3'], fire_rate=float(fo.mean()),
                                    overwrite={g: float(((po0 == 1) & fo)[:, gl == g].sum(1).mean()) for g in ('mm2a', 'mb32', 'e180')},
                                    rescue={g: float(((po0 != 1) & fo & (pog == 1))[:, gl == g].sum(1).mean()) for g in ('mm2a', 'mb32', 'e180')})
    for i in iset:
        if i == 0:
            continue
        nm = f'g_{TL[i]}'
        G[nm] = rrmat(kg, i).mean(0)
        c = PS.contrast(G, nm, 'new'); c.pop('grid27', None)
        fire = firemat(kg, i); p0 = posmat(kg, 0); pg = posmat(kg, i)
        res['guards'][f'up1_{TL[i]}'] = dict(contrast={cc: c[cc] for cc in ('C1', 'C2a', 'C2b')}, D3=c['D3'], fire_rate=float(fire.mean()),
                                            overwrite={g: float(((p0 == 1) & fire)[:, gl == g].sum(1).mean()) for g in ('mm2a', 'mb32', 'e180')},
                                            rescue={g: float(((p0 != 1) & fire & (pg == 1))[:, gl == g].sum(1).mean()) for g in ('mm2a', 'mb32', 'e180')})
        log('守り', TL[i], {cc: round(c[cc]['d'], 4) for cc in ('C1', 'C2a', 'C2b')})
    # ---- K5: e1top の e1_raw の分布 (旧 p128/feat と up1)
    k5 = {}
    for l in ('mm2a_0', 'e180_400', 'ev1'):
        F = FL[l]
        k5[l] = dict(up1=[float(x) for x in np.nanquantile(F.e1_raw[F.e1_rank == 1], [0.1, 0.5, 0.9])])
        fo_ = os.path.join(FEAT_OLD, f'{l}.parquet')
        if os.path.exists(fo_):
            Fo = pd.read_parquet(fo_, columns=['e1_raw', 'e1_rank'])
            k5[l]['old'] = [float(x) for x in np.nanquantile(Fo.e1_raw[Fo.e1_rank == 1], [0.1, 0.5, 0.9])]
    k5['h'] = dict(up1=[float(x) for x in np.nanquantile(X.e1_raw[base & (X.e1_rank == 1)], [0.1, 0.5, 0.9])],
                   old=[float(x) for x in np.nanquantile(Xo.e1_raw[base_o & (Xo.e1_rank == 1)], [0.1, 0.5, 0.9])])
    res['K5_e1top_raw_q10_50_90'] = k5
    res['forecast'] = R['forecast']
    keep = ['lane', 'molecule_id', 'layer', 'cl', 'source', 'd8'] + [c for c in E.columns if c.startswith('g8')]
    E[keep].to_parquet(os.path.join(OUT, 'pred', 'ev1_guard_per_mol.parquet'))
    json.dump(res, open(pout, 'w'), indent=1, ensure_ascii=False, default=float)
    log('guard.json を書いた', pout)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['check', 'freeze', 'run'])
    dict(check=stage_check, freeze=stage_freeze, run=stage_run)[ap.parse_args().stage]()
