"""PROP-134 段 3 (b): δ@up1 (守りなし) の学習と基準の測定 (.venv、CPU)。p128_fit の δ の器 (150 列・単調・重み・木の規則・
H の割り) を up1 の表 (data/processed/p134/feat) に向ける包み。p128_fit・p123_fit は変えない (FEAT の束縛だけ差し替える)。
  --stage freeze : 値 (EV1・守りの順位) を見る前に固定 → experiments/evidence/p134-base/fit_rule.json (上書き禁止)
                   学習の問い (h_table の base、旧と同じ規則)・150 列・木の数 (seed 7 の 5 割りの早期停止の中央値)・16 seed・
                   lane・セル・床・橋の式。H の 5 割りの OOF (8 seed、割りごとの早期停止 = p128 freeze と同じ) → p134/fit/oof.pkl
  --stage run    : 16 seed を H の base 全体で学び (木は固定)、重みを p134/fit/models/ に、EV1・守り 6 lane の順位 →
                   p134/fit/pred/{ranks.pkl,per_mol.parquet}、D_EV1 (先頭 8 本)・セル・SE (塊の bootstrap 2,000、hi_s)・床 (8/8 × 200)・
                   橋 (旧 δ = p128 の 8 本 と 守り 3 つ・H の OOF) → experiments/evidence/p134-base/fit.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/fit.py --stage freeze
       (試し: P134_SMOKE=1 P134_FIT_EVR=<scratchpad> P134_FIT_OUT=<scratchpad> … = 問い 1/8・seed 4 本)
"""
import argparse, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_fit as D  # noqa: E402

P, FT = D.P, D.FT
PR = P.PR
FEAT_OLD = os.path.join(PR, 'p128/feat')
FEAT = os.path.join(PR, 'p134/feat')
SMOKE = os.environ.get('P134_SMOKE') == '1'
EVR = os.environ.get('P134_FIT_EVR', os.path.join(ROOT, 'experiments/evidence/p134-base'))
OUT = os.environ.get('P134_FIT_OUT', os.path.join(PR, 'p134/fit'))
SEEDS16 = [7, 17, 27, 37, 47, 57, 67, 77, 87, 97, 107, 117, 127, 137, 147, 157]   # 先頭 8 本 = P.SEEDS8 (δ と同じ)
if SMOKE:
    SEEDS16 = [7, 17, 27, 37]
SEEDS8 = SEEDS16[:len(SEEDS16) // 2]
OOF_SEEDS = SEEDS8
LANES = ['ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
OLD_LANE = {'mm2a_0': 'mm2a_0', 'mm2a_1': 'mm2a_1', 'mm2a_2': 'mm2a_2', 'mb32': 'mb32', 'e180_400': 'e180_400',
            'rest_0': 'e180_rest1172', 'rest_1': 'e180_rest1172', 'rest_2': 'e180_rest1172'}
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
CELLS_EV1 = {'C1': (['ev1'], 'C1'), 'C2a': (['ev1'], 'C2a'), 'C2b': (['ev1'], 'C2b')}
NB, BSEED = 2000, 20261108
N_SPLIT = 200
T0 = time.time()


def log(*a):
    print(f'[p134 fit {time.time()-T0:.0f}s]', *a, flush=True)


def h_table(feat):
    """δ の h_table (p123_fit.h_table) を表の dir だけ替えて呼ぶ (束縛し直し、呼んだ後に戻す)"""
    a, b = P.FEAT120, P.FEATC
    P.FEAT120 = P.FEATC = feat
    try:
        return P.h_table()
    finally:
        P.FEAT120, P.FEATC = a, b


def stage_freeze():
    os.makedirs(EVR, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    p = os.path.join(EVR, 'fit_rule.json')
    assert not os.path.exists(p), f'{p} は書き済み (上書きしない)'
    assert SMOKE or 'scratchpad' not in EVR
    X, base, cnt = h_table(FEAT)
    R128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    if SMOKE:
        base = base & (X.qid.map(lambda q: zlib.crc32(q.encode()) % 8) == 0)
    E1 = D.e1cols(X.columns)
    F_D = D.COMMON + E1 + D.M6
    assert F_D == R128['arms']['delta']['feats'], 'δ の 150 列が p128-rule と違う'
    for c in F_D:
        assert np.isfinite(X.loc[base, c].fillna(0).values).all(), ('無限の値', c)
        assert X.loc[base, c].notna().any(), ('学習の問いで全欠けの列', c)
    mv = D.mono_vec(F_D)
    assert mv == R128['arms']['delta']['mono']
    T = X[base].reset_index(drop=True)
    nb = []
    for k in range(5):
        bst = D.train(T[T.f != k], F_D, mv, 7, None, V=T[T.f == k])
        nb.append(int(bst.best_iteration))
    n_trees = int(np.median(nb))
    log('trees', n_trees, nb, '| p128', R128['arms']['delta']['n_trees'])
    # H の 5 割りの OOF (p128 freeze と同じ: 割りごとの早期停止、8 seed)
    lay = X[base].drop_duplicates('qid').set_index('qid').layer
    oof = {}
    for sd in OOF_SEEDS:
        pr_, rw_ = np.full(len(X), np.nan), np.full(len(X), np.nan)
        for k in range(5):
            bst = D.train(T[T.f != k], F_D, mv, sd, None, V=T[T.f == k])
            ev = X.index[base & (X.f == k)]
            pr_[ev] = bst.predict(X.loc[ev, F_D], num_iteration=bst.best_iteration)
            rw_[ev] = bst.predict(X.loc[ev, F_D], num_iteration=bst.best_iteration, raw_score=True)
        oof[sd] = (pr_, rw_)
        q = P.qrr(X, pd.Series(pr_, index=X.index), base)
        log('oof', sd, {ly: round(float(q[lay.index[lay == ly]].mean()), 4) for ly in ('C1', 'C2a', 'C2b')})
    pickle.dump(dict(oof=oof, qid=X.qid.values, base=base.values), open(os.path.join(OUT, 'oof.pkl'), 'wb'))
    R_ = dict(
        smoke=SMOKE, prop='PROP-134', stage='p134-base (δ@up1 の学習の規則)', created=time.strftime('%Y-%m-%d %H:%M'),
        frozen_before='EV1・守り 6 lane の順位・RR を見る前 (H の OOF は木の数の規則と同じ段で出す、p128 freeze と同じ)',
        feat_dir='data/processed/p134/feat (p134-feat の 150 列の表)', features=F_D, mono=mv,
        train=dict(queries=cnt, n=int(sum(cnt.values())), p128=R128['train']['queries']['base'],
                   rule='p123_fit.h_table の base (use ∧ 正解が A の集合に居る ∧ ~noe1 ∧ ~gen51、noe1・gen51 は旧の e1h = δ と同じ規則)',
                   weights='C1 0.25・C2a 0.375・C2b 0.375 (問いに等しく、行数で割る)', params='p117-rule の lgbm (p128_fit.prm)'),
        n_trees=n_trees, n_trees_by_fold=nb, n_trees_p128=R128['arms']['delta']['n_trees'],
        n_trees_rule='seed 7 の 5 割り (crc32(cid) % 5) の早期停止 (100) の best_iteration の中央値 (δ と同じ規則を up1 の表で)',
        seeds16=SEEDS16, seeds_base=SEEDS8, oof_seeds=OOF_SEEDS,
        lanes=LANES,
        score=dict(rank='p120_fit.ranks (点の降順、同点は A_a の順位、metric key の重複を除き上位 25)。自然被覆 = 表に居ない分子・正解が集合に居ない分子は RR 0',
                   ev1='分子 = p134/panels/ev1/meta.parquet の 1,571、層 = meta.layer、塊 = roles_v1 structs.cluster (group_id で)',
                   D_EV1='0.2·C1 + 0.3·C2a + 0.3·C2b、先頭 8 本の分子ごとの RR の平均。SE = 塊の bootstrap 2,000 回 (層ごとに独立に引いて足す、judge.contrast_v119 + p114_map.Boot)、'
                         'τ = SD_seed(D_EV1(seed)) / √8、CI は hi_s (judge.summ_v117 の形、s = √(SE² + τ²))',
                   guard='守り 3 つ = p119 の D3 のセル (MM2-A の C1・MB32 の C2a・E180 (400 + rest1172) の C2b と C3)、分子 = p119/s1_per_mol_final (旧と同じ分子)'),
        floor='16 seed を 8 / 8 に 200 回 (rng 20261108) 分け、D_EV1 とセル (EV1 の C1・C2a・C2b) の 2 つの 8 本の平均の差の RMS。tie の線 = 2 × 床',
        bridge=dict(guard='δ@up1 (先頭 8 本) − 旧 δ (p128/pred/s1_per_mol の delta = p128 の 8 本) を守り 3 つの同じ分子で (judge.contrast_v119、p119 の CELLS・W・塊)',
                    h_oof='δ@up1 の H の OOF − 旧 δ の OOF (p128/fit/oof.pkl) を両方の base に居る問いで、層ごと (p123_fit.boot_ci: 問いの bootstrap と seed の τ)',
                    line='H の OOF の層で −0.02〜+0.005 (p134-rule の予測 bridge_H_oof の幅)。外れたら束の替えの効きとして §6 に記す (止めない)'),
        predictions=dict(floor=[0.0034, 0.002, 0.005], ev1_C1=[0.65, 0.5, 0.8], ev1_C2a=[0.55, 0.4, 0.7], ev1_C2b=[0.25, 0.15, 0.4],
                         bridge_MM2A=[0.0, -0.02, 0.01], bridge_E180=[0.0, -0.01, 0.01], bridge_MB32=[0.0, -0.03, 0.03], bridge_H_oof=[-0.005, -0.02, 0.005],
                         src='p134-rule predictions_p134'))
    json.dump(R_, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('fit_rule.json を書いた', p)


# ---------------------------------------------------------------- run
def ev1_frame():
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'))
    S = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'cluster'])
    M = M.merge(S, on='group_id', how='left', validate='many_to_one')
    assert len(M) == 1571 and M.cluster.notna().all() and M.molecule_id.is_unique
    return pd.DataFrame(dict(lane='ev1', molecule_id=M.molecule_id.astype(str).values, panel='ev1', layer=M.layer.values,
                             cl=M.cluster.astype(str).values, source=M.source.values))


def guard_frame():
    S = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'panel', 'layer', 'cl'])
    S['molecule_id'] = S.molecule_id.astype(str)
    S = S[S.lane.isin(OLD_LANE)].reset_index(drop=True)
    O = pd.read_parquet(os.path.join(PR, 'p128/pred/s1_per_mol.parquet'), columns=['lane', 'molecule_id', 'delta'])
    O['molecule_id'] = O.molecule_id.astype(str)
    S = S.merge(O, on=['lane', 'molecule_id'], how='left', validate='one_to_one')
    assert S.delta.notna().all()
    S['new_lane'] = S.lane.map(OLD_LANE)
    return S.rename(columns={'delta': 'old'})


def d_ev1(E, col):
    return sum(W[c] * float(E.loc[E.layer == c, col].mean()) for c in W)


def stage_run():
    import p114_map as MP
    import p119_score as PS
    J = PS._J
    R = json.load(open(os.path.join(EVR, 'fit_rule.json')))
    assert R['smoke'] == SMOKE
    ps = os.path.join(EVR, 'fit.json')
    assert not os.path.exists(ps), f'{ps} は書き済み (上書きしない)'
    MD, PRED = os.path.join(OUT, 'models'), os.path.join(OUT, 'pred')
    os.makedirs(MD, exist_ok=True); os.makedirs(PRED, exist_ok=True)
    X, base, cnt = h_table(FEAT)
    o = pickle.load(open(os.path.join(OUT, 'oof.pkl'), 'rb'))
    if SMOKE:
        base = base & (X.qid.map(lambda q: zlib.crc32(q.encode()) % 8) == 0)
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
    assert cnt == R['train']['queries']
    feats, mv, n = R['features'], R['mono'], R['n_trees']
    FL = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), (l, '正解の行が 0')
        assert all(c in F.columns for c in feats), l
        FL[l] = F
    T = X[base].reset_index(drop=True)
    rk = {}
    for sd in SEEDS16:
        bst = D.train(T, feats, mv, sd, n)
        assert bst.current_iteration() == n
        bst.save_model(os.path.join(MD, f'delta_up1_s{sd}.txt'))
        for l, F in FL.items():
            t = FT.ranks(F, bst.predict(F[feats]))
            rk.update({(sd, l, m): int(v) for m, v in t.items()})
        log('seed', sd)
    pickle.dump(dict(rk=rk, seeds=SEEDS16, n_trees=n), open(os.path.join(PRED, 'ranks.pkl'), 'wb'))

    def rrcols(Fr, lanecol):
        per = np.array([FT.rr([rk.get((sd, l, m), 0) for l, m in zip(Fr[lanecol], Fr.molecule_id)]) for sd in SEEDS16])
        return per
    # ---- EV1
    E = ev1_frame()
    perE = rrcols(E, 'lane')
    i8 = [SEEDS16.index(s) for s in SEEDS8]
    E['d8'] = perE[i8].mean(0); E['z'] = 0.0
    E['r_post_d8'] = np.round(np.array([[rk.get((sd, 'ev1', m), 0) for m in E.molecule_id] for sd in SEEDS8]).mean(0), 3)
    for i, sd in enumerate(SEEDS16):
        E[f's{sd}'] = perE[i]
    assert (E.d8 > 0).any(), 'EV1 の RR が全 0 (配線)'
    c = J.contrast_v119(E, 'd8', 'z', CELLS_EV1, W, NB, BSEED, MP.Boot)
    ds = np.array([d_ev1(E, f's{sd}') for sd in SEEDS8])
    tau = float(ds.std(ddof=1) / np.sqrt(len(ds)))
    # 塊の bootstrap の D_EV1 の複製を作り直す (contrast_v119 は D の SE だけ返す)
    reps = {cc: J.boot_cell_v119(E.assign(_d=E.d8), cc, '_d', CELLS_EV1, NB, BSEED, MP.Boot)[0] for cc in W}
    Db = J.d3_v119(reps, W)
    main = J.summ_v117(c['D3']['d'], Db, tau=tau)
    ev1 = dict(D_EV1=main, tau_seed=tau, D_EV1_by_seed=dict(zip(map(str, SEEDS8), ds.tolist())),
               cells={cc: dict(n=c[cc]['n'], n_cl=c[cc]['n_cl'], pt=c[cc]['d'], lo=c[cc]['lo'], hi=c[cc]['hi'], se=c[cc]['se'],
                               **J.split_mrr_v119(E, 'd8', cc, CELLS_EV1)) for cc in W})
    # 記述: 源ごと・np-examples だけの C1・表に居ない分子
    ev1['by_source'] = {f'{ly}|{s}': dict(n=int(len(g)), mrr=float(g.d8.mean()), recall=float((g.r_post_d8 > 0).mean()))
                        for (ly, s), g in E.groupby(['layer', 'source'])}
    a_c1 = float(E[(E.layer == 'C1') & (E.source == 'np_examples')].d8.mean())
    ev1['D_EV1_C1_npex_only'] = float(0.2 * a_c1 + 0.3 * c['C2a']['d'] + 0.3 * c['C2b']['d'])
    ev1['n_mol_no_rows'] = int((~E.molecule_id.isin(set(FL['ev1'].molecule_id))).sum())
    ev1['n_mol_truth_in_set'] = int(E.molecule_id.isin(set(FL['ev1'].molecule_id[FL['ev1'].y])).sum())
    log('D_EV1', json.dumps(main, default=float), {cc: round(c[cc]['d'], 4) for cc in W})
    # ---- 床 (16 seed を 8 / 8 に 200 回)
    rng = np.random.default_rng(BSEED)
    lay = E.layer.values
    fl = {k: [] for k in ('D_EV1', 'C1', 'C2a', 'C2b')}
    for _ in range(N_SPLIT):
        ix = rng.permutation(len(SEEDS16)); a, b = ix[:len(ix) // 2], ix[len(ix) // 2:]
        ma, mb = perE[a].mean(0), perE[b].mean(0)
        cd = {cc: float(ma[lay == cc].mean() - mb[lay == cc].mean()) for cc in W}
        for cc in W:
            fl[cc].append(cd[cc])
        fl['D_EV1'].append(sum(W[cc] * cd[cc] for cc in W))
    floor = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in fl.items()}
    floor['tie_line'] = 2 * floor['D_EV1']
    log('床', floor)
    # ---- 守り 3 つ (旧と同じ分子) と橋
    G = guard_frame()
    perG = rrcols(G, 'new_lane')
    G['new'] = perG[i8].mean(0)
    G['r_post_new'] = np.round(np.array([[rk.get((sd, l, m), 0) for l, m in zip(G.new_lane, G.molecule_id)] for sd in SEEDS8]).mean(0), 3)
    cg = PS.contrast(G, 'new', 'old')
    cg.pop('grid27', None)
    gd = np.array([sum(PS.W[cc] * float((perG[SEEDS16.index(sd)][PS.cell_mask(G, cc)] - G.old[PS.cell_mask(G, cc)]).mean()) for cc in PS.W)
                   for sd in SEEDS8])
    tau_g = float(gd.std(ddof=1) / np.sqrt(len(gd)))
    guard = dict(level={cc: dict(new=float(G.loc[PS.cell_mask(G, cc), 'new'].mean()), old=float(G.loc[PS.cell_mask(G, cc), 'old'].mean()),
                                 n=int(PS.cell_mask(G, cc).sum())) for cc in ('C1', 'C2a', 'C2b', 'C3')},
                 bridge={cc: cg[cc] for cc in ('C1', 'C2a', 'C2b', 'C3')}, bridge_D3=dict(**cg['D3'], tau_seed_new=tau_g),
                 by_lane={l: dict(n=int(len(g)), new=float(g.new.mean()), old=float(g.old.mean()), d=float((g.new - g.old).mean()))
                          for l, g in G.groupby('lane')},
                 note='旧 δ の守りの lane は comp・除きなし、新は mb116 の comp・up1 の除き (候補の集合が違う、束の替えに含める)')
    log('守りの橋', {cc: round(cg[cc]['d'], 4) for cc in ('C1', 'C2a', 'C2b')})
    # ---- H の OOF の橋
    Xo, base_o, _ = h_table(FEAT_OLD)
    oo = pickle.load(open(os.path.join(PR, 'p128/fit/oof.pkl'), 'rb'))
    assert (oo['qid'] == Xo.qid.values).all() and (oo['base'] == base_o.values).all()
    Qn = {sd: P.qrr(X, pd.Series(o['oof'][sd][0], index=X.index), base) for sd in OOF_SEEDS}
    Qo = {sd: P.qrr(Xo, pd.Series(oo['oof']['delta'][sd][0], index=Xo.index), base_o) for sd in P.SEEDS8}
    ln = X[base].drop_duplicates('qid').set_index('qid').layer
    lo_ = Xo[base_o].drop_duplicates('qid').set_index('qid').layer
    com = ln.index.intersection(lo_.index)
    assert (ln[com] == lo_[com]).all(), 'H の問いの層が新旧で違う'
    hb = dict(n_new=int(len(ln)), n_old=int(len(lo_)), n_common=int(len(com)), layers={})
    for ly in ('C1', 'C2a', 'C2b'):
        qs = com[ln[com] == ly]
        dd = np.stack([(Qn[sn][qs] - Qo[so][qs]).values for sn, so in zip(OOF_SEEDS, P.SEEDS8[:len(OOF_SEEDS)])])
        b = P.boot_ci(dd, seed=1)
        b.update(new=float(np.mean([Qn[s][qs].mean() for s in OOF_SEEDS])), old=float(np.mean([Qo[s][qs].mean() for s in P.SEEDS8])),
                 new_all=float(np.mean([Qn[s][ln.index[ln == ly]].mean() for s in OOF_SEEDS])),
                 old_all=float(np.mean([Qo[s][lo_.index[lo_ == ly]].mean() for s in P.SEEDS8])),
                 in_line=bool(-0.02 <= b['d'] <= 0.005))
        hb['layers'][ly] = b
    log('H の OOF の橋', {ly: round(v['d'], 4) for ly, v in hb['layers'].items()})
    res = dict(prop='PROP-134', stage='p134-base (δ@up1)', smoke=SMOKE, n_trees=n, seeds16=SEEDS16, seeds_base=SEEDS8,
               train_queries=cnt, ev1=ev1, floor=floor, guard=guard, h_oof_bridge=hb, predictions=R['predictions'],
               models='data/processed/p134/fit/models/delta_up1_s{seed}.txt (16)', pred='data/processed/p134/fit/pred/')
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'cl', 'source', 'd8', 'r_post_d8'] + [f's{sd}' for sd in SEEDS16]
    E[keep].to_parquet(os.path.join(PRED, 'ev1_per_mol.parquet'))
    G[['lane', 'new_lane', 'molecule_id', 'panel', 'layer', 'cl', 'old', 'new', 'r_post_new']].to_parquet(os.path.join(PRED, 'guard_per_mol.parquet'))
    json.dump(res, open(ps, 'w'), indent=1, ensure_ascii=False, default=float)
    log('fit.json を書いた', ps)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['freeze', 'run'])
    dict(freeze=stage_freeze, run=stage_run)[ap.parse_args().stage]()
