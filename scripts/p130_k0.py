"""PROP-130 段 0 の GPU の前の前検査 K0a・K0b (.venv、CPU、数分。止める線にしない、外れたら司令へ)。
読みは experiments/evidence/p130-k0/k0_rule_v2.json (承認後・値を見る前に固定、作りは k0_rule.json) に従う。
  K0a 層の目印: A の段の 17 列の分子の集約で層 (C1 vs C2) の判別器を (a) H だけ (b) H ∪ J の主の問い (c) H ∪ J-alt ∪ J-c1x で学び、
      jnp_c1 の P(C2) の平均を比べる (主 = 層の重み、副 = 重みなし)。J の主の問いの数 (除外ごと) もここで数える (gen51・noe1 は K1)
  K0b C2a の機序: e1 の学習の外の panel (MB32・MM2-A・jnp_c1) で、DB の候補だけの中の正解の MRR を e1_raw と δ_thin の点で比べる
      (δ_thin の ranker は p128-rule の thin の値で H の base 全体から学び直す。PROP-128 の保存の OOF と ranks で identity を確かめる)
出力: experiments/evidence/p130-k0/k0.json (集計値だけ。分子ごとの表は書かない)
usage: CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv/bin/python scripts/p130_k0.py
"""
import json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import metric  # noqa: E402
import p123_fit as P  # noqa: E402
import p120_fit as FT  # noqa: E402
import p130_g0 as G  # noqa: E402
from p120_feat import A_FEATS, F_HP  # noqa: E402

PR = G.PR
EV = os.path.join(ROOT, 'experiments/evidence/p130-k0')
FEAT = os.path.join(PR, 'p128/feat')
FEAT120_ORIG = P.FEAT120
P.FEAT120 = FEAT; P.FEATC = FEAT                      # h_table を δ の表 (p128/feat) に向ける (p128_fit と同じ)
COLS17 = A_FEATS + F_HP
from p116_r0 import KEY_CAP  # noqa: E402  a_out の正解に依存する経路 = 正解の行で rank_fz > KEY_CAP かつ from_pc (p123_b2_aout と同じ定義)
LANE_GRP = {'C1_mm2a': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'C1_jnp': ['jnp_c1'], 'C2a_mb32': ['mb32'],
            'C2b_e180': ['e180_400', 'rest_0', 'rest_1', 'rest_2']}
NW = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
T0 = time.time()


def log(*a):
    print(f'[p130 k0 {time.time()-T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- J の主の問い
def j_queries():
    """J-alt・J-e180 の c2、J-c1x の c1 の問い (分子) と除外ごとの数。返り値: {set: DataFrame(molecule_id, layer, keep, 各除外の旗)}, counts"""
    from rdkit import DataStructs
    tr = {l: pd.read_parquet(os.path.join(PR, f'p096/panels/{l}/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str))
          for l in ('h', 'j_alt', 'j_e180')}
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    msg = pd.read_csv(os.path.join(os.path.dirname(PR), 'external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=['smiles', 'fold'])
    allsmi = list(msg.smiles.astype(str)) + [s for l in ('j_alt', 'j_e180') for s in tr[l].smiles.astype(str)] + list(mem.smiles.astype(str))
    K = G.keys_of(allsmi)
    log('keys', len(K))
    msg['key'] = msg.smiles.astype(str).map(K)
    tv = set(msg[msg.fold.isin(['train', 'val'])].key.dropna())
    lane_k, lane_f = set(), []
    for g, ls in LANE_GRP.items():
        d = mem[mem.lane.isin(ls)]
        lane_k |= set(k for k in (K[s] for s in d.smiles.astype(str)) if k)
        lane_f += [f for f in G.fps(d.smiles.astype(str).tolist()) if f is not None]
    FH = [f for f in G.fps(tr['h'].smiles.astype(str).tolist()) if f is not None]
    out, cnt = {}, {}
    for l in ('j_alt', 'j_e180'):
        t = tr[l].drop_duplicates('molecule_id')
        assert t.molecule_id.is_unique and len(t) == len(tr[l]), (l, '正解の行が分子で一意でない')
        ks = t.smiles.astype(str).map(K)
        F = G.fps(t.smiles.astype(str).tolist())
        tc_lane = G.maxsim(F, lane_f); tc_h = G.maxsim(F, FH)
        info = pd.DataFrame(dict(molecule_id=t.molecule_id.values, key=ks.values,
                                 lane_ov=(ks.isin(lane_k).values | (np.nan_to_num(tc_lane) >= 0.85)),
                                 msg_in=ks.isin(tv).values, h085=(np.nan_to_num(tc_h) >= 0.85))).set_index('molecule_id')
        out[l] = info
    # c2 の問い: A の集合 (A_a_inB) に正解、層 = truth_flags.f_pool
    Q, A = {}, {}
    for l in ('j_alt', 'j_e180'):
        a = pd.read_parquet(os.path.join(PR, f'p118/a_out/{l}.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'y', 'from_pc'] + [c for c in COLS17 if c != 'A_a_gap'])
        assert 'rank_fz' in a.columns
        a['molecule_id'] = a.molecule_id.astype(str)
        a = a[a.A_a_inB].drop(columns='A_a_inB').reset_index(drop=True)
        a['A_a_gap'] = a.A_a - a.groupby('molecule_id').A_a.transform('max')
        tf = {}
        for line in open(os.path.join(PR, f'p117/feat/{l}.jsonl')):
            r = json.loads(line); tf[str(r['molecule_id'])] = r.get('truth_flags')
        g = a.groupby('molecule_id').agg(inset=('y', 'any'))
        pc = a[a.y & a.from_pc.astype(bool) & (a.rank_fz > KEY_CAP)].molecule_id.unique()
        g['pc_truth'] = g.index.isin(pc)
        g['layer'] = [('none' if tf.get(m) is None else ('C2a' if tf[m].get('f_pool') else 'C2b')) for m in g.index]
        info = out[l].reindex(g.index)
        assert info.key.notna().mean() > 0.99, (l, '正解の key が引けない分子')
        g = g.join(info[['lane_ov', 'msg_in', 'h085']].fillna(False).astype(bool))
        g['keep'] = g.inset & (g.layer != 'none') & ~g.lane_ov & ~g.msg_in & ~g.h085 & ~g.pc_truth
        Q[l] = g; A[l] = a
        cnt[l] = dict(n_mol=int(len(g)), inset=int(g.inset.sum()), inset_by_layer={k: int(v) for k, v in g[g.inset].layer.value_counts().items()},
                      excl_lane_ov=int((g.inset & g.lane_ov).sum()), excl_msg=int((g.inset & g.msg_in).sum()), excl_h085=int((g.inset & g.h085).sum()),
                      excl_from_pc=int((g.inset & g.pc_truth).sum()),
                      keep=int(g.keep.sum()), keep_by_layer={k: int(v) for k, v in g[g.keep].layer.value_counts().items()})
    # c1 の問い: J-c1x (J-alt の構造) の表に正解
    x = pd.read_parquet(os.path.join(FEAT, 'j_c1x.parquet'), columns=['molecule_id', 'key', 'y'] + COLS17)
    x['molecule_id'] = x.molecule_id.astype(str)
    xa = pd.read_parquet(os.path.join(PR, 'p123/a_out/j_c1x.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'y', 'from_pc', 'rank_fz'])
    xa['molecule_id'] = xa.molecule_id.astype(str); xa = xa[xa.A_a_inB]
    assert len(xa) == len(x), ('j_c1x: p123/a_out の A_a_inB と p128/feat の行数が違う', len(xa), len(x))
    gx = x.groupby('molecule_id').agg(inset=('y', 'any'))
    gx['pc_truth'] = gx.index.isin(xa[xa.y & xa.from_pc.astype(bool) & (xa.rank_fz > KEY_CAP)].molecule_id.unique())
    info = out['j_alt'].reindex(gx.index)
    assert info.key.notna().all(), 'J-c1x が J-alt に居ない'
    gx = gx.join(info[['lane_ov', 'msg_in', 'h085']].astype(bool))
    gx['layer'] = 'C1'
    gx['keep'] = gx.inset & ~gx.lane_ov & ~gx.msg_in & ~gx.h085 & ~gx.pc_truth
    Q['j_c1x'] = gx; A['j_c1x'] = x
    cnt['j_c1x'] = dict(n_mol=int(len(gx)), inset=int(gx.inset.sum()), excl_lane_ov=int((gx.inset & gx.lane_ov).sum()),
                        excl_msg=int((gx.inset & gx.msg_in).sum()), excl_h085=int((gx.inset & gx.h085).sum()),
                        excl_from_pc=int((gx.inset & gx.pc_truth).sum()), keep=int(gx.keep.sum()))
    return Q, A, cnt


# ---------------------------------------------------------------- K0a
def clf(Atr, y, w, sd):
    import lightgbm as lgb
    return lgb.train(dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,
                          bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1,
                          num_threads=NW), lgb.Dataset(Atr, y.astype(int), weight=w), num_boost_round=200)


def wvec(meta):
    return P.weights(pd.DataFrame(dict(qid=meta.index.values, layer=meta.layer.values)))


def agg_all(F, cols, qcol='molecule_id'):
    F = F.copy(); F['qid'] = F[qcol]; F['layer'] = 'C1'; F['f'] = -1
    A, _ = P.agg_feats(F, pd.Series(True, index=F.index), cols)
    return A


def boot_mean_diff(d, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def k0a(Q, A):
    X, base, cnt = P.h_table()
    assert cnt == {'C1': 250, 'C2a': 654, 'C2b': 239}, ('H の base が δ と違う', cnt)
    out = dict(h_base=cnt)
    # identity: β″_abs の列・重みなし・H だけ・p120/feat の jnp_c1 → p123 pc2 の値
    AH_abs, mH_abs = P.agg_feats(X, base, P.F_ABS)
    J0 = pd.read_parquet(os.path.join(FEAT120_ORIG, 'jnp_c1.parquet')); J0['molecule_id'] = J0.molecule_id.astype(str)
    AJ0 = agg_all(J0, P.F_ABS)[AH_abs.columns]
    yv = (mH_abs.layer == 'C1').values
    pj = np.mean([1 - clf(AH_abs, yv, None, sd).predict(AJ0) for sd in (7, 17, 27)], 0)
    out['identity_pc2_b2abs'] = dict(value=float(pj.mean()), ref=0.6437162859584371, ok=bool(abs(pj.mean() - 0.6437162859584371) < 1e-9))
    log('identity pc2', out['identity_pc2_b2abs'])
    assert out['identity_pc2_b2abs']['ok'], 'K0a の器が p123 の P(C2) を再現しない'
    # 17 列の集約
    AH, mH = P.agg_feats(X, base, COLS17)
    parts = {'h': (AH, mH[['layer']])}
    for l in ('j_alt', 'j_e180', 'j_c1x'):
        keep = set(Q[l].index[Q[l].keep])
        F = A[l][A[l].molecule_id.isin(keep)].copy()
        F['qid'] = l + ':' + F.molecule_id; F['layer'] = F.molecule_id.map(Q[l].layer); F['f'] = -1
        Aj, mj = P.agg_feats(F, pd.Series(True, index=F.index), COLS17)
        assert len(Aj) == len(keep), (l, len(Aj), len(keep))
        parts[l] = (Aj[AH.columns], mj[['layer']])
    assert all(np.isfinite(parts['h'][0]['n_cand'])) and parts['h'][0].shape[1] == 86
    JN = {'p128_feat': pd.read_parquet(os.path.join(FEAT, 'jnp_c1.parquet'))}
    a1 = pd.read_parquet(os.path.join(PR, 'p118/a_out/jnp_c1.parquet'))
    a1 = a1[a1.A_a_inB].reset_index(drop=True); a1['A_a_gap'] = a1.A_a - a1.groupby('molecule_id').A_a.transform('max')
    JN['p118_aout'] = a1
    AJN = {}
    for k, J in JN.items():
        J['molecule_id'] = J.molecule_id.astype(str)
        AJN[k] = agg_all(J, COLS17)[AH.columns]
        assert len(AJN[k]) == 250, (k, len(AJN[k]))
    XC = pd.read_parquet(os.path.join(FEAT, 'j_c1np.parquet')); XC['molecule_id'] = XC.molecule_id.astype(str)
    AJN['j_c1np'] = agg_all(XC, COLS17)[AH.columns]
    arms = {'a': ['h'], 'b': ['h', 'j_alt', 'j_e180', 'j_c1x'], 'c': ['h', 'j_alt', 'j_c1x']}
    res = {}
    PJ = {}
    for arm, ss in arms.items():
        Atr = pd.concat([parts[s][0] for s in ss]); mtr = pd.concat([parts[s][1] for s in ss])
        y = (mtr.layer == 'C1').values
        n_by = {ly: int(n) for ly, n in mtr.layer.value_counts().items()}
        for wn in ('layer_w', 'unw'):
            w = wvec(mtr) if wn == 'layer_w' else None
            ms = [clf(Atr, y, w, sd) for sd in (7, 17, 27)]
            r = dict(n_q=int(len(Atr)), n_by_layer=n_by)
            for k, AJ in AJN.items():
                p = np.array([1 - m.predict(AJ) for m in ms])
                PJ[(arm, wn, k)] = p.mean(0)
                r[k] = dict(pc2_mean=float(p.mean()), pc2_by_seed=[float(v) for v in p.mean(1)], frac_gt05=float((p.mean(0) > 0.5).mean()))
            # 学習の中の層ごとの P(C2) (記述)
            ph = np.mean([1 - m.predict(Atr) for m in ms], 0)
            r['insample_pc2'] = {ly: float(ph[(mtr.layer == ly).values].mean()) for ly in n_by}
            src = np.concatenate([[s] * len(parts[s][0]) for s in ss])
            r['insample_pc2_by_src'] = {s: float(ph[src == s].mean()) for s in ss if (src == s).any()}
            assert all(len(parts[s][0]) > 0 for s in ss), (arm, '空の集合')
            res[(arm, wn)] = r
            log('k0a', arm, wn, {k: round(r[k]['pc2_mean'], 4) for k in AJN})
    out['arms'] = {f'{a}|{w}': v for (a, w), v in res.items()}
    out['diff'] = {}
    for wn in ('layer_w', 'unw'):
        for arm in ('b', 'c'):
            for k in AJN:
                d = PJ[(arm, wn, k)] - PJ[('a', wn, k)]
                lo, hi = boot_mean_diff(d)
                out['diff'][f'{arm}-a|{wn}|{k}'] = dict(d=float(d.mean()), lo=lo, hi=hi, frac_up=float((d > 0).mean()))
    prim = out['diff']['b-a|layer_w|p128_feat']['d']; sec = out['diff']['b-a|unw|p128_feat']['d']
    out['reading'] = dict(primary_b_minus_a=prim, over_line_primary=bool(prim > 0.03), secondary_b_minus_a=sec, over_line_secondary=bool(sec > 0.03),
                          to_commander=bool(prim > 0.03),
                          note='主 = 層の重み (k0_rule.json)。jnp_c1 の P(C2) の差は判別器の代理で、δ_J の C そのものの P(C2) (論点 7 (iii)) は段 2 の凍結の前に別に測る')
    return out


# ---------------------------------------------------------------- K0b
def mrr_within(D, col, grp):
    D = D[[grp, col, 'A_a_rank', 'mkey', 'key', 'y']].copy()
    D['k'] = D.mkey.fillna('#' + D.key)
    D = D.sort_values([grp, col, 'A_a_rank'], ascending=[True, False, True], kind='stable').drop_duplicates([grp, 'k'])
    D['pos'] = D.groupby(grp).cumcount() + 1
    t = D[D.y].groupby(grp).pos.min()
    return pd.Series(np.where(t <= 25, 1 / t, 0), index=t.index), t


def k0b():
    import lightgbm as lgb
    R = json.load(open(os.path.join(EV, 'p128_rule_copy.json')))
    X, base, cnt = P.h_table()
    o = pickle.load(open(os.path.join(PR, 'p128/fit/oof.pkl'), 'rb'))
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all(), 'oof.pkl と H の表がずれる'
    E1 = R['thin']['feats']
    assert E1 == [c for c in X.columns if c.startswith('e1__') and not c.startswith('e1__xs_')] and len(E1) == 121
    out = dict(identity={})
    # identity (1): 保存の OOF の thin で H の DB の中の MRR
    X['e1t_raw'] = o['raw_thin']
    B = X[base & X.e1_raw.notna()]
    lay = X[base].drop_duplicates('qid').set_index('qid').layer
    id1 = {}
    for col, nm in (('e1_raw', 'e1_raw'), ('e1t_raw', 'thin')):
        rr, _ = mrr_within(B, col, 'qid')
        for ly in ('C1', 'C2a'):
            v = float(rr[rr.index.isin(set(lay.index[lay == ly]))].mean())
            ref = R['rulecheck_single'][nm][ly]
            id1[f'{nm}_{ly}'] = dict(value=v, ref=ref, ok=bool(abs(v - ref) < 1e-12))
    out['identity']['h_oof_within_db'] = id1
    log('identity 1', {k: v['ok'] for k, v in id1.items()})
    assert all(v['ok'] for v in id1.values()), 'K0b の順位の器が p128 rulecheck を再現しない'
    # thin の ranker を H の base 全体で (p128_fit stage run と同じ)
    Tb = X[base].reset_index(drop=True)

    def train(T, feats, mv, sd, n):
        p = FT.prm(feats, sd); p['monotone_constraints'] = list(mv)
        b = lgb.train(p, lgb.Dataset(T[feats], T.y.astype(int), weight=P.weights(T), free_raw_data=False), num_boost_round=n)
        assert b.current_iteration() == n
        return b
    tb = [train(Tb, E1, [0] * len(E1), sd, R['thin']['n_trees']) for sd in R['thin']['seeds']]
    log('thin rankers', len(tb))
    lanes = ['mb32', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1']
    FL = {}
    for l in lanes:
        F = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any() and F.e1_raw.notna().any(), (l, '正解か e1_raw が無い')
        F['e1t_raw'] = np.mean([b.predict(F[E1], raw_score=True) for b in tb], 0)
        g = F.groupby('molecule_id', sort=False).e1t_raw
        F['e1t_rank'] = g.rank(ascending=False, method='min'); F['e1t_gap'] = F.e1t_raw - g.transform('max')
        FL[l] = F
    # identity (2): δ_thin の腕 seed 7 の正解の順位が p128/pred/ranks.pkl と全分子一致
    dt = R['delta_thin']
    X['e1t_rank'] = X.groupby('qid', sort=False).e1t_raw.rank(ascending=False, method='min')
    X['e1t_gap'] = X.e1t_raw - X.groupby('qid', sort=False).e1t_raw.transform('max')
    assert dt['rows'] == 'base'
    bst = train(X[base].reset_index(drop=True), dt['feats'], dt['mono'], 7, dt['n_trees'])
    rk = pickle.load(open(os.path.join(PR, 'p128/pred/ranks.pkl'), 'rb'))['rk'][('delta_thin', 7)]
    id2 = {}
    for l, F in FL.items():
        t = FT.ranks(F, bst.predict(F[dt['feats']]))
        mine = {m: int(v) for m, v in t.items()}
        ref = {m: v for (ll, m), v in rk.items() if ll == l}
        id2[l] = dict(n=len(ref), equal=bool(mine == ref))
    out['identity']['delta_thin_seed7_ranks'] = id2
    log('identity 2', id2)
    assert all(v['equal'] for v in id2.values()), 'δ_thin の lane の点が p128 の保存の順位を再現しない'
    # K0b の本体: DB の中の MRR、e1_raw vs thin
    grp = {'MB32 (C2a)': ['mb32'], 'MM2-A (C1)': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'jnp_c1 (C1 np)': ['jnp_c1']}
    out['panels'] = {}
    for nm, ls in grp.items():
        D = pd.concat([FL[l].assign(gm=l + ':' + FL[l].molecule_id) for l in ls], ignore_index=True)
        n_mol = D.gm.nunique()
        Ddb = D[D.e1_raw.notna()]
        r_e, t_e = mrr_within(Ddb, 'e1_raw', 'gm'); r_t, t_t = mrr_within(Ddb, 'e1t_raw', 'gm')
        assert (r_e.index == r_t.index).all()
        d = (r_e - r_t).values
        lo, hi = boot_mean_diff(d)
        out['panels'][nm] = dict(n_mol=int(n_mol), n_truth_in_db=int(len(r_e)), mrr_e1_raw=float(r_e.mean()), mrr_thin=float(r_t.mean()),
                                 d_e1raw_minus_thin=float(d.mean()), lo=lo, hi=hi,
                                 top1_e1_raw=float((t_e == 1).mean()), top1_thin=float((t_t == 1).mean()),
                                 n_better_e1=int((d > 0).sum()), n_better_thin=int((d < 0).sum()))
        log('k0b', nm, out['panels'][nm])
    # 読みの v2 (k0_rule_v2.json): MM2-A と MB32 を並べて CI で。(a) どちらかの下端 > 0.02 (b) どちらの上端も < 0.02 (c) 読めない
    LN = 0.02
    rd = {nm: out['panels'][nm] for nm in ('MM2-A (C1)', 'MB32 (C2a)')}
    if any(v['lo'] > LN for v in rd.values()):
        case = 'a'
    elif all(v['hi'] < LN for v in rd.values()):
        case = 'b'
    else:
        case = 'c'
    out['reading'] = dict(rule='k0_rule_v2.json reading_v2', line=LN, case=case,
                          case_text={'a': '学習外でも e1 の ranker が上 (C が e1 の ranker の判断を再現できていない) → 段 2 の後に R_J',
                                     'b': 'C2a の量の仮説が弱い (P3 → 0)。知識の活用の値はこれで決めない',
                                     'c': '読めない (機序は未分離)'}[case],
                          per_panel={nm: dict(d=v['d_e1raw_minus_thin'], lo=v['lo'], hi=v['hi'], lo_gt_line=bool(v['lo'] > LN), hi_lt_line=bool(v['hi'] < LN))
                                     for nm, v in rd.items()},
                          mb32_point_descriptive=out['panels']['MB32 (C2a)']['d_e1raw_minus_thin'],
                          blind=False, to_commander=True,
                          note='e1_raw は H ∪ J-e180 で学んだ e1 の ranker の点、thin は H の 1,143 問いで 121 列から学び直した点。どちらも MB32・MM2-A・jnp_c1 の学習の外。盲検でない (v1 で値が出ている、k0_rule_v2.json blind)')
    return out


def main():
    assert metric.rdkit_version_ok()
    p = os.path.join(EV, 'k0.json')
    assert not os.path.exists(p), f'{p} は書き済み (上書きしない)'
    assert os.path.exists(os.path.join(EV, 'k0_rule.json')) and os.path.exists(os.path.join(EV, 'k0_rule_v2.json')), '読みの固定 (k0_rule.json・k0_rule_v2.json) が先'
    Q, A, cnt = j_queries()
    for l, lo in (('j_alt', 300), ('j_e180', 900), ('j_c1x', 100)):
        assert cnt[l]['keep'] >= lo, (l, '除外の後の問いが見込みより桁違いに少ない (配線の誤り)', cnt[l])
    log('j queries', json.dumps(cnt, ensure_ascii=False))
    res = dict(prop='PROP-130', stage='p130-k0 (K0a・K0b、GPU の前、止める線にしない)', rule='experiments/evidence/p130-k0/k0_rule_v2.json (+ k0_rule.json の k0a・k0b の作り)',
               j_queries=cnt)
    tot = {'C1': cnt['j_c1x']['keep']}
    for l in ('j_alt', 'j_e180'):
        for ly, n in cnt[l]['keep_by_layer'].items():
            tot[ly] = tot.get(ly, 0) + n
    res['j_queries_total_before_gen_noe1'] = tot
    res['k0a'] = k0a(Q, A)
    res['k0b'] = k0b()
    json.dump(res, open(p, 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ('j_queries_total_before_gen_noe1',)}, ensure_ascii=False))
    print(json.dumps(res['k0a']['reading'], ensure_ascii=False)); print(json.dumps(res['k0b']['reading'], ensure_ascii=False))


if __name__ == '__main__':
    main()
