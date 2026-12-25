"""PROP-129 段 4 (.venv、CPU): 130 との 2×2 の D (束_J = 150 + RELX 主 10 列・lambdarank を H + J の問いで)。§3.7。

  CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv/bin/python scripts/p129_s2.py --stage <stage>
stage:
  build : 130 の学習の表 (p130/fit/oof.pkl の qid の順 = H の base + J の 5 表) を組み直し、RELX の主 10 列を J の表に
          src/c129/relx.py で足す (j_c1x・j_c1np は p129/feat と一致を assert)。sel は oof.pkl の sel[delta_J]・sel[delta_Ja]
          (130 の主・記述の腕の問い)。問いの数・行数・層・割りを p130-rule と照合 → data/processed/p129/s2/tab.parquet (git 外)・
          eval の表 (tims300・j_np に RELX) → experiments/evidence/p129-s2/build.json
  i0    : 表の identity: 組み直した表で δ_J の seed 7 (150 列・binary・木 370) を学び直し、130 の保存の model
          (p130/c0/models/delta_J_s7.txt、sha256 を features.json と照合) と 9 lane の raw を比べる → p129-s2/i0.json
  trees : D (deltaLR_J) と D_a (deltaLR_Ja) を H ∪ J の f の 5 割り × 8 seed で早期停止 (metric None + 問いの重みつき MRR@25)。
          木の数 = seed 7 の 5 割りの best の中央値 (段 2 と同じ規則)。まとめた OOF から θ の格子 → p129/s2/oof/・p129-rule2/trees.json
  freeze: p129-rule2 の凍結 (panel の点を見る前、上書き禁止) → experiments/evidence/p129-rule2/rules.json
  run   : D・D_a × 8 seed を学習の問い全体で学び 9 lane・J-c1np・J-c1x・J-np・tims300 の raw → p129/s2/pred/
  score : 採点 (scripts/p129_s2_score.py、主 D − C・I・D − B・D − A・Da − Ca・H の OOF・I_dev・lib_nspec・M9・守り・LB の第 1 段)
          → experiments/evidence/p129-s2/s2.json (上書きしない)
"""
import argparse, hashlib, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p129_k as K  # noqa: E402
import p129_fit as FT  # noqa: E402
import c129  # noqa: E402
from c129 import R_MAIN  # noqa: E402

PR, B = K.PR, K.B
P130 = os.path.realpath(os.path.join(PR, 'p130'))
S2 = os.path.join(PR, 'p129', 's2')
OOFD = os.path.join(S2, 'oof'); PRED = os.path.join(S2, 'pred'); MODD = os.path.join(S2, 'models')
EVS = os.path.join(ROOT, 'experiments', 'evidence', 'p129-s2')
EVR = os.path.join(ROOT, 'experiments', 'evidence', 'p129-rule2')
SEEDS8 = K.SEEDS8
LANES9 = K.LANES9
EVAL = LANES9 + ['j_c1np', 'j_c1x', 'j_np', 'tims300']
SETS = ['h', 'h_c1', 'j_alt', 'j_e180', 'j_np', 'j_c1x', 'j_c1np']      # oof.pkl の qid の並び (build で assert)
JSRC = {'j_alt': os.path.join(P130, 'feat', 'j_alt.parquet'), 'j_e180': os.path.join(P130, 'feat', 'j_e180.parquet'),
        'j_np': os.path.join(P130, 'feat', 'j_np.parquet'), 'tims300': os.path.join(P130, 'feat', 'tims300.parquet'),
        'j_c1x': os.path.join(B, 'feat', 'j_c1x.parquet'), 'j_c1np': os.path.join(B, 'feat', 'j_c1np.parquet')}
ARMS = {'deltaLR_J': 'delta_J', 'deltaLR_Ja': 'delta_Ja'}          # D の腕 → 130 の sel (同じ問い)
N_TREES_130 = {'delta_J': 370, 'delta_Ja': 316}
NTH_MODEL = FT.NTH_MODEL
NWORK = max(1, int(os.environ.get('CASMI_MAX_WORKERS', 16)) // NTH_MODEL)


def log(*a):
    print('[p129 s2]', *a, flush=True)


def jdump(p, obj, overwrite=True):
    FT.jdump(p, obj, overwrite=overwrite)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def add_relx(F, t):
    F = F.copy()
    F['molecule_id'] = F.molecule_id.astype(str)
    R = c129.relx(F, 'molecule_id', parts=('main',)).astype('float32')
    for c in R_MAIN:
        F[c] = R[c].values
    chk = c129.check_cols(F, R_MAIN, t) if hasattr(c129, 'check_cols') else None
    return F, chk


# ---------------------------------------------------------------- build
def stage_build():
    os.makedirs(S2, exist_ok=True)
    spec = K.delta_spec(); F150 = list(spec['feats'])
    meta130 = json.load(open(os.path.join(P130, 'c0', 'features.json')))
    assert list(meta130['feats']) == F150, 'δ_J の 150 列が δ と違う'
    O = pickle.load(open(os.path.join(P130, 'fit', 'oof.pkl'), 'rb'))
    q = pd.Series(np.asarray(O['qid'], dtype=object))
    assert q.str.split(':', n=1).str[0].drop_duplicates().tolist() == SETS, 'oof.pkl の set の並びが想定と違う'
    X, base, o = FT.h_table129()                      # H (p129/feat の h・h_c1 の RELX つき)
    H = X[base].reset_index(drop=True)
    H['set'] = H.lane
    parts = [H]
    res = dict(prop='PROP-129', stage='p129-s2 build', relx_version=c129.VERSION, tables={})
    for t in SETS[2:]:
        F = pd.read_parquet(JSRC[t])
        F, chk = add_relx(F, t)
        if t in ('j_c1x', 'j_c1np'):                       # p129/feat と一致 (段 2 の値)
            P = FT.load_feat(t)
            assert len(P) == len(F) and (P.key.values == F.key.values).all()
            for c in R_MAIN:
                a, b = P[c].values.astype('float64'), F[c].values.astype('float64')
                assert np.array_equal(np.isnan(a), np.isnan(b)), (t, c, 'NaN の位置')
                assert np.nanmax(np.abs(a - b)) == 0.0, (t, c, '値')
        F['set'] = t
        F['qid'] = t + ':' + F.molecule_id
        F['k'] = F.mkey.fillna('#' + F.key)
        miss = {c: round(float(F[c].isna().mean()), 4) for c in R_MAIN}
        allnan = [c for c in R_MAIN if F[c].isna().all()]
        assert not allnan, (t, allnan)
        res['tables'][t] = dict(n_rows=int(len(F)), n_mol=int(F.molecule_id.nunique()), relx_missing=miss)
        parts.append(F)
        log(t, len(F), miss)
    cols = ['qid', 'molecule_id', 'set', 'y', 'k', 'key', 'mkey', 'A_a_rank', 'e1_rank', 'formula', 'gl', 'ice', 'e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score'] + F150 + R_MAIN
    cols = list(dict.fromkeys(cols))
    AL = pd.concat([p[[c for c in cols if c in p.columns]] for p in parts], ignore_index=True)
    assert len(AL) == len(q) and (AL.qid.values == q.values).all(), 'oof.pkl の qid の順と組み直した表が違う'
    SP = pd.read_parquet(os.path.join(P130, 'q', 'split.parquet'))
    sp = SP.set_index('qid')
    # H の割り・層は p123_fit.h_table と split.parquet で一致
    hq = H.drop_duplicates('qid').set_index('qid')
    assert (sp.loc[hq.index, 'f'].values == hq.f.values).all() and (sp.loc[hq.index, 'layer'].values == hq.layer.values).all(), 'H の割り・層が split と違う'
    AL['layer'] = sp.layer.reindex(AL.qid).values
    AL['f'] = sp.f.reindex(AL.qid).values
    AL['jsib07'] = sp.jsib07.reindex(AL.qid).values
    res['sel'] = {}
    for arm, s in ARMS.items():
        m = np.asarray(O['sel'][s], dtype=bool)
        T = AL[m]
        assert T.layer.notna().all() and T.f.notna().all(), (arm, '層・割りの欠け')
        assert K.contiguous(T.qid.values)
        nq = T.drop_duplicates('qid').layer.value_counts().to_dict()
        by_src = T.drop_duplicates('qid').set.value_counts().to_dict()
        res['sel'][arm] = dict(sel_130=s, n_rows=int(len(T)), queries=nq, by_src=by_src, n_q=int(T.qid.nunique()),
                               q_with_truth=int(T.groupby('qid').y.any().sum()))
        log(arm, res['sel'][arm])
    assert res['sel']['deltaLR_J']['queries'] == {'C2b': 1678, 'C2a': 1008, 'C1': 349} and res['sel']['deltaLR_J']['n_rows'] == 234770, res['sel']
    assert res['sel']['deltaLR_J']['by_src'] == {'j_e180': 1222, 'h': 893, 'j_alt': 571, 'h_c1': 250, 'j_c1x': 99}
    AL['sel_J'] = np.asarray(O['sel']['delta_J'], bool); AL['sel_Ja'] = np.asarray(O['sel']['delta_Ja'], bool)
    AL.to_parquet(os.path.join(S2, 'tab.parquet'))
    # eval の表 (RELX 込み): 9 lane・J-c1np・J-c1x は p129/feat、J-np・tims300 は今 RELX を足す
    for t in ('j_np', 'tims300'):
        F = pd.read_parquet(JSRC[t]); F, _ = add_relx(F, t)
        F.to_parquet(os.path.join(S2, f'eval_{t}.parquet'))
        res['tables'][f'eval_{t}'] = dict(n_rows=int(len(F)), n_mol=int(F.molecule_id.nunique()), n_truth_mol=int(F.groupby('molecule_id').y.any().sum()))
    # 有効な族の数 (0〜3) の分布 (H / J-alt / J-e180 / J-c1x、学習の問い、§3.7)
    from c129.relx import FAM0
    T = AL[AL.sel_J]
    R0 = c129.fam_ranks(T.assign(molecule_id=T.qid), 'molecule_id', FAM0)
    nv = R0.notna().sum(axis=1)
    src = T.set.replace({'h_c1': 'h'})
    res['nvalid_by_src'] = {s: {int(a): round(float(b), 4) for a, b in nv[src.values == s].value_counts(normalize=True).sort_index().items()}
                            for s in ('h', 'j_alt', 'j_e180', 'j_c1x')}
    res['note'] = 'oof.pkl の sel は 130 の p130_fit.build() の出力 (D に渡す物、p130-rule の d_handoff)。表の行は oof.pkl の qid の順と一致を assert'
    jdump(os.path.join(EVS, 'build.json'), res)


def load_tab():
    p = os.path.join(S2, 'tab.parquet')
    assert os.path.exists(p), 'build を先に'
    return pd.read_parquet(p)


def load_eval():
    FL = {t: FT.load_feat(t) for t in LANES9 + ['j_c1np', 'j_c1x']}
    for t in ('j_np', 'tims300'):
        F = pd.read_parquet(os.path.join(S2, f'eval_{t}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        assert len(F) > 0 and F.y.any(), t
        FL[t] = F
    return FL


# ---------------------------------------------------------------- i0
def stage_i0():
    import lightgbm as lgb
    spec = K.delta_spec(); F150 = list(spec['feats'])
    meta = json.load(open(os.path.join(P130, 'c0', 'features.json')))
    AL = load_tab()
    T = AL[AL.sel_J].reset_index(drop=True)
    res = dict(prop='PROP-129', stage='p129-s2 i0 (表の identity)', sha={}, raw={})
    for s in SEEDS8:
        p = os.path.join(P130, 'c0', 'models', f'delta_J_s{s}.txt')
        h = sha256(p); res['sha'][s] = h == meta['models'][f'delta_J_s{s}.txt']
    assert all(res['sha'].values()), res['sha']
    p = K.prm_binary(spec, 7)
    d = lgb.Dataset(T[F150], T.y.astype(int), weight=K.weights_binary(T), free_raw_data=False)
    bst = lgb.train(p, d, num_boost_round=N_TREES_130['delta_J'])
    ref = lgb.Booster(model_file=os.path.join(P130, 'c0', 'models', 'delta_J_s7.txt'))
    for t in LANES9:
        F = FT.load_feat(t)
        res['raw'][t] = float(np.abs(bst.predict(F[F150], raw_score=True) - ref.predict(F[F150], raw_score=True)).max())
    res['max_abs'] = max(res['raw'].values())
    res['pass'] = bool(res['max_abs'] == 0.0)
    log('i0', res['max_abs'])
    jdump(os.path.join(EVS, 'i0.json'), res)
    assert res['pass'], '組み直した表で δ_J が 130 の保存の model と一致しない'

# ---------------------------------------------------------------- trees (H ∪ J の f の 5 割り、panel の点は見ない)
_G = {}


def arm_def():
    spec = K.delta_spec()
    feats = list(spec['feats']) + R_MAIN
    return spec, dict(feats=feats, obj='lambdarank', mono=spec['mono'] + [0] * len(R_MAIN))


def train_tab(arm):
    AL = load_tab()
    T = AL[AL['sel_J' if arm == 'deltaLR_J' else 'sel_Ja']].reset_index(drop=True)
    T['f'] = T.f.astype(int)
    return T


def _init_worker():
    spec, A = arm_def()
    _G.update(spec=spec, A=A, T={a: train_tab(a) for a in ARMS})


def _fold_job(args):
    import lightgbm as lgb
    a, sd = args
    spec, A, T = _G['spec'], _G['A'], _G['T'][a]
    feats = A['feats']; L = K.lgbm_rules()
    oof = np.full(len(T), np.nan); bests = []; curves = []
    t0 = time.time()
    for k in range(5):
        trm = (T.f != k).values; vam = (T.f == k).values
        tr, va = T[trm], T[vam]
        Mv = K.MRR25(va); ev = {}
        dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=K.weights_rank(tr), group=K.groups(tr), free_raw_data=False)
        dva = lgb.Dataset(va[feats], va.y.astype(int), weight=K.weights_rank(va), group=K.groups(va), reference=dtr)
        bst = lgb.train(FT.prm(spec, A, sd), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva], valid_names=['valid_0'],
                        feval=Mv.feval(), callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False), lgb.record_evaluation(ev)])
        assert sorted(bst.best_score['valid_0'].keys()) == ['mrr25'], bst.best_score
        cv = np.asarray(ev['valid_0']['mrr25'])
        assert bst.best_iteration == int(np.argmax(cv)) + 1, (a, sd, k)
        curves.append(dict(fold=k, best=int(bst.best_iteration), n_rounds=int(len(cv)), mrr_max=float(cv.max())))
        oof[vam] = bst.predict(va[feats], num_iteration=bst.best_iteration, raw_score=True)
        bests.append(int(bst.best_iteration))
    assert np.isfinite(oof).all()
    return a, sd, oof, bests, curves, time.time() - t0


def pool(fn, init, jobs):
    import multiprocessing as mp
    if NWORK <= 1:
        init()
        for j in jobs:
            yield fn(j)
        return
    with mp.get_context('spawn').Pool(NWORK, initializer=init) as P:
        for r in P.imap_unordered(fn, jobs):
            yield r


def stage_trees():
    os.makedirs(OOFD, exist_ok=True)
    jobs = [(a, sd) for a in ARMS for sd in SEEDS8 if not os.path.exists(os.path.join(OOFD, f'{a}_s{sd}.pkl'))]
    log('fold jobs', len(jobs), 'workers', NWORK)
    for a, sd, oof, bests, curves, dt in pool(_fold_job, _init_worker, jobs):
        pickle.dump(dict(oof=oof, bests=bests, curves=curves, sec=dt), open(os.path.join(OOFD, f'{a}_s{sd}.pkl'), 'wb'))
        log('oof', a, sd, bests, f'{dt:.0f}s')
    res = dict(prop='PROP-129', stage='p129-rule2 trees (H ∪ J の f の 5 割り、panel の C の点は見ない)', arms={})
    for a in ARMS:
        T = train_tab(a)
        r7 = pickle.load(open(os.path.join(OOFD, f'{a}_s7.pkl'), 'rb'))
        raws = np.stack([pickle.load(open(os.path.join(OOFD, f'{a}_s{sd}.pkl'), 'rb'))['oof'] for sd in SEEDS8])
        s, r = FT.agg_scores('lambdarank', T.qid.values, raws)
        grid, n_gap = FT.theta_grid(T, s, r)
        res['arms'][a] = dict(sel_130=ARMS[a], n_q=int(T.qid.nunique()), n_rows=int(len(T)), n_trees=int(np.median(r7['bests'])),
                              best_seed7=r7['bests'], curves_seed7=r7['curves'], theta_grid=grid, n_gap_epos2=n_gap,
                              best_all_seeds={sd: pickle.load(open(os.path.join(OOFD, f'{a}_s{sd}.pkl'), 'rb'))['bests'] for sd in SEEDS8})
        log(a, 'n_trees', res['arms'][a]['n_trees'], 'grid', [round(x, 3) for x in grid])
    res['note'] = ('木の数 = seed 7 の 5 割り (H ∪ J の f、130 と同じ割り) の早期停止の best の中央値 (段 2 の規則、腕ごと)。θ の格子 = まとめた OOF '
                   '(分子の中で標準化した 8 seed の平均) の (C の 1 位 − e1 の元の 1 位) の差の分位 {0, q25, q50, q75, q90, ∞}')
    jdump(os.path.join(EVR, 'trees.json'), res, overwrite=False)


# ---------------------------------------------------------------- K0a (P(C2)、C の点は使わない、記述)
def stage_pc2():
    import lightgbm as lgb
    import p123_fit as P3
    spec, A = arm_def()
    T = train_tab('deltaLR_J')
    J = FT.load_feat('jnp_c1'); J['qid'] = J.molecule_id; J['layer'] = 'C1'; J['f'] = -1
    out = dict(prop='PROP-129', stage='p129-s2 K0a (jnp_c1 の P(C2)、H ∪ J の学習の問いで、記述)', cols={})
    for nm, cols in (('F150', list(spec['feats'])), ('F150+R_main', A['feats'])):
        Ah, meta = P3.agg_feats(T, pd.Series(True, index=T.index), cols)
        y = (meta.layer == 'C1').values
        w = meta.layer.map({l: K.BASE_W[l] / (meta.layer == l).sum() for l in K.BASE_W}).values
        AJ, _ = P3.agg_feats(J, pd.Series(True, index=J.index), cols); AJ = AJ[Ah.columns]
        r = {}
        for wn, ww in (('unw', None), ('layer_w', w)):
            pj = []
            for sd in (7, 17, 27):
                m = lgb.train(dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,
                                   bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1,
                                   num_threads=NTH_MODEL), lgb.Dataset(Ah, y.astype(int), weight=ww), num_boost_round=200)
                pj.append(1 - m.predict(AJ))
            pj = np.mean(pj, 0)
            r[wn] = dict(pc2_mean=float(pj.mean()), frac_gt05=float((pj > 0.5).mean()))
        out['cols'][nm] = r
        log('pc2', nm, r)
    out['diff_R_minus_150'] = {wn: out['cols']['F150+R_main'][wn]['pc2_mean'] - out['cols']['F150'][wn]['pc2_mean'] for wn in ('unw', 'layer_w')}
    out['reading'] = 'D の列 (RELX 込み) で 150 列の +0.03 以内なら「RELX は H ∪ J の上でも層の目印を増やしていない」(段 2 の M4 と同じ線、記述)'
    jdump(os.path.join(EVS, 'pc2.json'), out)


# ---------------------------------------------------------------- run (学習の問い全体、8 seed)
def _init_run():
    spec, A = arm_def()
    _G.update(spec=spec, A=A, T={a: train_tab(a) for a in ARMS}, FL=load_eval(), R=json.load(open(os.path.join(EVR, 'rules.json'))))


def _run_job(args):
    import lightgbm as lgb
    a, sd = args
    spec, A, T, FL, R = _G['spec'], _G['A'], _G['T'][a], _G['FL'], _G['R']
    feats = A['feats']; n = int(R['arms'][a]['n_trees'])
    t0 = time.time()
    d = lgb.Dataset(T[feats], T.y.astype(int), weight=K.weights_rank(T), group=K.groups(T), free_raw_data=False)
    bst = lgb.train(FT.prm(spec, A, sd), d, num_boost_round=n)
    assert bst.current_iteration() == n
    os.makedirs(MODD, exist_ok=True)
    bst.save_model(os.path.join(MODD, f'{a}_s{sd}.txt'))
    P = {t: bst.predict(F[feats], raw_score=True) for t, F in FL.items()}
    gain = pd.Series(bst.feature_importance('gain'), index=bst.feature_name()).to_dict()
    return a, sd, P, gain, time.time() - t0


def stage_run():
    assert os.path.exists(os.path.join(EVR, 'rules.json')), 'freeze を先に'
    os.makedirs(PRED, exist_ok=True)
    jobs = [(a, sd) for a in ARMS for sd in SEEDS8 if not os.path.exists(os.path.join(PRED, f'{a}_s{sd}.pkl'))]
    log('run jobs', len(jobs), 'workers', NWORK)
    for a, sd, P, gain, dt in pool(_run_job, _init_run, jobs):
        pickle.dump(dict(P=P, gain=gain, sec=dt), open(os.path.join(PRED, f'{a}_s{sd}.pkl'), 'wb'))
        log('run', a, sd, f'{dt:.0f}s')
    open(os.path.join(S2, 'run_done.txt'), 'w').write(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n')
    log('run 済み')


from p129_s2_rule import stage_freeze  # noqa: E402  (凍結の中身は別ファイル、値を見る前に書く)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    if a.stage == 'score':
        from p129_s2_score import stage_score          # 採点は別ファイル (rules2.json の score・verdict・contrasts・guard・lb)
        return stage_score()
    {'build': stage_build, 'i0': stage_i0, 'trees': stage_trees, 'pc2': stage_pc2, 'freeze': stage_freeze, 'run': stage_run}[a.stage]()


if __name__ == '__main__':
    main()
