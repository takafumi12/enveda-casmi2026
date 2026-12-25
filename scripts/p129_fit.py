"""PROP-129 段 1〜2 (.venv、CPU): RELX の列を全 panel に足す・規則の凍結 (p129-rule)・腕 × 8 seed の学習・判定 (p129-s1)。

  CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv/bin/python scripts/p129_fit.py --stage <stage>
stage:
  feat   : p128/feat の 13 表に RELX 17 列 (p129/k/rx_<t>、K1 の出力) と雑音 20 列 (PROBE、構造 ID 型 10・行ごと型 10) を足して
           data/processed/p129/feat/<t>.parquet。有効な族の数 (0〜3) の分布 (H の層 / lane / adduct、R9)・列ごとの欠けの割合・
           base の外で正解の行を持つ 85 問いの除外の理由の照合 (p123_fit の base の式) → experiments/evidence/p129-rule/feat.json
  pc2    : M4 の層の目印 (p123_fit.stage_pc2 の型): H の分子単位の集約で C1 / C2 を当てる分類器を jnp_c1 に当て P(C2) を
           δ の列・δR の列・δR+lib の列で (C の点は使わない) → p129-rule/pc2.json
  trees  : 腕ごとに H の 5 割り × 8 seed の早期停止 (binary は重みつき logloss、順位の目的は metric None + 問いの重みつき MRR@25)。
           木の数 = seed 7 の 5 割りの best の中央値。まとめた OOF から守りの θ の格子 (腕ごと)・H の OOF の層ごとの MRR・
           binary の 5 割りの MRR@25 の曲線の最大の位置 (M8) → data/processed/p129/oof/<arm>.pkl・p129-rule/trees.json
  freeze : 規則の凍結 (列・単調制約・腕・木の数・θ の格子・量と行・機序の予言・LB の腕の規則・守りの規則・同点の数え方・予測の登録し直し)
           → experiments/evidence/p129-rule/rules.json (上書き禁止)。panel の C の点は見ない
  run    : rules.json の腕 × 8 seed を H 全体で学び 9 lane・J-c1np・J-c1x の raw を予測 → data/processed/p129/pred/<arm>.pkl・models/
  score  : 判定 (主 = 束 − δ の D3、2×2、記述の腕、雑音の床、層別、C の届く分子、M1〜M9、守りの θ と第 2 段の材料、LB の腕の規則)
           → experiments/evidence/p129-s1/s1.json・data/processed/p129/s1_per_mol.parquet (git 外)
"""
import argparse, hashlib, json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p129_k as K  # noqa: E402
import c129  # noqa: E402
from c129 import R_MAIN, R_LIB, R_3  # noqa: E402
from c129.relx import FAM0  # noqa: E402

PR, B = K.PR, K.B
P129 = os.path.join(PR, 'p129')
FEATD = os.path.join(P129, 'feat')
OOFD = os.path.join(P129, 'oof')
PRED = os.path.join(P129, 'pred')
MODD = os.path.join(P129, 'models')
EVR = os.path.join(ROOT, 'experiments', 'evidence', 'p129-rule')
EVS = os.path.join(ROOT, 'experiments', 'evidence', 'p129-s1')
LANES9 = K.LANES9
EVAL = LANES9 + ['j_c1np', 'j_c1x']
TABLES = K.TABLES
SEEDS8 = K.SEEDS8
NZ_ID = [f'nz__id_{j}' for j in range(10)]
NZ_ROW = [f'nz__row_{j}' for j in range(10)]
NTH_MODEL = 16                      # δ の model の num_threads (K3 で bit 一致を確かめた値)。全腕で同じ
NWORK = max(1, int(os.environ.get('CASMI_MAX_WORKERS', 16)) // NTH_MODEL)


def log(*a):
    print('[p129 fit]', *a, flush=True)


def jdump(p, obj, overwrite=True):
    assert overwrite or not os.path.exists(p), f'{p} は書き済み (上書きしない)'
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, 'w'), ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('wrote', os.path.relpath(p, ROOT))


# ---------------------------------------------------------------- 雑音の列 (PROBE、値を見る前に式を固定)
def noise_id(k):
    """構造 ID 型: metric key (無い行は '#'+key) の blake2b から一様乱数 10 列。同じ構造は表・分子をまたいで同じ値"""
    u = pd.unique(np.asarray(k, dtype=object))
    M = np.empty((len(u), 10), np.float64)
    for i, s in enumerate(u):
        d = hashlib.blake2b(f'p129-nz|{s}'.encode(), digest_size=40).digest()
        M[i] = np.frombuffer(d, dtype='<u4').astype(np.float64) / 2.0 ** 32
    idx = pd.Index(u).get_indexer(np.asarray(k, dtype=object))
    assert (idx >= 0).all()
    return pd.DataFrame(M[idx], columns=NZ_ID).astype('float32')


def noise_row(n, table):
    """行ごと型: 表の名前の crc32 を seed にした行ごとの一様乱数 10 列 (同じ構造でも行ごとに違う)"""
    rng = np.random.default_rng(zlib.crc32(f'p129-nzrow|{table}'.encode()))
    return pd.DataFrame(rng.random((n, 10)), columns=NZ_ROW).astype('float32')


# ---------------------------------------------------------------- 表
def load_feat(t):
    p = os.path.join(FEATD, f'{t}.parquet')
    assert os.path.exists(p), f'{p} が無い (--stage feat を先に)'
    F = pd.read_parquet(p)
    F['molecule_id'] = F.molecule_id.astype(str)
    assert len(F) > 0 and F.y.any(), (t, '候補 0 件か正解の行 0')
    return F


def h_table129():
    """K.h_table (δ の学習の表・base・oof) に p129/feat の h・h_c1 の rx__・nz__ 列を結ぶ (行の順は同じ)"""
    X, base, o = K.h_table()
    P = pd.concat([load_feat('h'), load_feat('h_c1')], ignore_index=True)
    assert len(P) == len(X) and (P.molecule_id.values == X.molecule_id.astype(str).values).all() and (P.key.values == X.key.values).all()
    for c in R_MAIN + R_LIB + R_3 + NZ_ID + NZ_ROW:
        X[c] = P[c].values
    return X, base, o


def arms_def():
    spec = K.delta_spec()
    F150 = list(spec['feats'])
    A = {
        'delta': dict(feats=F150, obj='binary', role='相手 (K3 で保存の順位を再生)'),
        'deltaR': dict(feats=F150 + R_MAIN, obj='binary', role='2×2 (RELX)・LB の腕の候補'),
        'deltaL': dict(feats=F150, obj='lambdarank', role='2×2 (LRANK)・LB の腕の候補'),
        'deltaLR': dict(feats=F150 + R_MAIN, obj='lambdarank', role='主 (束): 採否・行・LB の腕の既定'),
        'deltaR_lib': dict(feats=F150 + R_MAIN + R_LIB, obj='binary', role='記述: 照合込みの票の層ごとの符号 (論点 3)'),
        'deltaLR_lib': dict(feats=F150 + R_MAIN + R_LIB, obj='lambdarank', role='記述: 同じ取り引きが順位の目的で変わるか'),
        'deltaLR_R3': dict(feats=F150 + R_MAIN + R_3, obj='lambdarank', role='記述: 候補どうしの構造の近さ'),
        'deltaXR': dict(feats=F150 + R_MAIN, obj='rank_xendcg', role='記述: 順位の目的の種類への敏感さ'),
        'deltaN_id': dict(feats=F150 + NZ_ID, obj='binary', role='記述 (PROBE): 構造 ID 型の雑音 10 列を binary に = δR − δ の床'),
        'deltaN_row': dict(feats=F150 + NZ_ROW, obj='binary', role='記述 (PROBE): 行ごと型の雑音 10 列を binary に = δR − δ の床'),
        'deltaLN_id': dict(feats=F150 + NZ_ID, obj='lambdarank', role='記述 (PROBE): 構造 ID 型の雑音 10 列を lambdarank に = 束 − δL の床'),
        'deltaLN_row': dict(feats=F150 + NZ_ROW, obj='lambdarank', role='記述 (PROBE): 行ごと型の雑音 10 列を lambdarank に = 束 − δL の床'),
    }
    for a, c in A.items():
        c['mono'] = spec['mono'] + [0] * (len(c['feats']) - 150)
        assert len(c['mono']) == len(c['feats']) and len(set(c['feats'])) == len(c['feats']), a
    return spec, A


def prm(spec, arm, seed):
    if arm['obj'] == 'binary':
        p = K.prm_binary(spec, seed)
        p['monotone_constraints'] = arm['mono']
    else:
        p = K.prm_rank(spec, seed, arm['feats'], objective=arm['obj'])
        if arm['obj'] == 'rank_xendcg':
            p['objective_seed'] = seed
    assert p['num_threads'] == NTH_MODEL
    return p


from c129.agg import zscore, agg_scores  # noqa: E402  (段 3 で src/c129/agg.py へ移した、NB と同じ関数)


def seed_scores(obj, m, raw):
    """seed ごとの (s, r): binary は (確率, raw)、順位の目的は (raw, 分子の中で標準化した raw)"""
    if obj == 'binary':
        return 1 / (1 + np.exp(-raw)), raw
    return raw, zscore(m, raw)[0]


# ---------------------------------------------------------------- 段 1: feat
def adduct_mh():
    """分子ごとに [M+H]+ の spectrum があるか (lane = p114_spec の comp/test.parquet、h・h_c1 = p096/panels/h、J = j_np・j_alt)"""
    import p114_spec as SP
    src = {'h': 'p096/panels/h/test.parquet', 'h_c1': 'p096/panels/h/test.parquet', 'j_c1np': 'p096/panels/j_np/test.parquet',
           'j_c1x': 'p096/panels/j_alt/test.parquet'}
    out = {}
    for t in TABLES:
        p = os.path.join(PR, src[t]) if t in src else os.path.join(SP.spec(t)['comp'], 'test.parquet')
        te = pd.read_parquet(p, columns=['molecule_id', 'adduct'])
        te['molecule_id'] = te.molecule_id.astype(str)
        out[t] = (set(te.molecule_id[te.adduct == '[M+H]+']), set(te.molecule_id))
    return out


def stage_feat():
    os.makedirs(FEATD, exist_ok=True)
    res = dict(prop='PROP-129', stage='段 1 feat', relx_version=c129.VERSION, tables={})
    AD = adduct_mh()
    nval_tabs = {}
    for t in TABLES:
        F = pd.read_parquet(os.path.join(B, 'feat', f'{t}.parquet'))
        RX = pd.read_parquet(os.path.join(P129, 'k', f'rx_{t}.parquet'))
        assert len(RX) == len(F) and list(RX.columns) == R_MAIN + R_LIB + R_3, (t, list(RX.columns))
        for c in RX.columns:
            F[c] = RX[c].values
        k = F.mkey.fillna('#' + F.key)
        NI = noise_id(k.values); NR = noise_row(len(F), t)
        for c in NZ_ID:
            F[c] = NI[c].values
        for c in NZ_ROW:
            F[c] = NR[c].values
        F.to_parquet(os.path.join(FEATD, f'{t}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        R0 = c129.fam_ranks(F, 'molecule_id', FAM0)
        nv = R0.notna().sum(axis=1)
        mh, seen = AD[t]
        mol_mh = F.molecule_id.isin(mh)
        cover = float(F.molecule_id.drop_duplicates().isin(seen).mean())
        nval_tabs[t] = pd.DataFrame(dict(m=F.molecule_id.values, nv=nv.values, mh=mol_mh.values,
                                         fwd_na=R0['fwd'].isna().values))
        miss = {c: round(float(F[c].isna().mean()), 4) for c in R_MAIN + R_LIB + R_3}
        res['tables'][t] = dict(n_rows=int(len(F)), n_mol=int(F.molecule_id.nunique()), adduct_cover=round(cover, 4),
                                frac_mol_mh=round(float(F.drop_duplicates('molecule_id').molecule_id.isin(mh).mean()), 4),
                                nvalid_rows={int(a): round(float(b), 4) for a, b in nv.value_counts(normalize=True).sort_index().items()},
                                nvalid_rows_by_adduct={('MH' if g else 'other'): {int(a): round(float(b), 4) for a, b in
                                                                                    nv[mol_mh.values == g].value_counts(normalize=True).sort_index().items()}
                                                       for g in (True, False) if (mol_mh.values == g).any()},
                                frac_mol_fwd_all_missing=round(float(nval_tabs[t].groupby('m').fwd_na.all().mean()), 4),
                                missing=miss)
        log(t, res['tables'][t]['n_rows'], res['tables'][t]['nvalid_rows'], 'cover', cover)
    # H の層ごと (学習の問い = base)
    X, base, o = K.h_table()
    T = X[base]
    nvH = pd.concat([nval_tabs['h'], nval_tabs['h_c1']], ignore_index=True)[base]
    res['h_by_layer'] = {ly: {int(a): round(float(b), 4) for a, b in nvH.nv[T.layer.values == ly].value_counts(normalize=True).sort_index().items()}
                         for ly in ('C1', 'C2a', 'C2b')}
    res['h_by_layer_adduct'] = {f'{ly}_{"MH" if g else "other"}': {int(a): round(float(b), 4) for a, b in
                                                                   nvH.nv[(T.layer.values == ly) & (nvH.mh.values == g)].value_counts(normalize=True).sort_index().items()}
                                for ly in ('C1', 'C2a', 'C2b') for g in (True, False) if ((T.layer.values == ly) & (nvH.mh.values == g)).any()}
    res['h_frac_q_fwd_all_missing_by_layer'] = {ly: round(float(pd.Series(nvH.fwd_na.values[T.layer.values == ly]).groupby(
        T.qid.values[T.layer.values == ly]).all().mean()), 4) for ly in ('C1', 'C2a', 'C2b')}
    # base の外で正解の行を持つ問いの除外の理由 (p123_fit.h_table の base の式: use ∧ 集合に正解 ∧ e1 の群あり − gen51)
    e = pickle.load(open(os.path.join(PR, 'p123/e1h/e1h.pkl'), 'rb'))['res']
    gen51 = {f'h:{m}' for (l, m), r in e.items() if l == 'h' and r.get('has') and r.get('layer') == 'C2b' and bool(np.asarray(r['y'])[r['top_idx']].any())}
    noe1 = {f'{l}:{m}' for l in ('h', 'h_c1') for m in set(X.molecule_id.astype(str)[X.lane == l]) if not (e.get((l, m)) or {}).get('has')}
    pos_q = set(X.qid[X.y.astype(bool)])
    use = X.drop_duplicates('qid').set_index('qid').use.fillna(False).astype(bool)
    base123 = X.qid.map(lambda q: bool(use[q]) and q in pos_q and q not in noe1 and q not in gen51).values
    nb = X[~base]
    wt = sorted(set(nb.qid[nb.y.astype(bool)]))
    why = []
    for q in wt:
        if not use[q]:
            why.append('use_false')
        elif q in noe1:
            why.append('noe1')
        elif q in gen51:
            why.append('gen51')
        else:
            why.append('other')
    res['excluded_with_truth'] = dict(n_q=len(wt), reasons=pd.Series(why).value_counts().to_dict(),
                                      base_equals_p123_formula=bool((base123 == base).all()),
                                      note='p123_fit.h_table の base の式 (use ∧ in_pos ∧ ¬noe1 ∧ ¬gen51、e1h = p123/e1h/e1h.pkl) で δ の base (oof.pkl) を再生')
    assert res['excluded_with_truth']['base_equals_p123_formula'], 'δ の base が p123 の式と違う'
    assert 'other' not in res['excluded_with_truth']['reasons'], res['excluded_with_truth']
    jdump(os.path.join(EVR, 'feat.json'), res)


# ---------------------------------------------------------------- M4 (層の目印、凍結の前)
def stage_pc2():
    import lightgbm as lgb
    import p123_fit as P3
    spec, A = arms_def()
    X, base, o = h_table129()
    J = load_feat('jnp_c1')
    J['qid'] = J.molecule_id; J['layer'] = 'C1'; J['f'] = -1
    out = dict(prop='PROP-129', stage='M4 P(C2) (凍結の前、記述)', panel='jnp_c1', arms={})
    for nm in ('delta', 'deltaR', 'deltaR_lib'):
        cols = A[nm]['feats']
        Ah, meta = P3.agg_feats(X, base, cols)
        y = (meta.layer == 'C1').values
        AJ, _ = P3.agg_feats(J, pd.Series(True, index=J.index), cols)
        AJ = AJ[Ah.columns]
        pj = []
        for sd in (7, 17, 27):
            m = lgb.train(dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,
                               bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1,
                               num_threads=NTH_MODEL), lgb.Dataset(Ah, y.astype(int)), num_boost_round=200)
            pj.append(1 - m.predict(AJ))
        pj = np.mean(pj, 0)
        out['arms'][nm] = dict(n_cols=len(cols), pc2_mean=float(pj.mean()), frac_pc2_gt05=float((pj > 0.5).mean()))
        log('pc2', nm, out['arms'][nm])
    out['diff_deltaR_minus_delta'] = out['arms']['deltaR']['pc2_mean'] - out['arms']['delta']['pc2_mean']
    out['diff_deltaRlib_minus_delta'] = out['arms']['deltaR_lib']['pc2_mean'] - out['arms']['delta']['pc2_mean']
    out['reading'] = 'M4: δR の列で δ の +0.03 以内なら「RELX は層の目印を増やしていない」。δ の値は PROP-128 の 0.742 と照合 (同じ器)'
    jdump(os.path.join(EVR, 'pc2.json'), out)


# ---------------------------------------------------------------- 段 1: trees (H だけ)
_G = {}


def _init_worker():
    spec, A = arms_def()
    X, base, o = h_table129()
    T = X[base].reset_index(drop=True)
    _G.update(spec=spec, A=A, T=T, o=o, base=base)


def _fold_job(args):
    """(arm, seed) の 5 割りの早期停止 → OOF の raw・best。binary は logloss で止め MRR@25 の曲線も記録 (first_metric_only)"""
    import lightgbm as lgb
    a, sd = args
    spec, A, T = _G['spec'], _G['A'], _G['T']
    arm = A[a]; feats = arm['feats']
    L = K.lgbm_rules()
    oof = np.full(len(T), np.nan); bests = []; curves = []
    t0 = time.time()
    for k in range(5):
        trm = (T.f != k).values; vam = (T.f == k).values
        tr, va = T[trm], T[vam]
        Mv = K.MRR25(va)
        ev = {}
        if arm['obj'] == 'binary':
            dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=K.weights_binary(tr), free_raw_data=False)
            dva = lgb.Dataset(va[feats], va.y.astype(int), weight=K.weights_binary(va), reference=dtr)
            bst = lgb.train(prm(spec, arm, sd), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva], valid_names=['valid_0'],
                            feval=Mv.feval(), callbacks=[lgb.early_stopping(L['early_stopping_rounds'], first_metric_only=True, verbose=False),
                                                         lgb.record_evaluation(ev)])
            ll = np.asarray(ev['valid_0']['binary_logloss'])
            assert bst.best_iteration == int(np.argmin(ll)) + 1, (a, sd, k)
        else:
            dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=K.weights_rank(tr), group=K.groups(tr), free_raw_data=False)
            dva = lgb.Dataset(va[feats], va.y.astype(int), weight=K.weights_rank(va), group=K.groups(va), reference=dtr)
            bst = lgb.train(prm(spec, arm, sd), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva], valid_names=['valid_0'],
                            feval=Mv.feval(), callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False), lgb.record_evaluation(ev)])
            assert sorted(bst.best_score['valid_0'].keys()) == ['mrr25'], bst.best_score
            cv = np.asarray(ev['valid_0']['mrr25'])
            assert bst.best_iteration == int(np.argmax(cv)) + 1, (a, sd, k)
        cv = np.asarray(ev['valid_0']['mrr25'])
        curves.append(dict(fold=k, best=int(bst.best_iteration), n_rounds=int(len(cv)), mrr_max_pos=int(np.argmax(cv)) + 1,
                           mrr_at_best=float(cv[bst.best_iteration - 1]), mrr_max=float(cv.max())))
        oof[vam] = bst.predict(va[feats], num_iteration=bst.best_iteration, raw_score=True)
        bests.append(int(bst.best_iteration))
    assert np.isfinite(oof).all()
    return a, sd, oof, bests, curves, time.time() - t0


def run_pool(fn, jobs):
    import multiprocessing as mp
    if NWORK <= 1:
        _init_worker() if fn is _fold_job else _init_run()
        for j in jobs:
            yield fn(j)
        return
    ctx = mp.get_context('spawn')
    with ctx.Pool(NWORK, initializer=_init_worker if fn is _fold_job else _init_run) as P:
        for r in P.imap_unordered(fn, jobs):
            yield r


def h_oof_layers(T, s):
    """H の OOF の層ごとの MRR@25 (問いの重みなし、層の中の平均) と D3_H (0.2・0.3・0.3)"""
    M = K.MRR25(T)
    rr = pd.Series(M.rr(s), index=M.qids)
    ly = T.groupby('qid', sort=False).layer.first().reindex(M.qids)
    out = {l: float(rr[ly.values == l].mean()) for l in ('C1', 'C2a', 'C2b')}
    out['D3_H'] = 0.2 * out['C1'] + 0.3 * out['C2a'] + 0.3 * out['C2b']
    return out, rr


def theta_grid(T, s, r):
    from c127.guard import ranked_table, guard
    D = pd.DataFrame(dict(m=T.qid.values, s=s, r=r, a=T.A_a_rank.values, k=T.k.values, e1top=(T.e1_rank == 1).values))
    R = ranked_table(D, drop_nosmiles=False)
    _, info = guard(R, 0)
    g = info[info.e_pos >= 2].gap.values
    assert len(g) > 50
    q = np.percentile(g, [25, 50, 75, 90])
    return [0.0] + [float(x) for x in q] + [float('inf')], int(len(g))


def stage_trees():
    spec, A = arms_def()
    X, base, o = h_table129()
    T = X[base].reset_index(drop=True)
    assert T.qid.nunique() == 1143
    os.makedirs(OOFD, exist_ok=True)
    jobs = [('delta', 7)] + [(a, sd) for a in A if a != 'delta' for sd in SEEDS8]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(OOFD, f'{j[0]}_s{j[1]}.pkl'))]
    log('fold jobs', len(jobs), 'workers', NWORK)
    for a, sd, oof, bests, curves, dt in run_pool(_fold_job, jobs):
        pickle.dump(dict(oof=oof, bests=bests, curves=curves, sec=dt), open(os.path.join(OOFD, f'{a}_s{sd}.pkl'), 'wb'))
        log('oof', a, sd, bests, f'{dt:.0f}s')
    res = dict(prop='PROP-129', stage='段 1 trees (H だけ、panel の C の点は見ない)', arms={})
    for a, c in A.items():
        r7 = pickle.load(open(os.path.join(OOFD, f'{a}_s7.pkl'), 'rb'))
        n_trees = int(np.median(r7['bests']))
        if a == 'delta':
            assert r7['bests'] == [63, 165, 251, 318, 266] and n_trees == spec['n_trees'], r7['bests']
            assert np.abs(r7['oof'] - o['oof']['delta'][7][1][base]).max() == 0.0, 'δ の seed 7 の OOF が保存の raw と違う'
            raws = np.stack([o['oof']['delta'][sd][1][base] for sd in SEEDS8])
        else:
            raws = np.stack([pickle.load(open(os.path.join(OOFD, f'{a}_s{sd}.pkl'), 'rb'))['oof'] for sd in SEEDS8])
        s, r = agg_scores(c['obj'], T.qid.values, raws)
        grid, n_gap = theta_grid(T, s, r)
        lay_agg, _ = h_oof_layers(T, s)
        per_seed = [h_oof_layers(T, seed_scores(c['obj'], T.qid.values, raws[i])[0])[0] for i in range(8)]
        lay_seed = {l: float(np.mean([p[l] for p in per_seed])) for l in ('C1', 'C2a', 'C2b', 'D3_H')}
        res['arms'][a] = dict(obj=c['obj'], n_feats=len(c['feats']), n_trees=n_trees, best_seed7=r7['bests'], curves_seed7=r7['curves'],
                              theta_grid=grid, n_gap_epos2=n_gap, h_oof_agg=lay_agg, h_oof_seedmean=lay_seed)
        log(a, 'n_trees', n_trees, 'grid', [round(x, 3) for x in grid], 'h_oof', {k: round(v, 4) for k, v in lay_agg.items()})
    assert abs(res['arms']['delta']['theta_grid'][2] - 1.9543314552835986) < 1e-12, 'δ の θ の格子が PROP-128 と違う'
    res['note'] = ('木の数 = seed 7 の 5 割りの早期停止の best の中央値 (δ と同じ規則、腕ごと)。θ の格子 = まとめた OOF の (C の 1 位 − e1 の元の 1 位) '
                   'の差 (e1 の 1 位が 2 位以下の問い) の分位 {0, q25, q50, q75, q90, ∞}。δ は保存の OOF (p128/fit/oof.pkl) を使い PROP-128 の格子と一致を assert')
    jdump(os.path.join(EVR, 'trees.json'), res, overwrite=False)


# ---------------------------------------------------------------- 凍結
def stage_freeze():
    p = os.path.join(EVR, 'rules.json')
    assert not os.path.exists(p), 'rules.json は書き済み (上書きしない)'
    spec, A = arms_def()
    TR = json.load(open(os.path.join(EVR, 'trees.json')))
    FE = json.load(open(os.path.join(EVR, 'feat.json')))
    PC = json.load(open(os.path.join(EVR, 'pc2.json')))
    SL = json.load(open(os.path.join(ROOT, 'experiments/evidence/p123-s0/slopes.json')))['fixed']
    # 予測の登録し直し (H の OOF の層ごとの差 × 伝わりの傾き。C1 の傾きは 1.0 を置く [仮]: p123 で符号まで食い違い固定値が無い)
    slope = dict(C1=1.0, C2a=float(SL['C2a']), C2b=float(SL['C2b']))

    def fc(a, b='delta'):
        ha, hb = TR['arms'][a]['h_oof_seedmean'], TR['arms'][b]['h_oof_seedmean']
        dH = {l: ha[l] - hb[l] for l in ('C1', 'C2a', 'C2b')}
        lane = {l: slope[l] * dH[l] for l in dH}
        return dict(h_oof_d=dH, lane_pred=lane, D3=0.2 * lane['C1'] + 0.3 * lane['C2a'] + 0.3 * lane['C2b'])
    P1 = fc('deltaLR')
    fcs = {a: fc(a) for a in A if a != 'delta'}
    fcs['deltaLR-deltaL'] = fc('deltaLR', 'deltaL'); fcs['deltaLR-deltaR'] = fc('deltaLR', 'deltaR')
    # 行の確率 (正規近似、s 0.010・0.015): 中心 = 起案の P1 +0.003 と H の OOF からの値の 2 つを並べる
    from scipy.stats import norm

    def rowp(mu, s):
        r1 = float(1 - norm.cdf((max(0.004, 1.96 * s) - mu) / s))     # 点 ≥ +0.004 かつ 点 − 1.96 s > 0
        r3 = float(norm.cdf((-1.96 * s - mu) / s))                      # 点 + 1.96 s < 0
        return dict(row1=round(r1, 3), row3=round(r3, 3), row2=round(1 - r1 - r3, 3))
    rows_prob = {f'mu{mu:+.4f}_s{s}': rowp(mu, s) for mu in (0.003, round(P1['D3'], 4)) for s in (0.010, 0.015)}
    R = dict(
        prop='PROP-129', id='p129-rule', frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S'), note='panel (9 lane・J-c1np・J-c1x) の C の点を見る前に凍結。上書き禁止',
        dependency=dict(decision='司令 11-05: 論点 8 の「PROP-128 の merge を待つ」を段 1〜2 では外す (δ は p128_fit なしで K3 で全一致に再生、c127.guard は main)。'
                                 '残る依存は段 3 の NB の器 (p128_make_nb・c128) と δ の LB (論点 1)'),
        columns=dict(delta150=spec['feats'], R_main=R_MAIN, R_lib=R_LIB, R_3=R_3, noise_id=NZ_ID, noise_row=NZ_ROW, relx_version=c129.VERSION,
                     relx_dtype='float32 (data/processed/p129/k/rx_<t>.parquet、K1 の出力。NB でも float32 に丸めてから木に渡す)',
                     impl_choices=dict(
                         rlib_ld_lib='rx__ld_lib は e1__lib_max の 0 を欠けとして作る (論点 4 の「照合の 0 は欠け」に合わせた)',
                         rlib_lone_star='rx__lone_star は F0 の族が全部欠けの行を「F0 の最良の順位 > 3」と同じ扱い (他の証拠が推さない)',
                         rlib_lib_grp_rank='rx__lib_grp_rank は (分子, formula) の群の中の e1__lib_max (0 は欠け) の降順の順位 (method min)',
                         r3_lead_tie='R3 の A の 1 位 (A_a_rank = 1) が同点なら表の先の行、SMILES が読めない行は NaN',
                         note='どれも記述の腕 (δR_lib・δLR_lib・δLR_R3) だけに効く。主の 10 列には無い'),
                     noise=dict(id='構造 ID 型: blake2b("p129-nz|" + metric key (無ければ "#"+key), 40 byte) を little-endian uint32 × 10 / 2^32 (float32)。同じ構造は表・分子をまたいで同じ値',
                                row='行ごと型: numpy default_rng(crc32("p129-nzrow|" + 表の名前)).random((行数, 10)) (float32)。H は h・h_c1 の表ごとに作り oof.pkl の順に結ぶ',
                                source='偵察 c1105-PROBE の雑音の対照 (Ahmed のコードは import・実行せず式だけ自前)、司令 11-05 の判断で記述の腕に')),
        mono='δ の 150 列は p128 の model のベクトル、新しい列 (RELX・雑音) は全部 0',
        arms={a: dict(feats_n=len(c['feats']), obj=c['obj'], role=c['role'], n_trees=TR['arms'][a]['n_trees'],
                      theta_grid=TR['arms'][a]['theta_grid'], extra=[f for f in c['feats'] if f not in spec['feats']]) for a, c in A.items()},
        noise_arms_reading=('雑音の腕は 2 種 × 2 目的 = 4 本 (司令の δN・δLN を目的ごとに置いた: δN_* = binary + 雑音、δLN_* = lambdarank + 雑音)。'
                            '読み (記述、主の判定と行は変えない): RELX の主効果を「列を足すだけの損の床」と並べる。binary 側 = (δR − δ) vs (δN_x − δ)、'
                            'lambdarank 側 = (束 − δL) vs (δLN_x − δL)、束 − δ の隣に (δLN_x − δL) と (δN_x − δ) を置く。床が負で RELX の効きがそれより上なら'
                            '「列の費用を払っても情報がある」、床と同じ程度なら「列を足した分の雑音と区別できない」と書く'),
        train=dict(queries=1143, layer_counts=dict(C1=250, C2a=654, C2b=239), layer_weight=K.BASE_W, split='crc32(cid) % 5', seeds=SEEDS8,
                   lgbm=K.lgbm_rules(), num_threads=NTH_MODEL,
                   weights=dict(binary='層の重み / 層の問いの数 / 問いの行数、平均 1 (p123_fit.weights)', rank='層の重み / 層の問いの数 (問いの中で一定)、平均 1'),
                   lambdarank=dict(truncation=30, norm=True, metric='None', feval='問いの重みつき MRR@25 (層の比 0.25:0.375:0.375)', bagging='行ごと (bagging_by_query 0)'),
                   rank_xendcg=dict(objective_seed='= seed', metric='None', feval='同じ'),
                   trees_rule='seed 7 の 5 割りの早期停止 (100 本) の best の中央値、腕ごと。binary は重みつき logloss で止める (δ と同じ)、順位の目的は feval で止める'),
        score=dict(
            seed_rr='主: seed ごとの点で並べた正解の順位の RR を 8 seed で平均 (PROP-123・128 と同じ)。並べ = 点の降順・同点は A_a_rank の昇順・行の順 (安定ソート)、'
                    '(分子, metric key) の重複除去で先を残す、25 位まで (p120_fit.ranks = c127.guard.ranked_table と同じ式)',
            agg='まとめた C (LB の形・M9・M1): binary = 8 seed の確率の平均で並べ、守りの差は raw の平均。順位の目的 = 分子の中で標準化した点 ((x − 平均)/SD、ddof 0、SD 0 は 0) の 8 seed の平均 (両方)',
            ties='同点の順位 = NB と同じ並びの位置 (点の降順・A_a_rank 昇順・表の行の順の安定ソート、重複除去の後の位置)。M9 もこの位置',
            D3='0.2·G_C1 (MM2-A) + 0.3·G_C2a (MB32) + 0.3·G_C2b (E180 400 + rest1172 の C2b)、G = 層の RR の平均の差',
            s='SE_boot (層ごとの塊の paired bootstrap 2,000 回、p119_score.contrast) と τ = SD(seed ごとの (腕 − 相手) の D3)/√8 (seed の番号で対)、s = √(SE² + τ²)、CI = 点 ± 1.96 s',
            D3_x2a='0.2·G_C1 + 0.3·G_C2b (C2a の項を落とす、正規化しない、p123 の no_mb32 と同じ)',
            D3_tt='0.2·(J-c1np + J-c1x)/2 + 0.3·G_C2a + 0.3·G_C2b (J は腕 − 相手の paired 差。bootstrap は J は分子、C2a・C2b は塊、τ は seed ごとの D3_tt)',
            J='腕 − 相手の分子ごとの差 (8 seed の RR の平均)、分子の bootstrap 2,000 回 (seed 20261103) + τ',
            reach='C の届く分子 = A の集合 (表の行) に正解の行がある分子。届かない分子は守りなしの腕どうしで両方 RR 0 を assert'),
        verdict=dict(main='deltaLR − delta の D3 (9 lane)',
                     rows={'1': '点 ≥ +0.004 かつ下端 > 0 → positive (local)', '3': '上端 < 0 → rejected (local)、§3.1 (4) で束は LB に出さない', '2': '他 → tie (local)、LB に出す'},
                     beside='D3_x2a・MB32 の 1 分子抜き (min・max)。行 1 の読みには「MB32 の 1 分子抜きでも下端 > 0 か」を添える (行は変えない)',
                     lb_stage1='§3.1 の (1) 規約・(2) 配線・(3) リーク・(4) LB の腕 − δ の D3 の上端 < 0 で止める',
                     lb_arm=('既定 = 束 (deltaLR)。束を起点の単純効果: 束 − δL の上端 < 0 → δL、束 − δR の上端 < 0 → δR、両方 → 司令へ (δR・δL・束のどれかを司令が決める)。'
                             '替えた腕にも §3.1 (4) (腕 − δ の上端 < 0 で出さない)。記述の腕・雑音の腕からは選ばない。130 が段 3 の前に採られたら B の LB は出さず D (§3.7)'),
                     guard_lb=('論点 1: δ 系が守りなしで採られたら LB は守りなし、守りありなら腕自身の θ_sel (選ぶ半分で 0 なら守りなし)。'
                               '確定は submission-p129-rule (δ の LB と PROP-128 の第 2 段の後)')),
        guard=dict(impl='c127.guard (ranked_table → guard、θ = 0 は守りなし)、e1top = e1_rank == 1 の行の旗、smiles の無い行は残す (drop_nosmiles=False、PROP-128 の保存の順位で確かめる)',
                   per_seed='主の材料は seed ごと (並べ = seed の点、差 = seed の r) に掛けて RR を 8 seed で平均 (PROP-128 の保存の GP と同じ形)。まとめた C の守りも記述',
                   grid='腕ごとの θ の格子 (trees.json)。選ぶ半分 = 正解の metric key の crc32 % 2 = 0 (表に正解の行が無い分子は molecule_id の crc32 % 2、差は 0 なので向きに効かない)',
                   select='選ぶ半分で (腕 + 守り(θ) − 腕) の D3_tt が最大の θ (同点は小さい θ)。0 を含む ([[choose-half-grid-needs-zero]])',
                   read='読む半分で 腕 + 守り − δ + 守り (δ は同じ手順で選んだ θ、PROP-128 の q50 と照合) の D3・D3_tt・D3_x2a・G_C1・J-c1np・J-c1x・jnp_c1。全分子も記述'),
        reading=dict(
            layers='C1 (MM2-A) / np の C1 (jnp_c1) / C2a (MB32) / C2b (E180 + rest) を CI つきで並べる。C2a だけ負・他が正の形は事前に見込んだ層の取り引き (LB の腕は単純効果の線だけで替える)',
            reach='lane ごとに C の届く分子の MRR (mrr_given_c の型) を並べる',
            np250='J-np・J-c1np・jnp_c1 は同じ 250 分子 = 1 つの「np の 250」として数える (重ねない)',
            selection=('10 列は 9 lane で選んだ → 9 lane は楽観側。選択の外の確かめは J-c1x だけ。MM2-A の C1 の点 ≥ 0 かつ J-c1x の上端 < 0 → 「lane の選択の楽観」、'
                       '両方負 → 「見込んだ C1 の損」。どちらも自動で外さない'),
            two_by_two='単純効果 4 つ・平均の主効果 R = ((δR − δ) + (束 − δL))/2・L = ((δL − δ) + (束 − δR))/2・交互作用 I = 束 − δL − δR + δ を記述 (I は s が ~2 倍で識別しにくい)',
            lb_role='期待 +0.003 は LB の尺で ~0.1 分子 → 判定・機序は手元、LB は予期せぬの確認と第 2 段の 1 点'),
        mechanism=dict(
            M1='C2b の決定の対 (まとめた δ の重複除去後の 1-2 位で片方だけ正解) で、まとめた束が 2 位の正解を 1 位に上げた数 − 1 位の正解を下げた数。予言 > 0',
            M2='jnp_c1 で C の 1 位の行が e1 の 1 位の行 (e1_rank == 1) でない分子の数 (seed ごとの平均、δ 99.5/seed と照合) と、そのうち e1 の 1 位が正解の数。δR・δL・束で。束で減れば抜け具合の効き、増えれば票の H の C1 の向きか LRANK の C1 の損',
            M3='分子で一定の 19 列 (p129_g0 part_c の定義: H の 99% 以上の分子で 1 種類) の gain の割合。予言: δL・δLR で δ (1.8%) より下がる',
            M4=dict(rule='jnp_c1 の P(C2) が δR の列で δ の +0.03 以内', value_before_freeze=PC),
            M5='δL − δ の C2b と MM2-A の C1 の符号。C2b ≥ 0・C1 ≤ 0 なら交換の型',
            M6='δR_lib − δR の層ごとの符号 (MM2-A・jnp_c1 / C2a / C2b)、記述',
            M7='列の束ごとの gain の割合 (RELX の票 4 と抜け具合 6、雑音 10)。使われていなければ「使われない」側',
            M8='層ごとの |勾配| × 重み の取り分 (1 本目と最後の木、全 H の学習で) を δ・δL で (記述)。binary の 5 割りの MRR@25 の曲線の最大の位置 (trees.json の curves_seed7)',
            M9='まとめた C の正解の順位を {1, 2, 3, 4〜25, 外} で δ → 束 (と δR・δL) の遷移 (層・lane ごと、分子の数)。落とした (1 → 2 以下)・直した (2 以下 → 1)・2〜3 位の入れ替え (2 ↔ 3) と ΔRR の分子相当'),
        h_src2='H-src ② (由来の判別の ΔAUC) は PROP-128 の器 (p128_fit の f_pool の作り) が main に無いので段 2 では未測。128 の merge の後に記述で足す',
        not_in_stage2='4 群の分子相当・f*・腕 − v5_J−′ は第 2 段の材料で、submission-p129-rule (段 3) の前に足す (段 2 は腕 − δ の差と腕 − v5 の 9 lane だけ)',
        forecast=dict(prior_P1='+0.003 (−0.010〜+0.013) [仮] (起案)', slope=slope,
                      slope_note='lane の差 = 傾き × H の OOF の差 (p123-s0 slopes.json の固定値 C2a 1.218・C2b 0.158、C1 は固定値が無く 1.0 を置く [仮])',
                      reregistered_P1=P1, by_arm=fcs, rows_prob=rows_prob,
                      M_lines=dict(M4_line=0.03, M3_prior=0.018)),
        feat_summary=dict(excluded_with_truth=FE['excluded_with_truth'], h_by_layer_nvalid=FE['h_by_layer'],
                          h_frac_q_fwd_all_missing_by_layer=FE['h_frac_q_fwd_all_missing_by_layer']),
    )
    jdump(p, R, overwrite=False)


def load_rules():
    return json.load(open(os.path.join(EVR, 'rules.json')))


# ---------------------------------------------------------------- 段 2: run (H 全体で学び panel を予測)
def _init_run():
    spec, A = arms_def()
    X, base, o = h_table129()
    T = X[base].reset_index(drop=True)
    FL = {t: load_feat(t) for t in EVAL}
    _G.update(spec=spec, A=A, T=T, FL=FL, R=load_rules())


def _run_job(args):
    import lightgbm as lgb
    a, sd = args
    spec, A, T, FL, R = _G['spec'], _G['A'], _G['T'], _G['FL'], _G['R']
    arm = A[a]; feats = arm['feats']; n = int(R['arms'][a]['n_trees'])
    t0 = time.time()
    if arm['obj'] == 'binary':
        d = lgb.Dataset(T[feats], T.y.astype(int), weight=K.weights_binary(T), free_raw_data=False)
    else:
        d = lgb.Dataset(T[feats], T.y.astype(int), weight=K.weights_rank(T), group=K.groups(T), free_raw_data=False)
    bst = lgb.train(prm(spec, arm, sd), d, num_boost_round=n)
    assert bst.current_iteration() == n
    os.makedirs(MODD, exist_ok=True)
    bst.save_model(os.path.join(MODD, f'{a}_s{sd}.txt'))
    P = {t: bst.predict(F[feats], raw_score=True) for t, F in FL.items()}
    gain = pd.Series(bst.feature_importance('gain'), index=bst.feature_name()).to_dict()
    return a, sd, P, gain, time.time() - t0


def stage_run():
    R = load_rules()
    spec, A = arms_def()
    assert set(R['arms']) == set(A)
    os.makedirs(PRED, exist_ok=True)
    jobs = [(a, sd) for a in A for sd in SEEDS8 if not os.path.exists(os.path.join(PRED, f'{a}_s{sd}.pkl'))]
    log('run jobs', len(jobs), 'workers', NWORK)
    for a, sd, P, gain, dt in run_pool(_run_job, jobs):
        pickle.dump(dict(P=P, gain=gain, sec=dt), open(os.path.join(PRED, f'{a}_s{sd}.pkl'), 'wb'))
        log('run', a, sd, f'{dt:.0f}s')
    log('run 済み')


# ---------------------------------------------------------------- 段 2: score
def ranks_pos(m, s, a, k, y):
    """分子ごとの正解の位置 (25 位まで、外は 0)。並べ = s 降順・a 昇順・安定、(m, k) の重複除去"""
    D = pd.DataFrame(dict(m=m, s=s, a=a, k=k, y=y))
    D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
    D['pos'] = D.groupby('m', sort=False).cumcount() + 1
    return D[D.y & (D.pos <= 25)].groupby('m').pos.min()


def full_pos(m, s, a, k, y):
    """25 位で切らない正解の位置 (M9 の 25 外を分けるため)。正解の行が無い分子は無い"""
    D = pd.DataFrame(dict(m=m, s=s, a=a, k=k, y=y))
    D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
    D['pos'] = D.groupby('m', sort=False).cumcount() + 1
    return D[D.y].groupby('m').pos.min()


def guard_pos(F, s, r, theta):
    from c127.guard import ranked_table, guard
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.k.values, e1top=(F.e1_rank == 1).values, y=F.y.values.astype(bool)))
    Rt = ranked_table(D, drop_nosmiles=False)
    G, info = guard(Rt, theta)
    t = G[G.y & (G.pos <= 25)].groupby('m').pos.min()
    return t, info


def rr(pos):
    pos = np.asarray(pos, float)
    return np.where(pos > 0, 1.0 / np.maximum(pos, 1), 0.0)


def boot_mol(d, B=2000, seed=20261103):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)


def stage_score():
    import p119_score as PS
    R = load_rules()
    spec, A = arms_def()
    assert not os.path.exists(os.path.join(EVS, 's1.json')), 's1.json は書き済み'
    FL = {t: load_feat(t) for t in EVAL}
    for t, F in FL.items():
        F['k'] = F.mkey.fillna('#' + F.key)
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'panel', 'layer', 'cl', 'base', 'r_post_base'])
    S1['molecule_id'] = S1.molecule_id.astype(str)
    key9 = list(zip(S1.lane, S1.molecule_id))
    JM = {t: sorted(FL[t].molecule_id.unique()) for t in ('j_c1np', 'j_c1x')}
    # 予測の読み込み
    RAW, GAIN = {}, {}
    for a in A:
        L_ = [pickle.load(open(os.path.join(PRED, f'{a}_s{sd}.pkl'), 'rb')) for sd in SEEDS8]
        RAW[a] = {t: np.stack([x['P'][t] for x in L_]) for t in EVAL}
        GAIN[a] = [x['gain'] for x in L_]
    # ---- H1: δ の再生 (保存の点・保存の順位)
    p128_rk = pickle.load(open(os.path.join(B, 'pred', 'ranks.pkl'), 'rb'))
    H1 = {}
    for t in LANES9:
        Rf = pd.read_parquet(os.path.join(B, 'c0', 'ref', f'{t}.parquet'))
        H1[t] = float(np.abs(RAW['delta'][t].mean(0) - Rf.r.values).max())
    assert max(H1.values()) < 1e-9, ('H1 δ の raw', H1)
    # ---- seed ごとの順位 → RR (9 lane の S1 の順・J の分子の順)
    POS = {}          # (a, sd_idx) -> {(t, m): pos}
    for a, c in A.items():
        for i in range(8):
            d = {}
            for t, F in FL.items():
                s, _ = seed_scores(c['obj'], F.molecule_id.values, RAW[a][t][i])
                d.update({(t, m): int(v) for m, v in ranks_pos(F.molecule_id.values, s, F.A_a_rank.values, F.k.values, F.y.values.astype(bool)).items()})
            POS[(a, i)] = d
    # identity: δ の seed ごとの順位 = PROP-128 の保存の順位
    mis = 0
    for i, sd in enumerate(SEEDS8):
        ref = p128_rk['rk'][('delta', sd)]
        mine = POS[('delta', i)]
        ks = set(ref) | set(mine)
        mis += sum(int(ref.get(k_, 0)) != mine.get(k_, 0) for k_ in ks)
    H1['rank_mismatch_vs_p128'] = int(mis)
    assert mis == 0, ('δ の順位が PROP-128 の保存と違う', mis)
    PER = {a: np.array([rr([POS[(a, i)].get(k_, 0) for k_ in key9]) for i in range(8)]) for a in A}
    PERJ = {a: {t: np.array([rr([POS[(a, i)].get((t, m), 0) for m in JM[t]]) for i in range(8)]) for t in JM} for a in A}
    for a in A:
        S1[a] = PER[a].mean(0)
    P128 = pd.read_parquet(os.path.join(B, 'pred', 's1_per_mol.parquet'))
    P128['molecule_id'] = P128.molecule_id.astype(str)
    chk = S1[['lane', 'molecule_id', 'delta']].merge(P128[['lane', 'molecule_id', 'delta']], on=['lane', 'molecule_id'])
    H1['per_mol_delta_vs_p128'] = float((chk.delta_x - chk.delta_y).abs().max())
    assert len(chk) == len(S1) and H1['per_mol_delta_vs_p128'] < 1e-12
    # C の届く分子
    tin = {(t, m) for t in LANES9 for m in set(FL[t].molecule_id[FL[t].y.astype(bool)])}
    S1['reach'] = [k_ in tin for k_ in key9]
    reachJ = {t: np.array([m in set(FL[t].molecule_id[FL[t].y.astype(bool)]) for m in JM[t]]) for t in JM}
    for a in A:
        assert (PER[a][:, ~S1.reach.values] == 0).all(), (a, '届かない分子に RR')
        for t in JM:
            assert (PERJ[a][t][:, ~reachJ[t]] == 0).all()
    W = PS.W

    def cellpt(v, c):
        mk = PS.cell_mask(S1, c).values
        return float(np.asarray(v)[mk].mean())

    def d3v(v):
        return sum(W[c] * cellpt(v, c) for c in W)

    def pair(a, b=None, cols=None):
        """腕 a − 腕 b (b = None は 0)。a・b は腕の名前か (8, n) の配列の辞書のキー。cols: {'name': (perA, perB, perJ_A, perJ_B)} で組み合わせも"""
        pa, pb = cols if cols is not None else (PER[a], PER[b] if b else np.zeros_like(PER[a]))
        S1['_a'] = pa.mean(0); S1['_b'] = pb.mean(0)
        c = PS.contrast(S1, '_a', '_b')
        dseed = pa - pb
        ns = len(dseed)
        ps = np.array([d3v(dseed[i]) for i in range(ns)]); tau = float(ps.std(ddof=1) / np.sqrt(ns)) if ns > 1 else 0.0
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2))
        out = dict(D3=dict(d=c['D3']['d'], se=c['D3']['s'], tau=tau, s=s, lo=c['D3']['d'] - 1.96 * s, hi=c['D3']['d'] + 1.96 * s),
                   mb32_loo=c['mb32_loo'], D3_x2a=float(W['C1'] * c['C1']['d'] + W['C2b'] * c['C2b']['d']), cells={})
        for cc in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1'):
            pc = np.array([cellpt(dseed[i], cc) for i in range(ns)]); t_ = float(pc.std(ddof=1) / np.sqrt(ns)) if ns > 1 else 0.0
            s_ = float(np.sqrt(c[cc]['se'] ** 2 + t_ ** 2))
            out['cells'][cc] = dict(n=c[cc]['n'], d=c[cc]['d'], se=c[cc]['se'], tau=t_, s=s_, lo=c[cc]['d'] - 1.96 * s_, hi=c[cc]['d'] + 1.96 * s_,
                                    touched=c[cc].get('touched'))
        # 行
        D = out['D3']
        out['row'] = 1 if (D['d'] >= 0.004 and D['lo'] > 0) else (3 if D['hi'] < 0 else 2)
        out['loo_lo_pos'] = bool(c['mb32_loo']['min'] - 1.96 * s > 0)
        return out, c

    def jpair(ja, jb):
        out = {}
        reps = {}
        for t in JM:
            pa, pb = ja[t], jb[t]
            d = pa.mean(0) - pb.mean(0)
            b = boot_mol(d, seed=20261103 + (0 if t == 'j_c1np' else 1))
            tau = float((pa - pb).mean(1).std(ddof=1) / np.sqrt(len(pa))) if len(pa) > 1 else 0.0
            se = float(b.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
            out[t] = dict(n=int(len(d)), d=float(d.mean()), se=se, tau=tau, s=s, lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s),
                          moved=int((np.abs(d) > 1e-12).sum()), reach=int(reachJ[t].sum()),
                          mrr_a=float(pa.mean()), mrr_b=float(pb.mean()))
            reps[t] = b
        return out, reps

    def d3tt(pa, pb, ja, jb, c, jreps):
        """D3_tt と s。C2a・C2b の bootstrap は p119_score と同じ塊と seed (contrast と同じ index)"""
        S1['_d'] = pa.mean(0) - pb.mean(0)
        bc = {cc: PS.boot_cell(S1, cc, '_d')[0] for cc in ('C2a', 'C2b')}
        jd = {t: float((ja[t].mean(0) - jb[t].mean(0)).mean()) for t in JM}
        pt = 0.2 * (jd['j_c1np'] + jd['j_c1x']) / 2 + 0.3 * c['C2a']['d'] + 0.3 * c['C2b']['d']
        bt = 0.2 * (jreps['j_c1np'] + jreps['j_c1x']) / 2 + 0.3 * bc['C2a'] + 0.3 * bc['C2b']
        dseed = pa - pb
        ps = np.array([0.2 * ((ja['j_c1np'][i] - jb['j_c1np'][i]).mean() + (ja['j_c1x'][i] - jb['j_c1x'][i]).mean()) / 2
                       + 0.3 * cellpt(dseed[i], 'C2a') + 0.3 * cellpt(dseed[i], 'C2b') for i in range(8)])
        tau = float(ps.std(ddof=1) / np.sqrt(8)); se = float(bt.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
        return dict(d=float(pt), se=se, tau=tau, s=s, lo=float(pt - 1.96 * s), hi=float(pt + 1.96 * s))

    def full(a, b, pa=None, pb=None, ja=None, jb=None):
        pa = PER[a] if pa is None else pa; pb = PER[b] if pb is None else pb
        ja = PERJ[a] if ja is None else ja; jb = PERJ[b] if jb is None else jb
        o, c = pair(None, None, cols=(pa, pb))
        jo, jr = jpair(ja, jb)
        o['J'] = jo
        o['D3_tt'] = d3tt(pa, pb, ja, jb, c, jr)
        return o

    res = dict(prop='PROP-129', stage='p129-s1', H1=H1, n_trees={a: R['arms'][a]['n_trees'] for a in A}, contrasts={}, vs_v5={}, two_by_two={})
    # ---- 主と腕 − δ
    for a in A:
        if a == 'delta':
            continue
        res['contrasts'][f'{a}-delta'] = full(a, 'delta')
        log('contrast', a, json.dumps({k: round(v, 4) for k, v in res['contrasts'][f'{a}-delta']['D3'].items()}))
    main = res['contrasts']['deltaLR-delta']
    res['main'] = dict(pair='deltaLR − delta', row=main['row'], verdict={1: 'positive (local)', 2: 'tie (local)', 3: 'rejected (local)'}[main['row']],
                       D3=main['D3'], D3_x2a=main['D3_x2a'], mb32_loo=main['mb32_loo'], loo_lo_pos=main['loo_lo_pos'])
    # ---- 2×2 (単純効果・主効果・交互作用) と束を起点の単純効果
    combos = {
        'deltaLR-deltaL': (PER['deltaLR'], PER['deltaL'], PERJ['deltaLR'], PERJ['deltaL']),
        'deltaLR-deltaR': (PER['deltaLR'], PER['deltaR'], PERJ['deltaLR'], PERJ['deltaR']),
        'R_main': ((PER['deltaR'] - PER['delta'] + PER['deltaLR'] - PER['deltaL']) / 2, 0 * PER['delta'],
                   {t: (PERJ['deltaR'][t] - PERJ['delta'][t] + PERJ['deltaLR'][t] - PERJ['deltaL'][t]) / 2 for t in JM}, {t: 0 * PERJ['delta'][t] for t in JM}),
        'L_main': ((PER['deltaL'] - PER['delta'] + PER['deltaLR'] - PER['deltaR']) / 2, 0 * PER['delta'],
                   {t: (PERJ['deltaL'][t] - PERJ['delta'][t] + PERJ['deltaLR'][t] - PERJ['deltaR'][t]) / 2 for t in JM}, {t: 0 * PERJ['delta'][t] for t in JM}),
        'I': (PER['deltaLR'] - PER['deltaL'] - PER['deltaR'] + PER['delta'], 0 * PER['delta'],
              {t: PERJ['deltaLR'][t] - PERJ['deltaL'][t] - PERJ['deltaR'][t] + PERJ['delta'][t] for t in JM}, {t: 0 * PERJ['delta'][t] for t in JM}),
        'deltaR_lib-deltaR': (PER['deltaR_lib'], PER['deltaR'], PERJ['deltaR_lib'], PERJ['deltaR']),
        'deltaLR_lib-deltaLR': (PER['deltaLR_lib'], PER['deltaLR'], PERJ['deltaLR_lib'], PERJ['deltaLR']),
        'deltaLR_R3-deltaLR': (PER['deltaLR_R3'], PER['deltaLR'], PERJ['deltaLR_R3'], PERJ['deltaLR']),
        'deltaXR-deltaLR': (PER['deltaXR'], PER['deltaLR'], PERJ['deltaXR'], PERJ['deltaLR']),
        'deltaLN_id-deltaL': (PER['deltaLN_id'], PER['deltaL'], PERJ['deltaLN_id'], PERJ['deltaL']),
        'deltaLN_row-deltaL': (PER['deltaLN_row'], PER['deltaL'], PERJ['deltaLN_row'], PERJ['deltaL']),
    }
    for nm, (pa, pb, ja, jb) in combos.items():
        res['two_by_two'][nm] = full(None, None, pa=pa, pb=pb, ja=ja, jb=jb)
        log('combo', nm, json.dumps({k: round(v, 4) for k, v in res['two_by_two'][nm]['D3'].items()}))
    # ---- LB の腕の規則 (論点 7、凍結のとおり)
    sLL, sLR = res['two_by_two']['deltaLR-deltaL']['D3'], res['two_by_two']['deltaLR-deltaR']['D3']
    arm = 'deltaLR'; note = ''
    if sLL['hi'] < 0 and sLR['hi'] < 0:
        arm = None; note = '束 − δL・束 − δR とも上端 < 0 → 司令へ'
    elif sLL['hi'] < 0:
        arm = 'deltaL'
    elif sLR['hi'] < 0:
        arm = 'deltaR'
    lbstop = None if arm is None else bool(res['contrasts'][f'{arm}-delta']['D3']['hi'] < 0)
    res['lb_arm'] = dict(arm=arm, note=note, stop4=lbstop, lb_stage1=('司令へ' if arm is None else ('stop(4)' if lbstop else 'go')),
                         simple=dict(LR_minus_L=sLL, LR_minus_R=sLR))
    # ---- 腕 − v5 (9 lane、記述)
    for a in ('delta', 'deltaR', 'deltaL', 'deltaLR'):
        o, _ = pair(None, None, cols=(PER[a], np.tile(S1.base.values, (8, 1))))
        res['vs_v5'][a] = dict(D3=o['D3'], D3_x2a=o['D3_x2a'], cells={k: dict(d=v['d'], lo=v['lo'], hi=v['hi']) for k, v in o['cells'].items()})
    # ---- 層ごとの MRR と C の届く分子の MRR
    lay = {}
    for a in A:
        lay[a] = {}
        for cc in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1'):
            mk = PS.cell_mask(S1, cc).values
            lay[a][cc] = dict(n=int(mk.sum()), n_reach=int((mk & S1.reach.values).sum()), mrr=float(S1.loc[mk, a].mean()),
                              mrr_reach=float(S1.loc[mk & S1.reach.values, a].mean()))
        for t in JM:
            lay[a][t] = dict(n=len(JM[t]), n_reach=int(reachJ[t].sum()), mrr=float(PERJ[a][t].mean()), mrr_reach=float(PERJ[a][t][:, reachJ[t]].mean()))
        lay[a]['by_lane_reach'] = {ln: float(S1.loc[(S1.lane == ln) & S1.reach, a].mean()) for ln in LANES9}
    res['layers'] = lay
    res['reach_counts'] = {ln: dict(n=int((S1.lane == ln).sum()), reach=int(((S1.lane == ln) & S1.reach).sum())) for ln in LANES9}
    # ---- まとめた C (M1・M9・まとめた対)
    AGG = {}
    for a, c in A.items():
        AGG[a] = {t: agg_scores(c['obj'], F.molecule_id.values, RAW[a][t]) for t, F in FL.items()}
    nsd0 = {t: zscore(FL[t].molecule_id.values, RAW['deltaLR'][t][0])[1] for t in EVAL}
    res['sd0_rows_deltaLR_seed7'] = nsd0
    FP = {a: {t: full_pos(F.molecule_id.values, AGG[a][t][0], F.A_a_rank.values, F.k.values, F.y.values.astype(bool)) for t, F in FL.items()} for a in A}

    def agg_rr(a):
        v9 = np.array([rr([FP[a][t].get(m, 0) if FP[a][t].get(m, 0) <= 25 else 0 for t, m in key9])])
        vj = {t: np.array([rr([FP[a][t].get(m, 0) if FP[a][t].get(m, 0) <= 25 else 0 for m in JM[t]])]) for t in JM}
        return v9, vj
    AGR = {a: agg_rr(a) for a in A}
    res['agg_pairs'] = {}
    for a in ('deltaR', 'deltaL', 'deltaLR', 'deltaR_lib', 'deltaLR_lib', 'deltaLR_R3', 'deltaXR', 'deltaN_id', 'deltaN_row', 'deltaLN_id', 'deltaLN_row'):
        o, c = pair(None, None, cols=(AGR[a][0], AGR['delta'][0]))
        jo, jr = jpair(AGR[a][1], AGR['delta'][1])
        res['agg_pairs'][f'{a}-delta'] = dict(D3=o['D3'], D3_x2a=o['D3_x2a'], cells={k: dict(d=v['d'], lo=v['lo'], hi=v['hi']) for k, v in o['cells'].items()},
                                              J={t: dict(d=v['d'], lo=v['lo'], hi=v['hi']) for t, v in jo.items()},
                                              note='まとめた C は 1 本 (τ なし、SE だけ)')

    def cat(p):
        return np.select([p == 1, p == 2, p == 3, (p >= 4) & (p <= 25)], ['1', '2', '3', '4-25'], 'out')
    M9 = {}
    groups9 = {'C1_mm2a': PS.cell_mask(S1, 'C1').values, 'jnp_c1': PS.cell_mask(S1, 'jnp_c1').values, 'C2a_mb32': PS.cell_mask(S1, 'C2a').values,
               'C2b': PS.cell_mask(S1, 'C2b').values}
    for a in ('deltaLR', 'deltaR', 'deltaL'):
        M9[a] = {}
        p0 = np.array([FP['delta'][t].get(m, 0) for t, m in key9]); p1 = np.array([FP[a][t].get(m, 0) for t, m in key9])
        p0 = np.where(p0 == 0, 999, p0); p1 = np.where(p1 == 0, 999, p1)
        gl = dict(groups9)
        for t in JM:
            q0 = np.array([FP['delta'][t].get(m, 0) for m in JM[t]]); q1 = np.array([FP[a][t].get(m, 0) for m in JM[t]])
            gl[t] = (np.where(q0 == 0, 999, q0), np.where(q1 == 0, 999, q1))
        for g, mk in gl.items():
            if isinstance(mk, tuple):
                x0, x1 = mk
            else:
                x0, x1 = p0[mk], p1[mk]
            y0 = rr(np.where(x0 <= 25, x0, 0)); y1 = rr(np.where(x1 <= 25, x1, 0))
            tab = pd.crosstab(pd.Series(cat(x0), name='delta'), pd.Series(cat(x1), name=a))
            drop = (x0 == 1) & (x1 > 1); fix = (x0 > 1) & (x1 == 1); sw23 = ((x0 == 2) & (x1 == 3)) | ((x0 == 3) & (x1 == 2))
            M9[a][g] = dict(n=int(len(x0)), table={f'{i}->{j}': int(tab.loc[i, j]) for i in tab.index for j in tab.columns if tab.loc[i, j]},
                            dropped_top=int(drop.sum()), dropped_rr=float((y1 - y0)[drop].sum()), fixed_top=int(fix.sum()), fixed_rr=float((y1 - y0)[fix].sum()),
                            swap23=int(sw23.sum()), swap23_rr=float((y1 - y0)[sw23].sum()), other_rr=float((y1 - y0)[~(drop | fix | sw23)].sum()),
                            total_rr=float((y1 - y0).sum()))
    res['M9'] = M9
    # ---- M1 (C2b の決定の対、まとめた δ)
    m1 = dict(up=0, down=0, n_pairs=0, n_second_true=0)
    mk = groups9['C2b']
    for t in ('e180_400', 'rest_0', 'rest_1', 'rest_2'):
        F = FL[t]
        mols_c2b = set(S1.molecule_id[(S1.lane == t) & mk])
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=AGG['delta'][t][0], s1=AGG['deltaLR'][t][0], a=F.A_a_rank.values, k=F.k.values, y=F.y.values.astype(bool)))
        D = D[D.m.isin(mols_c2b)]
        D0 = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable').drop_duplicates(['m', 'k'], keep='first')
        D0['pos'] = D0.groupby('m', sort=False).cumcount() + 1
        top2 = D0[D0.pos <= 2]
        g = top2.groupby('m').agg(n=('y', 'size'), ny=('y', 'sum'))
        dec = set(g.index[(g.n == 2) & (g.ny == 1)])
        sec = set(top2.m[(top2.pos == 2) & top2.y & top2.m.isin(dec)])
        fir = dec - sec
        p1 = FP['deltaLR'][t]
        m1['n_pairs'] += len(dec); m1['n_second_true'] += len(sec)
        m1['up'] += sum(int(p1.get(m_, 0) == 1) for m_ in sec)
        m1['down'] += sum(int(p1.get(m_, 0) != 1) for m_ in fir)
    m1['M1'] = m1['up'] - m1['down']
    res['M1'] = m1
    # ---- M2 (jnp_c1 の C の 1 位 ≠ e1 の 1 位)
    M2 = {}
    F = FL['jnp_c1']
    for a in ('delta', 'deltaR', 'deltaL', 'deltaLR'):
        cnt, cnt_true = [], []
        for i in range(8):
            s, r = seed_scores(A[a]['obj'], F.molecule_id.values, RAW[a]['jnp_c1'][i])
            _, info = guard_pos(F, s, r, 0)
            sw = info.e_pos >= 2
            cnt.append(int(sw.sum()))
            e1y = F[(F.e1_rank == 1)].groupby('molecule_id').y.max()
            cnt_true.append(int((sw & e1y.reindex(info.index).fillna(False).astype(bool)).sum()))
        M2[a] = dict(per_seed_mean=float(np.mean(cnt)), e1top_true_per_seed_mean=float(np.mean(cnt_true)))
    res['M2'] = M2
    # ---- M3・M7 (gain の割合)
    import lightgbm as lgb  # noqa: F401
    H = pd.read_parquet(os.path.join(B, 'feat', 'h.parquet'), columns=['molecule_id', *spec['feats']])
    nu = H[spec['feats']].fillna(-9.87e9).groupby(H.molecule_id).nunique()
    const = [c for c in spec['feats'] if (nu[c] == 1).mean() >= 0.99]
    M37 = {}
    for a in A:
        sh = []
        for g in GAIN[a]:
            gs = pd.Series(g); tot = gs.sum()
            sh.append(dict(const=float(gs.reindex(const).fillna(0).sum() / tot),
                           relx_vote=float(gs.reindex(R_MAIN[:4]).fillna(0).sum() / tot), relx_lead=float(gs.reindex(R_MAIN[4:]).fillna(0).sum() / tot),
                           rlib=float(gs.reindex(R_LIB).fillna(0).sum() / tot), r3=float(gs.reindex(R_3).fillna(0).sum() / tot),
                           noise=float(gs.reindex(NZ_ID + NZ_ROW).fillna(0).sum() / tot)))
        M37[a] = {k: float(np.mean([x[k] for x in sh])) for k in sh[0]}
    res['M3_M7_gain_share'] = dict(n_const=len(const), by_arm=M37)
    # ---- 守り (seed ごと、θ は腕ごとの格子、選ぶ半分で D3_tt)
    half = {}
    for t, F in FL.items():
        tk = F[F.y.astype(bool)].groupby('molecule_id').k.first()
        mids = F.molecule_id.unique()
        half[t] = {m: (zlib.crc32(str(tk[m]).encode()) % 2 == 0) if m in tk.index else (zlib.crc32(m.encode()) % 2 == 0) for m in mids}
    ch9 = np.array([half[t].get(m, zlib.crc32(m.encode()) % 2 == 0) for t, m in key9])
    chJ = {t: np.array([half[t][m] for m in JM[t]]) for t in JM}
    GPOS = {}

    def gall(a):
        """腕 a の全 θ の守り (seed ごと)。並べた表は θ に依らないので (seed, 表) ごとに 1 回"""
        from c127.guard import ranked_table, guard
        grid = R['arms'][a]['theta_grid']
        acc = {ti: dict(d=[{} for _ in range(8)], fire=np.zeros(8)) for ti in range(len(grid))}
        for i in range(8):
            for t, F in FL.items():
                s, r = seed_scores(A[a]['obj'], F.molecule_id.values, RAW[a][t][i])
                D = pd.DataFrame(dict(m=F.molecule_id.values, s=s, r=r, a=F.A_a_rank.values, k=F.k.values, e1top=(F.e1_rank == 1).values,
                                      y=F.y.values.astype(bool)))
                Rt = ranked_table(D, drop_nosmiles=False)
                for ti, th in enumerate(grid):
                    G, info = guard(Rt, th)
                    tp = G[G.y & (G.pos <= 25)].groupby('m').pos.min()
                    acc[ti]['d'][i].update({(t, m): int(v) for m, v in tp.items()})
                    if t in LANES9:
                        acc[ti]['fire'][i] += int(info.fire.sum())
        for ti in acc:
            d = acc[ti]['d']
            GPOS[(a, ti)] = (np.array([rr([d[i].get(k_, 0) for k_ in key9]) for i in range(8)]),
                             {t: np.array([rr([d[i].get((t, m), 0) for m in JM[t]]) for i in range(8)]) for t in JM},
                             float(acc[ti]['fire'].mean()) / len(S1), d)

    def gper(a, ti):
        if (a, ti) not in GPOS:
            gall(a)
        return GPOS[(a, ti)][:3]
    # identity: θ = 0 は腕と一致、δ の守りの順位 = PROP-128 の保存 (GP)
    p0, j0, _ = gper('delta', 0)
    assert np.array_equal(p0, PER['delta']) and all(np.array_equal(j0[t], PERJ['delta'][t]) for t in JM)
    gmis = 0
    for ti in range(len(R['arms']['delta']['theta_grid'])):
        th = R['arms']['delta']['theta_grid'][ti]
        assert abs(th - p128_rk['grid'][ti]) < 1e-12 or (np.isinf(th) and np.isinf(p128_rk['grid'][ti]))
        d = GPOS[('delta', ti)][3]
        for i, sd in enumerate(SEEDS8):
            for t, F in FL.items():
                ref = p128_rk['GP'][(ti, sd, t)]
                gmis += sum(int(ref.get(m, 0)) != d[i].get((t, m), 0) for m in set(ref) | set(F.molecule_id.unique()))
    res['H3_guard_vs_p128_GP'] = int(gmis)
    guard_res = {}

    def d3tt_half(pa, pb, ja, jb, sel):
        mk9 = sel(ch9)
        v = pa.mean(0) - pb.mean(0)
        c2a = float(v[PS.cell_mask(S1, 'C2a').values & mk9].mean()); c2b = float(v[PS.cell_mask(S1, 'C2b').values & mk9].mean())
        jn = float((ja['j_c1np'].mean(0) - jb['j_c1np'].mean(0))[sel(chJ['j_c1np'])].mean())
        jx = float((ja['j_c1x'].mean(0) - jb['j_c1x'].mean(0))[sel(chJ['j_c1x'])].mean())
        return 0.2 * (jn + jx) / 2 + 0.3 * c2a + 0.3 * c2b
    for a in ('delta', 'deltaR', 'deltaL', 'deltaLR', 'deltaR_lib', 'deltaLR_lib', 'deltaLR_R3', 'deltaXR'):
        grid = R['arms'][a]['theta_grid']
        sc = []
        for ti in range(len(grid)):
            pa, ja, fr = gper(a, ti)
            sc.append(dict(theta=grid[ti], choose_D3tt=d3tt_half(pa, PER[a], ja, PERJ[a], lambda h: h), fire_frac=fr))
        best = max(range(len(grid)), key=lambda i: (round(sc[i]['choose_D3tt'], 12), -i))
        guard_res[a] = dict(grid=sc, sel_idx=int(best), theta_sel=grid[best])
    res['guard_select'] = guard_res
    res['guard_delta_sel_matches_p128_q50'] = bool(guard_res['delta']['sel_idx'] == 2)
    # 第 2 段の材料: 腕 + 守り − δ + 守り (読む半分・全分子)
    mat = {}
    pdg, jdg, _ = gper('delta', guard_res['delta']['sel_idx'])
    for a in ('deltaR', 'deltaL', 'deltaLR'):
        pag, jag, _ = gper(a, guard_res[a]['sel_idx'])
        rd = ~ch9
        o_full = full(None, None, pa=pag, pb=pdg, ja=jag, jb=jdg)
        # 読む半分: 半分の外の分子の差を 0 にする代わりに、半分だけの平均 (点) を記述 (CI は全分子の対で)
        v = pag.mean(0) - pdg.mean(0)
        rh = {cc: float(v[PS.cell_mask(S1, cc).values & rd].mean()) for cc in ('C1', 'C2a', 'C2b', 'jnp_c1')}
        jr_ = {t: float((jag[t].mean(0) - jdg[t].mean(0))[~chJ[t]].mean()) for t in JM}
        mat[a] = dict(theta_sel=guard_res[a]['theta_sel'], full=dict(D3=o_full['D3'], D3_tt=o_full['D3_tt'], D3_x2a=o_full['D3_x2a'],
                                                                      G_C1=o_full['cells']['C1'], jnp_c1=o_full['cells']['jnp_c1'], J=o_full['J']),
                      read_half=dict(cells=rh, J=jr_, D3=0.2 * rh['C1'] + 0.3 * rh['C2a'] + 0.3 * rh['C2b'],
                                     D3_tt=0.2 * (jr_['j_c1np'] + jr_['j_c1x']) / 2 + 0.3 * rh['C2a'] + 0.3 * rh['C2b']))
        # 腕 + 守り − 腕 (守りの効き、読む半分)
        mat[a]['guard_gain_read'] = dict(D3_tt=d3tt_half(pag, PER[a], jag, PERJ[a], lambda h: ~h))
    mat['delta'] = dict(theta_sel=guard_res['delta']['theta_sel'],
                        guard_gain_read=dict(D3_tt=d3tt_half(pdg, PER['delta'], jdg, PERJ['delta'], lambda h: ~h)))
    res['second_stage'] = mat
    # ---- per_mol (git 外)
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'cl', 'reach', 'base'] + list(A)
    os.makedirs(P129, exist_ok=True)
    S1[keep].to_parquet(os.path.join(P129, 's1_per_mol.parquet'), index=False)
    jdump(os.path.join(EVS, 's1.json'), res, overwrite=False)
    log('main', json.dumps(res['main'], ensure_ascii=False, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['feat', 'pc2', 'trees', 'freeze', 'run', 'score'])
    a = ap.parse_args()
    dict(feat=stage_feat, pc2=stage_pc2, trees=stage_trees, freeze=stage_freeze, run=stage_run, score=stage_score)[a.stage]()
