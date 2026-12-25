"""PROP-129 段 0 (p129-k): RELX の列の作りの検査 K1・順位の目的の器 K2・δ の再生 K3・時間 K4。panel の C の点 (MRR) は見ない。

  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p129_k.py --stage k1|k2|k3|k4|all
出力: experiments/evidence/p129-k/<stage>.json (集計値だけ、分子 id を含まない)。中間物は data/processed/p129/k/ (git 外)

K1: 13 の表 (h・h_c1・9 lane・j_c1np・j_c1x) に src/c129/relx.py を当て、(a) 抜け具合の作りの確かめ = x − max_{j≠i} x_j を別に計算し、
    1 位でない行で既存の gap (A_a_gap・e1__fz_gap・e1__fr_gap・e1__fragnet__fn_gap・gl_mgap・ice_mgap) と、1 位の行で rx__ld_x と一致
    (線 = float32 の ULP × 2、max(|x_i|, |x の分子の最大|) で、事前に固定) (b) 族の順位で有限の値のある族は分子ごとに 1 位が ≥ 1 本
    (c) 列の全欠け・全ゼロ (d) 列ごとの欠けの割合。外れた gap は基準の集合の違いとして記録する (列は黙って直さない、2 巡目 R5)
K2: δ の学習の表 (oof.pkl の base = 1,143 問い) で lambdarank の器。group の長さ・qid の連続・層 (問いの表の layer 列) の数・有効な問い・
    base の外で正解の行を持つ問いの内訳 / 自前の MRR@25 = p123_fit.qrr (main の規則) を δ の OOF 8 seed に当てて問いごとに一致 /
    δL・δLR を seed 7 の 5 割りで metric None + feval (問いの重みつき MRR@25) の早期停止: best_score の鍵が mrr25 だけ・best_iteration =
    曲線の最初の最大 / min_sum_hessian_in_leaf 0 と既定で木が一致 / 行の重みが lambda に行ごとに掛かる (重み k の問い = k 回複製した問い)
K3: (a) 保存した δ の 8 本 (p128/c0/models) で 9 lane を予測し保存の点 (p128/c0/ref の s・r) と一致 (b) seed 7 の 5 割りを
    学び直して保存の OOF (oof.pkl) と一致 (c) 8 seed × 251 本を H 全体で学び直し、保存の 8 本と 9 lane・j_c1np・j_c1x の予測が一致
K4: e180_400 で RELX の主 10 列のセルと lambdarank 8 本の推論の秒
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import c129  # noqa: E402
from c129 import relx, R_MAIN, R_LIB, R_3  # noqa: E402

PR = os.path.join(ROOT, 'data', 'processed')
B = os.path.join(PR, 'p128')
OUTD = os.path.join(PR, 'p129', 'k')
EV = os.path.join(ROOT, 'experiments', 'evidence', 'p129-k')
LANES9 = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
TABLES = ['h', 'h_c1'] + LANES9 + ['j_c1np', 'j_c1x']
SEEDS8 = [7, 17, 27, 37, 47, 57, 67, 77]
BASE_W = {'C1': 0.25, 'C2a': 0.375, 'C2b': 0.375}
GAP = {'A_a': 'A_a_gap', 'e1__fz': 'e1__fz_gap', 'e1__fr_int': 'e1__fr_gap', 'e1__fragnet__fn_score': 'e1__fragnet__fn_gap',
       'gl': 'gl_mgap', 'ice': 'ice_mgap'}
LD = {'A_a': 'rx__ld_A', 'e1__fz': 'rx__ld_fz', 'e1__fr_int': 'rx__ld_fr', 'e1__fragnet__fn_score': 'rx__ld_fn', 'gl': 'rx__ld_gl', 'ice': 'rx__ld_ice'}
ULP_K = 2.0
NTH = int(os.environ.get('CASMI_MAX_WORKERS', 16))


def log(*a):
    print('[p129 k]', *a, flush=True)


def dump(name, obj):
    os.makedirs(EV, exist_ok=True)
    p = os.path.join(EV, f'{name}.json')
    json.dump(obj, open(p, 'w'), ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('wrote', p)


def lgbm_rules():
    return json.load(open(os.path.join(ROOT, 'experiments/evidence/p117-rule/rules.json')))['train']['lgbm']


def model_params(path):
    """LightGBM の model 文字列の parameters 節 → dict (文字列)"""
    P, on = {}, False
    for ln in open(path):
        ln = ln.strip()
        if ln == 'parameters:':
            on = True; continue
        if on:
            if ln == 'end of parameters':
                break
            if ln.startswith('[') and ': ' in ln:
                k, v = ln[1:-1].split(': ', 1); P[k] = v
    names = None
    for ln in open(path):
        if ln.startswith('feature_names='):
            names = ln.strip().split('=', 1)[1].split(' '); break
    return P, names


def delta_spec():
    meta = json.load(open(os.path.join(B, 'c0', 'features.json')))
    P, names = model_params(os.path.join(B, 'c0', 'models', 'delta_s7.txt'))
    mono = [int(x) for x in P['monotone_constraints'].split(',')]
    assert names == list(meta['feats']) and len(names) == len(mono) == 150, (len(names), len(meta['feats']), len(mono))
    for s in SEEDS8:
        Ps, ns = model_params(os.path.join(B, 'c0', 'models', f'delta_s{s}.txt'))
        assert ns == names and Ps['monotone_constraints'] == P['monotone_constraints'] and int(Ps['seed']) == s
    return dict(feats=names, mono=mono, n_trees=int(meta['n_trees']), P=P, meta=meta)


def prm_binary(spec, seed):
    L = lgbm_rules(); P = spec['P']
    p = dict(objective='binary', num_leaves=L['num_leaves'], learning_rate=L['learning_rate'], min_data_in_leaf=L['min_data_in_leaf'],
             feature_fraction=L['feature_fraction'], bagging_fraction=L['bagging_fraction'], bagging_freq=L['bagging_freq'],
             deterministic=True, force_row_wise=True, seed=seed, num_threads=int(P['num_threads']), verbose=-1,
             monotone_constraints=spec['mono'], metric='binary_logloss')
    for k, v in (('num_leaves', 'num_leaves'), ('learning_rate', 'learning_rate'), ('min_data_in_leaf', 'min_data_in_leaf'),
                 ('feature_fraction', 'feature_fraction'), ('bagging_fraction', 'bagging_fraction'), ('bagging_freq', 'bagging_freq')):
        assert float(P[v]) == float(p[k]), (k, P[v], p[k])
    return p


def prm_rank(spec, seed, feats, objective='lambdarank', **kw):
    p = prm_binary(spec, seed)
    p.update(objective=objective, metric='None', monotone_constraints=spec['mono'] + [0] * (len(feats) - 150))
    if objective == 'lambdarank':
        p.update(lambdarank_truncation_level=30, lambdarank_norm=True)
    p.update(kw)
    return p


# ---------------------------------------------------------------- 表
def h_queries_cached():
    p = os.path.join(PR, 'p129', 'hq.parquet')
    if os.path.exists(p):
        return pd.read_parquet(p)
    import p117_score as S
    Q, _ = S.h_queries()
    Q['molecule_id'] = Q.molecule_id.astype(str)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Q.to_parquet(p)
    return Q


def h_table():
    """δ の学習の表: p128/feat の h ∪ h_c1 (oof.pkl の qid の順)、base = oof.pkl。layer・cid・use は問いの表 (p117_score.h_queries)"""
    o = pickle.load(open(os.path.join(B, 'fit', 'oof.pkl'), 'rb'))
    X = pd.concat([pd.read_parquet(os.path.join(B, 'feat', f'{n}.parquet')) for n in ('h', 'h_c1')], ignore_index=True)
    q = pd.Series(np.asarray(o['qid'], dtype=object))
    assert len(X) == len(q) and (q.str.split(':', n=1).str[1].values == X.molecule_id.astype(str).values).all()
    X['qid'] = q.values
    X['lane'] = X.qid.str.split(':', n=1).str[0]
    Q = h_queries_cached()
    qq = Q.set_index(['lane', 'molecule_id'])
    ix = pd.MultiIndex.from_arrays([X.lane, X.molecule_id.astype(str)])
    for c in ('layer', 'cid', 'use', 'mm2a_overlap'):
        X[c] = qq[c].reindex(ix).values
    import zlib
    X['f'] = X.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)
    base = np.asarray(o['base'], dtype=bool)
    X['k'] = X.mkey.fillna('#' + X.key)
    return X, base, o


def weights_binary(T):
    uq = T.drop_duplicates('qid'); nq = uq.groupby('layer').size().to_dict()
    nrow = T.groupby('qid').qid.transform('size').values
    w = np.array([BASE_W[ly] / nq[ly] for ly in T.layer]) / nrow
    return w / w.mean()


def weights_rank(T):
    """論点 5: 層の重み / 層の問いの数 (問いの中で一定、行数で割らない)、全体を平均 1 に定数倍"""
    uq = T.drop_duplicates('qid'); nq = uq.groupby('layer').size().to_dict()
    w = np.array([BASE_W[ly] / nq[ly] for ly in T.layer])
    return w / w.mean()


def contiguous(qid):
    q = pd.Series(np.asarray(qid))
    runs = (q != q.shift()).sum()
    return int(runs) == int(q.nunique())


def groups(T):
    assert contiguous(T.qid.values), 'qid が連続でない'
    g = T.groupby('qid', sort=False).size().values
    assert g.sum() == len(T)
    return g


class MRR25:
    """問いの重み (層 / 層の問いの数) つきの MRR@25。順位の規則は p123_fit.qrr と同じ (点の降順・同点は A_a_rank の昇順・行の順、
    metric key (無ければ '#'+key) で重複除去して先を残す)。行の順は Dataset の順"""

    def __init__(self, T):
        self.qc = pd.factorize(T.qid.values)[0]
        self.a = T.A_a_rank.values.astype(float)
        self.kc = pd.factorize(T.qid.astype(str).values + '|' + T.k.astype(str).values)[0]
        self.y = T.y.values.astype(bool)
        uq = T.drop_duplicates('qid'); nq = uq.groupby('layer').size().to_dict()
        qly = T.groupby('qid', sort=False).layer.first()
        qorder = pd.unique(T.qid.values)
        self.qw = np.array([BASE_W[qly[q]] / nq[qly[q]] for q in qorder])
        self.qids = qorder

    def rr(self, s):
        s = np.asarray(s, float)
        o = np.lexsort((self.a, -s, self.qc))
        ks = self.kc[o]
        first = ~pd.Series(ks).duplicated().values
        idx = o[first]
        qs = self.qc[idx]
        start = np.r_[0, np.flatnonzero(np.diff(qs)) + 1]
        cnt = np.diff(np.r_[start, len(qs)])
        pos = np.arange(len(qs)) - np.repeat(start, cnt) + 1
        hit = self.y[idx] & (pos <= 25)
        rr = np.zeros(len(self.qw))
        np.maximum.at(rr, qs[hit], 1.0 / pos[hit])
        return rr

    def __call__(self, s):
        return float((self.qw * self.rr(s)).sum() / self.qw.sum())

    def feval(self):
        def f(preds, ds):
            return 'mrr25', self(preds), True
        return f


# ---------------------------------------------------------------- K1
def ulp32(v):
    return np.spacing(np.abs(v).astype(np.float32)).astype(np.float64)


def identity_check(F, R, x, grp):
    """x − max_{j≠i} x_j (別の計算) を 1 位でない行で既存の gap と、1 位の行で rx__ld_x と比べる"""
    v = F[x].astype('float64')
    v = v.where(np.isfinite(v))
    keys = F[grp]
    df = pd.DataFrame(dict(g=keys.values, v=v.values, gap=F[GAP[x]].astype('float64').values, ld=R[LD[x]].values))
    df = df[df.v.notna()]
    n_fin = df.groupby('g').v.transform('count')
    df = df[n_fin >= 2]
    out = dict(n_rows=int(len(df)))
    if not len(df):
        return out
    # max_{j≠i}: 分子の最大と 2 番目 (重複を含む降順の 2 番目) を別に
    srt = df.sort_values(['g', 'v'], ascending=[True, False], kind='stable')
    top1 = srt.groupby('g').v.nth(0); top2 = srt.groupby('g').v.nth(1)
    m1 = pd.Series(top1.values, index=srt.loc[top1.index, 'g'].values)
    m2 = pd.Series(top2.values, index=srt.loc[top2.index, 'g'].values)
    M1 = m1.reindex(df.g).values; M2 = m2.reindex(df.g).values
    is_top = df.v.values == M1
    other_max = np.where(is_top, M2, M1)          # 同点の 1 位なら 2 番目 = 1 位の値
    d = df.v.values - other_max
    tol = ULP_K * np.maximum(ulp32(df.v.values), ulp32(M1))
    nt = ~is_top
    gap = df.gap.values
    e_nt = np.abs(d[nt] - gap[nt])
    ok_nt = e_nt <= tol[nt]
    gap_nan_nt = np.isnan(gap[nt])
    e_t = np.abs(d[is_top] - df.ld.values[is_top])
    ok_t = e_t <= tol[is_top]
    gap_top = gap[is_top]
    out.update(
        nontop=dict(n=int(nt.sum()), n_match=int(ok_nt.sum()), n_gap_nan=int(gap_nan_nt.sum()), frac_match=float(ok_nt.mean()) if nt.any() else None,
                    max_abs_err=float(np.nanmax(e_nt)) if nt.any() else None,
                    median_gap_minus_d=float(np.nanmedian(gap[nt] - d[nt])) if nt.any() else None,
                    frac_gap_le_d=float(np.nanmean(gap[nt] <= d[nt] + tol[nt])) if nt.any() else None),
        top=dict(n=int(is_top.sum()), n_match_ld=int(ok_t.sum()), max_abs_err_ld=float(np.nanmax(e_t)) if is_top.any() else None,
                 frac_gap_zero=float(np.nanmean(np.abs(gap_top) <= tol[is_top])), n_gap_nan=int(np.isnan(gap_top).sum()),
                 median_gap=float(np.nanmedian(gap_top)) if is_top.any() else None))
    out['identity_ok'] = bool(ok_nt.all() and ok_t.all())
    # 線 2 (結果の後に足した記述、事前の線は上): 既存の gap が float64 で計算され float32 に丸められたとき誤差は
    # ulp(x)/2 + ulp(max)/2 + ulp(gap)/2 で、|gap| は |x|・|max| を超えうる (x < 0 < max) → |d| を max に入れる
    tol2 = ULP_K * np.maximum(np.maximum(ulp32(df.v.values), ulp32(M1)), ulp32(d))
    ok2 = e_nt <= tol2[nt]
    out['line2_maxabs_x_m_d'] = dict(n_match=int(ok2.sum()), frac_match=float(ok2.mean()) if nt.any() else None,
                                     max_err_in_ulp_gap=float(np.nanmax(e_nt / ulp32(d[nt]))) if nt.any() else None,
                                     identity_ok=bool(ok2.all() and ok_t.all()))
    return out


def fam_has_top(F, grp):
    """族の順位で有限の値のある族は分子ごとに 1 位が ≥ 1 本"""
    from c129.relx import FAM0, FAM_LIB
    R = pd.concat([c129.fam_ranks(F, grp, FAM0), c129.fam_ranks(F, grp, FAM_LIB)], axis=1)
    bad = {}
    for f in R.columns:
        mn = R[f].groupby(F[grp].values).min()
        bad[f] = int(((mn.notna()) & (mn != 1)).sum())
    return bad, R


def stage_k1():
    res = dict(prop='PROP-129', stage='k1', relx_version=c129.VERSION, ulp_line=f'{ULP_K} × float32 の ULP (max(|x_i|, |分子の最大|))、事前に固定。line2 = max に |d| を足した記述 (結果の後)', tables={})
    os.makedirs(OUTD, exist_ok=True)
    allR = []
    for t in TABLES:
        t0 = time.time()
        F = pd.read_parquet(os.path.join(B, 'feat', f'{t}.parquet'))
        grp = 'molecule_id'
        F[grp] = F[grp].astype(str)
        assert len(F) > 0, t
        R = relx(F, grp, parts=('main', 'lib', 'r3'))
        dt = time.time() - t0
        R.astype('float32').to_parquet(os.path.join(OUTD, f'rx_{t}.parquet'))
        bad, _ = fam_has_top(F, grp)
        assert all(v == 0 for v in bad.values()), (t, bad)
        ids = {x: identity_check(F, R, x, grp) for x in GAP}
        miss = {c: float(R[c].isna().mean()) for c in R.columns}
        allnan = [c for c in R.columns if R[c].isna().all()]
        allzero = [c for c in R.columns if R[c].notna().any() and (R[c].fillna(0) == 0).all()]
        # 有限の値が 2 本以上の分子が 1 つでもある点の列の抜け具合が全欠けなら配線切れ
        for x, c in LD.items():
            if ids[x]['n_rows'] > 0:
                assert R[c].notna().any(), (t, c)
        n_mol = int(F[grp].nunique())
        res['tables'][t] = dict(n_rows=int(len(F)), n_mol=n_mol, sec=round(dt, 2), fam_no_top=bad, identity=ids, missing=miss,
                                all_nan=allnan, all_zero=allzero)
        allR.append(R)
        log(t, len(F), n_mol, f'{dt:.1f}s', {x: (v.get('identity_ok'), v.get('nontop', {}).get('frac_match')) for x, v in ids.items()},
            'allnan', allnan, 'allzero', allzero)
    U = pd.concat(allR, ignore_index=True)
    res['union_check'] = c129.check_cols(U, R_MAIN + R_LIB + R_3, 'union')
    # 恒等式の要約: 列ごとに全表で一致したか、外れた表
    summ = {}
    for x in GAP:
        oks = {t: res['tables'][t]['identity'][x].get('identity_ok') for t in TABLES}
        nt = {t: res['tables'][t]['identity'][x].get('nontop', {}).get('frac_match') for t in TABLES}
        summ[x] = dict(gap=GAP[x], all_ok=all(v in (True, None) for v in oks.values()), nontop_frac_match=nt,
                       top_ld_ok=all(res['tables'][t]['identity'][x].get('top', {}).get('n_match_ld') == res['tables'][t]['identity'][x].get('top', {}).get('n')
                                     for t in TABLES if res['tables'][t]['identity'][x]['n_rows']))
    res['identity_summary'] = summ
    dump('k1', res)


# ---------------------------------------------------------------- K2
def ref_qrr(T, s):
    """main の p123_fit.qrr の規則 (同じコードを読む)"""
    import p123_fit as P123
    X = T.reset_index(drop=True)
    rows = pd.Series(True, index=X.index)
    return P123.qrr(X, pd.Series(np.asarray(s), index=X.index), rows.values)


def stage_k2():
    import lightgbm as lgb
    spec = delta_spec()
    X, base, o = h_table()
    T = X[base].copy()
    res = dict(prop='PROP-129', stage='k2', lightgbm=lgb.__version__)
    # 層 (layer 列) の数・有効な問い
    qt = T.groupby('qid', sort=False).agg(layer=('layer', 'first'), n=('y', 'size'), npos=('y', 'sum'))
    res['layers'] = qt.layer.value_counts().to_dict()
    assert res['layers'] == {'C2a': 654, 'C1': 250, 'C2b': 239}, res['layers']
    assert T.use.all()
    qt['valid'] = (qt.npos >= 1) & (qt.n > qt.npos)
    res['valid_by_layer'] = {ly: dict(n_q=int(len(g)), valid=int(g.valid.sum()), single_cand=int((g.n == 1).sum()), multi_pos=int((g.npos >= 2).sum()))
                             for ly, g in qt.groupby('layer')}
    # base の外で正解の行を持つ問いの内訳
    nb = X[~base]
    gq = nb.groupby('qid').agg(npos=('y', 'sum'), use=('use', 'first'), ovl=('mm2a_overlap', 'first'), layer=('layer', 'first'))
    wt = gq[gq.npos > 0]
    res['excluded_with_truth'] = dict(n_q=int(len(wt)), use_false=int((~wt.use.astype(bool)).sum()), mm2a_overlap=int(wt.ovl.astype(bool).sum()),
                                      layer_none=int((wt.layer == 'none').sum()),
                                      use_true_other=int(wt.use.astype(bool).sum()),
                                      note='use_true_other = 問いの表では use だが δ の表の規則 (e1 の群なし・gen51 等) で外れた問い (p128_fit の規則、段 1 で照合)')
    # group・連続
    g = groups(T)
    res['group'] = dict(n_groups=int(len(g)), rows=int(g.sum()), contiguous=True)
    # 自前の MRR@25 = p123_fit.qrr の規則 (δ の OOF の 8 seed)
    M = MRR25(T)
    cmp = {}
    for sd in SEEDS8:
        s = o['oof']['delta'][sd][0][base]
        mine = pd.Series(M.rr(s), index=M.qids)
        ref = ref_qrr(T, s).reindex(M.qids)
        assert np.allclose(mine.values, ref.values, atol=0, rtol=0), sd
        cmp[sd] = dict(n_q=int(len(mine)), all_equal=True)
    sbar = np.mean([o['oof']['delta'][sd][0][base] for sd in SEEDS8], 0)
    res['mrr_impl_vs_p123_qrr'] = dict(per_seed=cmp, note='問いごとの RR が全問い一致 (点の値は記録しない: 段 1 の規則の凍結の前)')
    res['mrr_bar_equal'] = bool(np.allclose(M.rr(sbar), ref_qrr(T, sbar).reindex(M.qids).values, atol=0, rtol=0))
    # RELX 列 (K1 の出力) を結ぶ
    RX = pd.concat([pd.read_parquet(os.path.join(OUTD, f'rx_{n}.parquet')) for n in ('h', 'h_c1')], ignore_index=True)
    assert len(RX) == len(X)
    for c in R_MAIN:
        T[c] = RX[c].values[base]
    L = lgbm_rules()
    arms = {'deltaL': spec['feats'], 'deltaLR': spec['feats'] + R_MAIN}
    res['folds'] = {}
    for arm, feats in arms.items():
        bis = []
        det = []
        for k in range(5):
            tr = T[T.f != k]; va = T[T.f == k]
            dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=weights_rank(tr), group=groups(tr), free_raw_data=False)
            dva = lgb.Dataset(va[feats], va.y.astype(int), weight=weights_rank(va), group=groups(va), reference=dtr)
            Mv = MRR25(va)
            ev = {}
            bst = lgb.train(prm_rank(spec, 7, feats), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva], valid_names=['valid_0'],
                            feval=Mv.feval(), callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False), lgb.record_evaluation(ev)])
            keys = sorted(bst.best_score['valid_0'].keys())
            assert keys == ['mrr25'], keys
            curve = np.asarray(ev['valid_0']['mrr25'])
            first_max = int(np.argmax(curve)) + 1
            assert bst.best_iteration == first_max, (arm, k, bst.best_iteration, first_max)
            # feval の値 = 自前の MRR を best の予測に当てた値
            pv = bst.predict(va[feats], num_iteration=bst.best_iteration)
            assert abs(Mv(pv) - bst.best_score['valid_0']['mrr25']) < 1e-12
            bis.append(int(bst.best_iteration))
            det.append(dict(fold=k, best=int(bst.best_iteration), n_rounds=int(len(curve)), n_train_q=int(tr.qid.nunique()), n_valid_q=int(va.qid.nunique())))
            log(arm, 'fold', k, 'best', bst.best_iteration, 'rounds', len(curve))
        res['folds'][arm] = dict(best=bis, median=int(np.median(bis)), detail=det,
                                 note='木の数の規則 (seed 7・5 割りの best の中央値) の器の確かめ。規則としての凍結は段 1 の p129-rule')
    # hessian: min_sum_hessian_in_leaf = 0 と既定 (1e-3) で木が一致 (重みの尺度が隠れた正則化でない、R6)
    hs = {}
    for arm, feats in arms.items():
        n = res['folds'][arm]['median']
        dtr = lgb.Dataset(T[feats], T.y.astype(int), weight=weights_rank(T), group=groups(T), free_raw_data=False)
        b0 = lgb.train(prm_rank(spec, 7, feats), dtr, num_boost_round=n)
        b1 = lgb.train(prm_rank(spec, 7, feats, min_sum_hessian_in_leaf=0.0), dtr, num_boost_round=n)
        p0 = b0.predict(T[feats]); p1 = b1.predict(T[feats])
        t0 = b0.model_to_string().split('parameters:')[0]; t1 = b1.model_to_string().split('parameters:')[0]
        hs[arm] = dict(n_trees=n, trees_equal=bool(t0 == t1), max_abs_pred_diff=float(np.abs(p0 - p1).max()))
        b0.save_model(os.path.join(OUTD, f'{arm}_s7_full.txt'))
        log('hessian', arm, hs[arm])
    res['hessian'] = hs
    # 行の重みが lambda に行ごとに掛かる: 問いの重み 3 = 同じ問いを 3 回複製 (重み 1) と同じ木。分割の利得が近い列が多いと
    # float の和の順の違いで同点に近い分割が入れ替わるので、器の確かめは列 2 本 (A_a・e1__fz)・max_bin 十分大・bagging なしで行う。
    # 列 4 本・150 本の差は記述 (入れ替わりの大きさ)
    qs = pd.unique(T.qid.values)[:60]
    S = T[T.qid.isin(qs)].copy()
    heavy = set(qs[::4])
    w = np.where(S.qid.isin(heavy), 3.0, 1.0)
    parts = []
    for q, gq_ in S.groupby('qid', sort=False):
        parts.append(gq_)
        if q in heavy:
            parts += [gq_.assign(qid=q + f'#d{j}') for j in (1, 2)]
    D = pd.concat(parts, ignore_index=True)
    dp = dict(min_data_in_bin=1, max_bin=100000)
    wm = {}
    for nm, fs in (('2', ['A_a', 'e1__fz']), ('4', ['A_a', 'e1__fz', 'gl', 'e1__fr_int']), ('150', spec['feats'])):
        P = {}
        for tag, Z, ww in (('w', S, w), ('dup', D, None), ('unw', S, None)):
            p = prm_rank(spec, 7, spec['feats'], min_data_in_leaf=1, min_sum_hessian_in_leaf=0.0, bagging_fraction=1.0, bagging_freq=0,
                         feature_fraction=1.0, **dp)
            p['monotone_constraints'] = [0] * len(fs)
            P[tag] = lgb.train(p, lgb.Dataset(Z[fs], Z.y.astype(int), weight=ww, group=groups(Z), params=dp), num_boost_round=3).predict(S[fs])
        wm[nm] = dict(max_abs_w_vs_dup=float(np.abs(P['w'] - P['dup']).max()), max_abs_w_vs_unw=float(np.abs(P['w'] - P['unw']).max()))
    assert wm['2']['max_abs_w_vs_dup'] < 1e-6 and wm['2']['max_abs_w_vs_unw'] > 1e-3, wm
    res['weight_multiplier'] = dict(n_q=int(len(qs)), n_heavy=int(len(heavy)), by_n_feats=wm, line='列 2 本で 重み vs 複製 < 1e-6 かつ 重み vs 重みなし > 1e-3',
                                    read='重み 3 の問い = 3 回複製と一致 (float32 の勾配の丸めの桁)、重みなしとは違う → 行の重みは問いの中で正規化した lambda と hessian に行ごとに掛かる。'
                                         '列が多いと利得の近い分割が和の順で入れ替わり予測が離れる (器の違いでない)')
    log('weight_multiplier', res['weight_multiplier'])
    dump('k2', res)


# ---------------------------------------------------------------- K3
def lane_pred(models, F, feats):
    P = np.stack([m.predict(F[feats], raw_score=True) for m in models])
    return P


def stage_k3():
    import lightgbm as lgb
    spec = delta_spec(); feats = spec['feats']
    res = dict(prop='PROP-129', stage='k3', n_trees=spec['n_trees'])
    saved = [lgb.Booster(model_file=os.path.join(B, 'c0', 'models', f'delta_s{s}.txt')) for s in SEEDS8]
    assert all(m.current_iteration() == spec['n_trees'] for m in saved)
    # (a) 保存の 8 本 → 保存の点
    ra = {}
    for ln in LANES9:
        F = pd.read_parquet(os.path.join(B, 'feat', f'{ln}.parquet'))
        R = pd.read_parquet(os.path.join(B, 'c0', 'ref', f'{ln}.parquet'))
        assert len(F) == len(R) and (F.molecule_id.astype(str).values == R.molecule_id.astype(str).values).all() and (F.key.values == R.key.values).all()
        raw = lane_pred(saved, F, feats)
        s = (1 / (1 + np.exp(-raw))).mean(0); r = raw.mean(0)
        ra[ln] = dict(n=int(len(F)), max_abs_s=float(np.abs(s - R.s.values).max()), max_abs_r=float(np.abs(r - R.r.values).max()))
        log('K3a', ln, ra[ln])
    res['a_saved_models_vs_ref'] = ra
    # (b) seed 7 の 5 割りの OOF を学び直す
    X, base, o = h_table()
    T = X[base].copy()
    L = lgbm_rules()
    oof7 = o['oof']['delta'][7][0][base]
    rb = {}
    for mode in ('early_stop', 'fixed'):
        pred = np.full(len(T), np.nan); bis = []
        for k in range(5):
            trm = (T.f != k).values; vam = (T.f == k).values
            tr = T[trm]; va = T[vam]
            dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=weights_binary(tr), free_raw_data=False)
            if mode == 'early_stop':
                dva = lgb.Dataset(va[feats], va.y.astype(int), weight=weights_binary(va), reference=dtr)
                b = lgb.train(prm_binary(spec, 7), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                              callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])
                n = b.best_iteration
            else:
                b = lgb.train(prm_binary(spec, 7), dtr, num_boost_round=spec['n_trees']); n = spec['n_trees']
            bis.append(int(n))
            pred[vam] = b.predict(va[feats], num_iteration=n)
        rb[mode] = dict(best=bis, median=int(np.median(bis)), max_abs_vs_saved_oof=float(np.nanmax(np.abs(pred - oof7))))
        log('K3b', mode, rb[mode])
        if mode == 'early_stop':
            assert int(np.median(bis)) == spec['n_trees'], ('木の数の規則の再生', bis)
    res['b_oof_seed7'] = rb
    # (c) 8 seed × 251 本を H 全体で学び直し、保存の 8 本と予測が一致
    dfull = lgb.Dataset(T[feats], T.y.astype(int), weight=weights_binary(T), free_raw_data=False)
    new = []
    for s in SEEDS8:
        b = lgb.train(prm_binary(spec, s), dfull, num_boost_round=spec['n_trees'])
        new.append(b)
        log('K3c seed', s)
    rc = {}
    for ln in LANES9 + ['j_c1np', 'j_c1x']:
        F = pd.read_parquet(os.path.join(B, 'feat', f'{ln}.parquet'))
        P0 = lane_pred(saved, F, feats); P1 = lane_pred(new, F, feats)
        s0 = (1 / (1 + np.exp(-P0))).mean(0); s1 = (1 / (1 + np.exp(-P1))).mean(0)
        # 順位の一致 (分子ごと、点の降順・同点 A_a_rank)
        D = pd.DataFrame(dict(m=F.molecule_id.astype(str).values, a=F.A_a_rank.values, s0=s0, s1=s1))
        D['r0'] = D.sort_values(['m', 's0', 'a'], ascending=[True, False, True], kind='stable').groupby('m').cumcount().reindex(D.index)
        D['r1'] = D.sort_values(['m', 's1', 'a'], ascending=[True, False, True], kind='stable').groupby('m').cumcount().reindex(D.index)
        rc[ln] = dict(n=int(len(F)), max_abs_raw=float(np.abs(P0 - P1).max()), rank_mismatch_rows=int((D.r0 != D.r1).sum()),
                      mols_with_mismatch=int(D[D.r0 != D.r1].m.nunique()))
        log('K3c', ln, rc[ln])
    res['c_retrain_vs_saved'] = rc
    res['h1_n_train_q'] = int(T.qid.nunique())
    dump('k3', res)


# ---------------------------------------------------------------- K4
def stage_k4():
    import lightgbm as lgb
    spec = delta_spec()
    F = pd.read_parquet(os.path.join(B, 'feat', 'e180_400.parquet'))
    F['molecule_id'] = F.molecule_id.astype(str)
    t0 = time.time(); R = relx(F, 'molecule_id', parts=('main',)); t_relx = time.time() - t0
    feats = spec['feats'] + R_MAIN
    G = pd.concat([F[spec['feats']], R[R_MAIN]], axis=1)
    bst = lgb.Booster(model_file=os.path.join(OUTD, 'deltaLR_s7_full.txt'))
    t0 = time.time()
    P = [bst.predict(G[feats]) for _ in SEEDS8]
    Z = pd.DataFrame(np.stack(P, 1)).groupby(F.molecule_id.values).transform(lambda v: (v - v.mean()) / v.std(ddof=0) if v.std(ddof=0) > 0 else v * 0)
    t_pred = time.time() - t0
    t0 = time.time(); R3 = relx(F, 'molecule_id', parts=('r3',)); t_r3 = time.time() - t0
    res = dict(prop='PROP-129', stage='k4', lane='e180_400', n_rows=int(len(F)), n_mol=int(F.molecule_id.nunique()), relx_main_sec=round(t_relx, 3),
               lambdarank_8x_pred_and_std_sec=round(t_pred, 3), n_trees=int(bst.current_iteration()), r3_sec=round(t_r3, 2), threads=NTH,
               note='本番は ~400 分子 × ~79 本で e180_400 (400 分子) と同じ桁。R3 は記述の腕で NB に入れない')
    assert Z.notna().all().all()
    log(res)
    dump('k4', res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['k1', 'k2', 'k3', 'k4', 'all'])
    a = ap.parse_args()
    st = ['k1', 'k2', 'k3', 'k4'] if a.stage == 'all' else [a.stage]
    for s in st:
        globals()[f'stage_{s}']()


if __name__ == '__main__':
    main()
