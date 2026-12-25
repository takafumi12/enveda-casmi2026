"""PROP-128 設計レビュー 1 巡の反映 (B2 の前検査、記述、止める線にしない。.venv・CPU 数分)。

設計レビュー B2: δ は分子で一定の列 (lib_grp_max・top_sim・n_query・q_npeaks など) と lib・analog の水準を足すので、
C1 か C2 かの層の目印 (G0e の AUC、jnp_c1 の P(C2)) が β″_abs より上がる見込み。δ の列 (A の集合の全候補の e1 の特徴) は
段 1 まで無いので、ここでは **代理** で桁を見る: e1 の元の窓 (手元の DB の窓) の行の e1 の 129 列を問いごとに集約し、
β″_abs の集約 (p123_fit.agg_feats) と並べて、p123_fit.g0e / stage_pc2 と同じ分類器・同じ 5 割り・同じ 3 seed で回す。
  腕 (分子単位の集約特徴の束):
    b2_abs      = β″_abs の 28 列 (p123-s0 の G0e 0.909・pc2 0.644 の再現、identity)
    c23         = 源に依らない 23 列 (β″_abs − 経路の点 5)
    c23_const   = c23 + e1 の分子で一定の列 (窓によらない値、δ でもほぼ同じになる)
    c23_e1win   = c23 + e1 の 129 列 (元の窓で集約 = δ の代理。δ では窓が A の集合になるので値は変わる)
    c23_e1win_noconst = c23_e1win から分子で一定の e1 の列を除く (δ_noconst の代理)
  分子で一定の列 = H の e1 の行で、問いの 99% 以上で問いの中の値が 1 種類の列 (検出の結果を記録)
panel の点は見ない (jnp_c1 は既に開いた記述の panel で、見るのは分子単位の特徴から H の分類器が出す P(C2) だけ)。
出力: experiments/evidence/p128-r1/b2pre.json (集計だけ)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p128_r1.py
"""
import glob, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p123_fit as P  # noqa: E402

PR = P.PR
EV = os.path.join(ROOT, 'experiments/evidence/p128-r1')
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
DROP = ['is_gen', 'gen_parent_sim', 'gen_steps', 'gen_parent_tan', 'n_gen', 'gen_rank_fz',   # 生成 6
        'el_c', 'el_n', 'el_o', 'el_sum', 'el_rank', 'n_cand']                               # 要素数 5・n_cand
F_PATH = ['e1_raw', 'e1_rank', 'e1_gap', 'pc_z', 'pc_rank']
C23 = [c for c in P.F_ABS if c not in F_PATH]
T0 = time.time()


def log(*a):
    print(f'[p128 r1 {time.time()-T0:.0f}s]', *a, flush=True)


def h_e1_rows():
    """H の問い (lane, mid) → e1 の元の窓の行 M (p123 e1h と同じ組み立て: h = p2s11 の行、h_c1 = p123 の作り直し / p122 / p2s11)"""
    import p120_e1h as EH
    import p123_hc1x as HX
    import p111_train as TR
    feats, _, _ = TR.rk_meta()
    Q, Y, rec, cols = EH.load_all()
    old = pickle.load(open(os.path.join(PR, 'p122/e1h/e1h.pkl'), 'rb'))
    keep = set(open(os.path.join(PR, 'p123/e1c1/mids.txt')).read().split()) - {''}
    hc1p = set(old['p122']['hc1p'])
    new = HX.load_rows(os.path.join(PR, 'p123/e1c1/rows_fn_s11/jh_own3d_fix/rows/rows'), keep)
    p122rows = HX.load_rows(os.path.join(PR, 'p122/e1c1/rows_fn_s11/jh_own3d_fix/rows/rows'), hc1p)
    e = pickle.load(open(P.E1H, 'rb'))['res']
    pos = {c: i for i, c in enumerate(cols)}
    ix = [pos[f] for f in feats]
    R = {}
    for (lane, m), o in e.items():
        if not o.get('has') or 'pid' not in o:
            continue
        if lane == 'h':
            r = rec.get((m, EH.cls_of(lane, o['layer'])))
        elif m in keep:
            r = new.get(m)
        elif m in hc1p:
            r = p122rows.get(m)
        else:
            r = rec.get((m, 'c1'))
        assert r is not None and len(r['pid']) == len(o['pid']) and np.array_equal(np.asarray(r['pid']), np.asarray(o['pid'])), ('e1 の行と e1h の窓が食い違う', lane, m)
        R[f'{lane}:{m}'] = np.asarray(r['M'])[:, ix].astype(np.float64)
    return feats, R


def j_e1_rows(feats):
    p = glob.glob(os.path.join(PR, 'p111/e1/dprime/jnp_c1/**/p111_feats.pkl'), recursive=True)
    assert len(p) == 1, p
    d = pickle.load(open(p[0], 'rb'))
    pos = {c: i for i, c in enumerate(d['cols'])}
    ix = [pos[f] for f in feats]
    return {str(m): np.asarray(r['M'])[:, ix].astype(np.float64) for m, r in d['mol'].items() if r.get('M') is not None and len(r['M'])}


def const_cols(R, cols):
    """問いの 99% 以上で問いの中の値が 1 種類 (NaN は 1 種類に数える) の列"""
    out = []
    for j, c in enumerate(cols):
        same = [len(np.unique(np.nan_to_num(M[:, j], nan=-9e9))) <= 1 for M in R.values() if len(M) >= 2]
        if np.mean(same) >= 0.99:
            out.append(c)
    return out


def agg_e1(R, qids, cols, ccols):
    """問いごとの集約: 一定の列は値 1 つ、他は min・q50・q90・max・欠けの割合 (p123_fit.agg_feats と同じ型)"""
    rows = []
    for q in qids:
        M = R.get(q)
        d = {}
        for j, c in enumerate(cols):
            if c in DROP:
                continue
            v = M[:, j] if M is not None else np.array([np.nan])
            if c in ccols:
                d[f'e1__{c}'] = float(np.nanmax(v)) if np.isfinite(v).any() else np.nan
            else:
                f = v[np.isfinite(v)]
                d.update({f'e1__{c}_min': f.min() if len(f) else np.nan, f'e1__{c}_q50': np.median(f) if len(f) else np.nan,
                          f'e1__{c}_q90': np.quantile(f, 0.9) if len(f) else np.nan, f'e1__{c}_max': f.max() if len(f) else np.nan,
                          f'e1__{c}_na': float(np.mean(~np.isfinite(v)))})
        rows.append(d)
    return pd.DataFrame(rows, index=qids)


def clf(sd):
    return dict(objective='binary', num_leaves=15, learning_rate=0.05, min_data_in_leaf=10, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, seed=sd, deterministic=True, force_row_wise=True, verbose=-1, num_threads=NTH)


def run_arm(A, meta, AJ, te):
    import lightgbm as lgb
    y = (meta.layer == 'C1').values
    res, pj = [], []
    for sd in (7, 17, 27):
        p = np.full(len(A), np.nan)
        for k in range(5):
            tr, va = (meta.f != k).values, (meta.f == k).values
            m = lgb.train(clf(sd), lgb.Dataset(A[tr], y[tr].astype(int)), num_boost_round=200)
            p[va] = m.predict(A[va])
        res.append(P.auc(y, p))
        m = lgb.train(clf(sd), lgb.Dataset(A, y.astype(int)), num_boost_round=200)
        pj.append(1 - m.predict(AJ[A.columns]))
    pj = pd.Series(np.mean(pj, 0), index=AJ.index)
    lt = te.reindex(pj.index) < 1
    return dict(n_q=int(len(A)), n_c1=int(y.sum()), n_feats=int(A.shape[1]), g0e_auc_by_seed=res, g0e_auc=float(np.mean(res)),
                jnp_pc2_mean=float(pj.mean()), jnp_frac_pc2_gt05=float((pj > 0.5).mean()),
                jnp_pc2_by_e1raw=dict(lt1=float(pj[lt].mean()), ge1=float(pj[~lt].mean()), n_lt1=int(lt.sum())))


def main():
    os.makedirs(EV, exist_ok=True)
    X, base, cnt = P.h_table()
    log('H の学習の問い', cnt)
    feats, R = h_e1_rows()
    log('H の e1 の行', len(R))
    J = pd.read_parquet(os.path.join(P.FEAT120, 'jnp_c1.parquet'))
    J['molecule_id'] = J.molecule_id.astype(str)
    assert J.y.any()
    J = P.rel(J, 'molecule_id'); J['qid'] = J.molecule_id; J['layer'] = 'C1'; J['f'] = -1
    te = P.truth_e1(J)
    RJ = j_e1_rows(feats)
    cc = const_cols(R, feats)
    cc_j = const_cols(RJ, feats)
    log('分子で一定の e1 の列 (H)', len(cc), cc, '/ jnp_c1 でも一定', [c for c in cc if c in cc_j])
    keep = [c for c in feats if c not in DROP]
    assert len(keep) == 129, len(keep)
    qids = sorted(set(X.qid[base]))
    cov_h = float(np.mean([q in R for q in qids]))
    jq = sorted(set(J.molecule_id))
    cov_j = float(np.mean([q in RJ for q in jq]))
    log('e1 の行の被覆 H', cov_h, 'jnp_c1', cov_j)
    assert cov_h > 0.97 and cov_j > 0.9, ('e1 の行の被覆', cov_h, cov_j)
    E = agg_e1(R, qids, feats, cc)
    EJ = agg_e1(RJ, jq, feats, cc)
    const_e = [f'e1__{c}' for c in cc if c not in DROP]
    out = dict(prop='PROP-128', stage='p128-r1 設計レビュー B2 の前検査 (代理、記述、規則に入れない)', train_queries=cnt,
               e1_const_cols=[c for c in cc if c not in DROP], e1_const_cols_also_const_in_jnp=[c for c in cc if c in cc_j and c not in DROP],
               n_e1_cols=len(keep), coverage=dict(h=cov_h, jnp_c1=cov_j), arms={})
    arms = {'b2_abs': (P.F_ABS, None), 'c23': (C23, None), 'c23_const': (C23, const_e),
            'c23_e1win': (C23, list(E.columns)), 'c23_e1win_noconst': (C23, [c for c in E.columns if c not in const_e])}
    for nm, (cols, ecols) in arms.items():
        A, meta = P.agg_feats(X, base, cols)
        AJ, _ = P.agg_feats(J, pd.Series(True, index=J.index), cols)
        if ecols:
            A = A.join(E[ecols]); AJ = AJ.join(EJ[ecols])
        out['arms'][nm] = run_arm(A, meta, AJ, te)
        log(nm, {k: out['arms'][nm][k] for k in ('n_feats', 'g0e_auc', 'jnp_pc2_mean')})
    ref = json.load(open(os.path.join(P.EV0, 'pc2.json')))['arms']['b2_abs']['pc2_mean']
    g0 = json.load(open(os.path.join(P.EV0, 'gate0.json')))
    out['identity'] = dict(pc2_b2_abs_saved=ref, pc2_b2_abs_now=out['arms']['b2_abs']['jnp_pc2_mean'],
                           g0e_b2_abs_saved=(g0.get('G0e') or g0.get('g0e') or {}).get('b2_abs', {}).get('auc'))
    b = out['arms']['b2_abs']
    out['diff_vs_b2_abs'] = {nm: dict(g0e_auc=v['g0e_auc'] - b['g0e_auc'], jnp_pc2=v['jnp_pc2_mean'] - b['jnp_pc2_mean']) for nm, v in out['arms'].items()}
    out['reading'] = ('代理: e1 の列は元の窓 (DB の窓) の行で集約。δ では窓が A の集合になるので非一定の列の値は変わり、一定の列はほぼ同じ。'
                      'jnp_c1 の e1 の行は NB の capture、H は p100_rows の行 (器が違う、設計レビュー R6)。P2・P6 の登録し直しの規則は '
                      'PROP doc 論点 5 (δ の列で凍結前に回し直した値で読む)、この値は承認メモの桁の材料')
    json.dump(out, open(os.path.join(EV, 'b2pre.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('書いた', os.path.join(EV, 'b2pre.json'))


if __name__ == '__main__':
    main()
