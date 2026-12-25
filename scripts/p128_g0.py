"""PROP-128 起案の gate 0 (止める線にしない、予測の登録と腕の設計の材料。.venv・CPU 数分)。
救う対象 = A の集合 (A_a_inB の全候補) に正解が居て、正解の行に e1 の点 (e1_raw、窓の上位 60 だけに付く) が無い分子を、lane (層) ごとに数える。
  - 9 lane (再生の lane) + j_c1np (J-c1 cap10 の J-np 250) + j_c1x (J-c1x 501): 特徴の表 (p120/feat・p122/featc・p123/featc) から
    正解が集合に居るか / 正解の行に e1_raw が有るか。e1 の無い正解は由来の旗 (p117 型の候補の表の f_pool = e1 の手元の DB に居る) で
    「DB に居るが窓の上位 60 の外」と「DB に居ない (PubChem・e2 だけ)」に分ける (表の突き合わせは molecule_id × key、被覆を記録)
  - 今の C (β″_abs、8 seed、p123/pred/ranks.pkl) での RR と上限 (Σ (1 − RR) = 分子相当)。上限は「その分子が全部 1 位になれば」の天井で見込みでない
  - 行の数: 集合の行のうち e1_raw の無い行の割合 (特徴の計算の費用の見積り)
  - H (学習): h ∪ h_c1″ の問いを層ごとに、今の C の学習に入る問い (use ∧ 正解が集合 ∧ e1 の群あり − gen51) と、δ で新しく入れられる問い
    (noe1 = e1 の群が無い問い) と、正解の行に e1 が無い問いの数
出力: experiments/evidence/p128-g0/g0.json (集計だけ、分子ごとの表は書かない)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p128_g0.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data', 'processed'))
EV = os.path.join(ROOT, 'experiments/evidence/p128-g0')
LANES9 = ['mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2']
LAYER = {'mb32': 'C2a', 'e180_400': 'C2b', 'rest_0': 'C2b', 'rest_1': 'C2b', 'rest_2': 'C2b', 'jnp_c1': 'jnp_c1(記述)',
         'mm2a_0': 'C1', 'mm2a_1': 'C1', 'mm2a_2': 'C1', 'j_c1np': 'J-c1np', 'j_c1x': 'J-c1x'}
FEAT = {**{l: f'p120/feat/{l}.parquet' for l in LANES9}, 'j_c1np': 'p122/featc/j_c1np.parquet', 'j_c1x': 'p123/featc/j_c1x.parquet'}
FLAGS = {**{l: f'p117/feat/{l}.parquet' for l in LANES9}, 'j_c1np': 'p117/feat/j_c1.parquet', 'j_c1x': 'p123/feat/j_c1x.parquet'}
SEEDS8 = [7, 17, 27, 37, 47, 57, 67, 77]


def log(*a):
    print('[p128 g0]', *a, flush=True)


def rr_mean(ranks, lane, mids):
    """β″_abs の 8 seed の RR の平均 (分子ごと)。ranks は (lane, mid) → 順位 (25 本の外は無い = 0)"""
    out = np.zeros(len(mids))
    for sd in SEEDS8:
        d = ranks[('b2_abs', sd)]
        out += np.array([1.0 / d[(lane, m)] if d.get((lane, m), 0) > 0 else 0.0 for m in mids])
    return out / len(SEEDS8)


def lane_count(lane, ranks):
    F = pd.read_parquet(os.path.join(PR, FEAT[lane]))
    F['molecule_id'] = F.molecule_id.astype(str)
    assert len(F) > 0 and F.y.any(), (lane, '表が空か正解が無い')
    F['has_e1'] = np.isfinite(F.e1_raw.values.astype(float))
    g = F.groupby('molecule_id', sort=True)
    mols = pd.DataFrame(dict(in_set=g.y.any(), n_rows=g.size(), n_rows_noe1=g.has_e1.apply(lambda s: int((~s).sum())),
                             any_e1=g.has_e1.any()))
    T = F[F.y]
    te = T.groupby('molecule_id').has_e1.any()
    mols['truth_e1'] = te.reindex(mols.index).fillna(False).astype(bool)
    # 由来の旗 (f_pool) を正解の行に付ける
    flag_cov = None
    fp = os.path.join(PR, FLAGS[lane])
    mols['truth_pool'] = np.nan
    if os.path.exists(fp):
        G = pd.read_parquet(fp, columns=['molecule_id', 'key', 'y', 'f_pool'])
        G['molecule_id'] = G.molecule_id.astype(str)
        G = G[G.y]
        tp = G.groupby('molecule_id').f_pool.any()
        hit = mols.index[mols.in_set].isin(tp.index)
        flag_cov = float(hit.mean()) if mols.in_set.any() else None
        mols.loc[tp.index.intersection(mols.index), 'truth_pool'] = tp.reindex(tp.index.intersection(mols.index)).astype(float).values
    mids = list(mols.index)
    mols['rr_b2'] = rr_mean(ranks, lane, mids) if ranks is not None else np.nan
    tgt = mols.in_set & ~mols.truth_e1
    out = dict(layer=LAYER[lane], n_mol=int(len(mols)), truth_in_set=int(mols.in_set.sum()),
               truth_in_set_e1=int((mols.in_set & mols.truth_e1).sum()), target_truth_no_e1=int(tgt.sum()),
               target_frac_of_mol=float(tgt.mean()),
               target_split=dict(in_db_outside_top60=int((tgt & (mols.truth_pool == 1)).sum()),
                                 not_in_db=int((tgt & (mols.truth_pool == 0)).sum()),
                                 flag_unknown=int((tgt & mols.truth_pool.isna()).sum())),
               flag_join_cov_truth_in_set=flag_cov,
               mol_no_e1_at_all=int((~mols.any_e1).sum()),
               rows_per_mol_median=float(mols.n_rows.median()), rows_noe1_frac=float(mols.n_rows_noe1.sum() / mols.n_rows.sum()))
    if ranks is not None:
        out.update(mrr_b2_all=float(mols.rr_b2.mean()),
                   target_rr_b2_mean=float(mols.rr_b2[tgt].mean()) if tgt.any() else None,
                   target_headroom_mol_eq=float((1 - mols.rr_b2[tgt]).sum()),
                   target_headroom_per_mol_all=float((1 - mols.rr_b2[tgt]).sum() / len(mols)),
                   target_at_rank1=int((mols.rr_b2[tgt] >= 0.999).sum()),
                   e1_truth_rr_b2_mean=float(mols.rr_b2[mols.in_set & mols.truth_e1].mean()),
                   e1_truth_headroom_mol_eq=float((1 - mols.rr_b2[mols.in_set & mols.truth_e1]).sum()))
    return out


def h_count():
    import p123_fit as P3
    X, base, cnt = P3.h_table()
    X['has_e1'] = np.isfinite(X.e1_raw.values.astype(float))
    q = X.groupby('qid').agg(layer=('layer', 'first'), use=('use', 'first'), in_pos=('in_pos', 'first'), noe1=('noe1', 'first'),
                             gen51=('gen51', 'first'), n_rows=('y', 'size'), n_rows_noe1=('has_e1', lambda s: int((~s).sum())))
    te = X[X.y].groupby('qid').has_e1.any()
    q['truth_e1'] = te.reindex(q.index).fillna(False).astype(bool)
    res = {}
    for ly, Q in q.groupby('layer'):
        u = Q.use & Q.in_pos
        res[ly] = dict(use_in_pos=int(u.sum()), now_train=int((u & ~Q.noe1 & ~Q.gen51).sum()), noe1_new=int((u & Q.noe1).sum()),
                       gen51=int((u & Q.gen51).sum()), truth_no_e1_among_now=int((u & ~Q.noe1 & ~Q.gen51 & ~Q.truth_e1).sum()),
                       truth_no_e1_all=int((u & ~Q.truth_e1).sum()),
                       rows_noe1_frac=float(Q.n_rows_noe1[u].sum() / max(1, Q.n_rows[u].sum())), rows_per_q_median=float(Q.n_rows[u].median()))
    assert sum(r['now_train'] for r in res.values()) == sum(cnt.values()), ('今の学習の問いの数が p123 と合わない', res, cnt)
    return dict(by_layer=res, p123_train_cnt=cnt)


def main():
    os.makedirs(EV, exist_ok=True)
    rp = os.path.join(PR, 'p123/pred/ranks.pkl')
    ranks = pickle.load(open(rp, 'rb')) if os.path.exists(rp) else None
    assert ranks is not None, rp
    lanes = {l: lane_count(l, ranks) for l in LANES9 + ['j_c1np', 'j_c1x']}
    for l, v in lanes.items():
        log(l, json.dumps({k: v[k] for k in ('n_mol', 'truth_in_set', 'target_truth_no_e1', 'target_split', 'target_headroom_mol_eq', 'rows_noe1_frac') if k in v}, ensure_ascii=False))
    # 層ごとに束ねる (C2b = e180_400 + rest、C1 = mm2a)
    agg = {}
    for ly in ('C1', 'C2a', 'C2b', 'J-c1np', 'J-c1x'):
        L = [v for v in lanes.values() if v['layer'] == ly]
        n = sum(v['n_mol'] for v in L)
        agg[ly] = dict(n_mol=n, truth_in_set=sum(v['truth_in_set'] for v in L), target=sum(v['target_truth_no_e1'] for v in L),
                       target_not_in_db=sum(v['target_split']['not_in_db'] for v in L),
                       target_in_db_out60=sum(v['target_split']['in_db_outside_top60'] for v in L),
                       headroom_mol_eq=sum(v['target_headroom_mol_eq'] for v in L),
                       headroom_per_mol=sum(v['target_headroom_mol_eq'] for v in L) / n)
    w = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
    d3_ceiling = sum(w[k] * agg[k]['headroom_per_mol'] for k in w)
    h = h_count()
    out = dict(prop='PROP-128', stage='p128-g0 (起案の gate 0、止める線にしない)', note='上限 = 救う対象が全部 1 位になったときの天井 (見込みでない)。β″_abs = p123/pred/ranks.pkl の b2_abs 8 seed',
               lanes=lanes, by_layer=agg, d3_ceiling_target=d3_ceiling, h=h)
    json.dump(out, open(os.path.join(EV, 'g0.json'), 'w'), ensure_ascii=False, indent=1)
    log('by_layer', json.dumps(agg, ensure_ascii=False))
    log('D3 の天井 (救う対象だけ)', round(d3_ceiling, 4))
    log('H', json.dumps(h, ensure_ascii=False))


if __name__ == '__main__':
    main()
