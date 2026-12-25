"""PROP-123 考察の検証 (.venv、CPU、学習は seed 7 の 2 腕だけ、判定に使わない・行 3 は読み替えない)。
p123-s1 の保存物 (data/processed/p123/pred/ranks.pkl・per_mol.parquet) と特徴の表から:
  (1) 量 × 1 分子あたり: MM2-A の C1・J-c1np・J-c1x を「正解が lib の 1 位か (lib1)」× 帯 (MM2-A は lib の最大、J は正解の e1_raw) に分け、
      C_rel − β″_abs (相対化だけの効き) と C_rel − 基準 (v5 / v5_J−) の分子あたりの差と合計 (分子相当) を出す (8 seed 平均の RR)
  (2) 決定の対: seed 7 で C_rel・β″_abs を学び直し (木の数は p123-rule/trees.json)、正解が lib の 1 位なのに腕の 1 位が正解でない分子で、
      腕の 1 位の候補が何の 1 位か (e1_rank・A_a_rank・rank_fz・lib_rank) を数える
  (3) panel の性質: 正解が lib の 1 位の割合・lib の最大の分位・正解の e1_raw < 1 の割合 (J-c1x の感度が弱い理由の照らし)
  (4) 考察レビュー 1 巡の検証 (review1): 決定の対を seed 7・17・27 で (J は決定的なマスにも限る)・J-c1x を J-c1np の構成で重みづけ直した差・
      正解の e1 が欠けの分子の数・lib の 1 位でない分子で正解が A の集合に居る割合
→ experiments/evidence/p123-an/an.json (分子ごとの表は書かない)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p123_an.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
import p123_fit as P  # noqa: E402
import p119_score as PS  # noqa: E402

OUT = os.path.join(ROOT, 'experiments/evidence/p123-an')
ARMS2 = ('c_rel', 'b2_abs')
MM = ['mm2a_0', 'mm2a_1', 'mm2a_2']


def log(*a):
    print('[p123 an]', *a, flush=True)


def top1(F, score):
    """分子ごとの 1 位の行 (FT.ranks と同じ規則: 点の降順・同点は A_a の順位・metric key の重複除去)"""
    D = F.assign(_s=score, _k=F.mkey.fillna('#' + F.key))
    D = D.sort_values(['molecule_id', '_s', 'A_a_rank'], ascending=[True, False, True], kind='stable')
    D = D.drop_duplicates(['molecule_id', '_k'], keep='first')
    return D.groupby('molecule_id', sort=False).head(1).set_index('molecule_id')


def mol_table(F):
    """分子ごと: lib の最大・正解の lib_rank (集合の正解の行の最小)・正解の e1_raw"""
    F = F.assign(molecule_id=F.molecule_id.astype(str))
    mids = F.molecule_id.unique()
    lm = F.groupby('molecule_id').lib.max()
    tr = F[F.y].groupby('molecule_id').agg(t_lib_rank=('lib_rank', 'min'), t_lib=('lib', 'max'), t_e1=('e1_raw', 'max'))
    M = pd.DataFrame(index=pd.Index(mids, name='molecule_id'))
    M['lmax'] = lm.reindex(mids).values
    M = M.join(tr)
    M['lib1'] = (M.t_lib_rank == 1) & (M.t_lib > 0)
    M['e1band'] = np.where(M.t_e1.fillna(-np.inf) < 1, 'lt1', 'ge1')
    return M


def decomp(M, cols, groups):
    """群ごとの n・分子あたりの差・合計 (分子相当)。cols = {名前: 差の列}"""
    out = {}
    for g, sub in M.groupby(groups, observed=True):
        k = '|'.join(str(x) for x in (g if isinstance(g, tuple) else (g,)))
        out[k] = dict(n=int(len(sub)), **{f'{c}_per': round(float(sub[v].mean()), 4) for c, v in cols.items()},
                      **{f'{c}_sum': round(float(sub[v].sum()), 2) for c, v in cols.items()})
    return out


def decisive(F, M, preds, gcol):
    """正解が lib の 1 位の分子で、腕の 1 位が正解でないとき、その 1 位の候補の各経路の順位 (seed 7)"""
    res = {}
    for a, sc in preds.items():
        T1 = top1(F, sc).reindex(M.index)
        miss = M.lib1 & ~T1.y.astype(bool)
        X = T1[miss]
        res[a] = dict(n_lib1=int(M.lib1.sum()), n_lib1_lost=int(miss.sum()),
                      top_is_e1_1=int((X.e1_rank == 1).sum()), top_is_A_1=int((X.A_a_rank == 1).sum()),
                      top_is_fz_1=int((X.rank_fz == 1).sum()), top_lib_rank_med=float(X.lib_rank.median()) if len(X) else None,
                      top_has_lib=int((X.lib > 0).sum()),
                      lost_by_band=M[miss].groupby(gcol, observed=True).size().astype(int).to_dict())
    a, b = list(preds)
    T1a, T1b = top1(F, preds[a]).reindex(M.index), top1(F, preds[b]).reindex(M.index)
    res['lib1_only_lost_by'] = {a: int((M.lib1 & ~T1a.y.astype(bool) & T1b.y.astype(bool)).sum()),
                                b: int((M.lib1 & ~T1b.y.astype(bool) & T1a.y.astype(bool)).sum())}
    res['nonlib1_only_won_by'] = {a: int((~M.lib1 & T1a.y.astype(bool) & ~T1b.y.astype(bool)).sum()),
                                  b: int((~M.lib1 & T1b.y.astype(bool) & ~T1a.y.astype(bool)).sum())}
    return res


CELL = ('True', 'lmax<0.8', 'lt1')


def jmol(F, V, rk, l):
    M = mol_table(F)
    ids = M.index.values
    M['ref'] = V[l].reindex(ids).values
    for a in ARMS2:
        M[a] = np.array([FT.rr([rk[(a, sd)].get((l, m), 0) for m in ids]) for sd in P.SEEDS8]).mean(0)
    M['lhi'] = np.where(M.lmax.fillna(0) >= 0.8, 'lmax>=0.8', 'lmax<0.8')
    M['in_set'] = F.groupby('molecule_id').y.any().reindex(ids).values
    M['e1_nan'] = M.t_e1.isna() & M.in_set
    M['cell'] = list(zip(M.lib1.astype(str), M.lhi, M.e1band))
    return M


def review1(FL, V, rk, T, TR_):
    """考察レビュー 1 巡の検証 (B1・B2・R3・m1)"""
    R = {}
    JM = {l: jmol(FL[l], V, rk, l) for l in ('j_c1np', 'j_c1x')}
    # B2: J-c1x のマスの値を J-c1np の構成で重みづけ直す (マス = lib1 × lib の最大 0.8 × e1 の帯)
    comp = JM['j_c1np'].cell.value_counts(normalize=True)
    rw = {}
    for a in ARMS2:
        per = {l: JM[l].assign(d=JM[l][a] - JM[l].ref).groupby('cell').d.mean() for l in JM}
        rw[a] = dict(j_c1x_actual=round(float((JM['j_c1x'][a] - JM['j_c1x'].ref).mean()), 4),
                     j_c1x_reweighted_to_j_c1np=round(float(sum(comp[c] * per['j_c1x'].get(c, np.nan) for c in comp.index)), 4),
                     j_c1np_actual=round(float((JM['j_c1np'][a] - JM['j_c1np'].ref).mean()), 4))
    R['reweight'] = rw
    # m1: 正解の e1 が欠け (集合に居るが e1 の点が無い) の分子、正解が集合の外
    R['e1_missing'] = {l: dict(lt1=int((M.e1band == 'lt1').sum()), lt1_e1_nan=int((M.e1band.eq('lt1') & M.e1_nan).sum()),
                               not_in_set=int((~M.in_set).sum())) for l, M in JM.items()}
    # B2 (b): lib の 1 位でない分子で正解が A の集合に居る割合と MRR
    R['nonlib1'] = {l: dict(n=int((~M.lib1).sum()), in_set=round(float(M.in_set[~M.lib1].mean()), 3),
                            ref_mrr=round(float(M.ref[~M.lib1].mean()), 4), c_rel_mrr=round(float(M.c_rel[~M.lib1].mean()), 4),
                            c_rel_mrr_in_set=round(float(M.c_rel[~M.lib1 & M.in_set].mean()), 4),
                            ref_mrr_in_set=round(float(M.ref[~M.lib1 & M.in_set].mean()), 4)) for l, M in JM.items()}
    # R3: 決定の対を 3 seed で、J は決定的なマスにも限る。MM2-A は帯ごと
    R['decisive_3seed'] = {}
    for sd in (7, 17, 27):
        bst = {a: P.train(T, P.ARMS[a]['feats'], sd, TR_['arms'][a]['n_trees']) for a in ARMS2}
        rec = {}
        for l, M in JM.items():
            F = FL[l]
            for a in ARMS2:
                r = FT.ranks(F, bst[a].predict(F[P.ARMS[a]['feats']]))
                assert all(int(r.get(m, 0)) == int(rk[(a, sd)].get((l, m), 0)) for m in M.index), (l, a, sd, 'identity')
            for scope, mk in (('all', np.ones(len(M), bool)), ('cell', np.array([c == CELL for c in M.cell]))):
                Mk = M[mk]
                Fk = F[F.molecule_id.isin(Mk.index)].reset_index(drop=True)
                preds = {a: bst[a].predict(Fk[P.ARMS[a]['feats']]) for a in ARMS2}
                d = decisive(Fk, Mk, preds, 'e1band')
                rec[f'{l}:{scope}'] = {a: {k: d[a][k] for k in ('n_lib1', 'n_lib1_lost', 'top_is_e1_1', 'top_is_A_1', 'top_is_fz_1')} for a in ARMS2}
        R['decisive_3seed'][sd] = rec
        log('review1 seed', sd)
    return R


def main():
    R = P.load_rules()
    TR_ = json.load(open(os.path.join(P.EVR, 'trees.json')))
    X, base, cnt = P.h_table()
    assert cnt == R['train']['queries']['counts']
    T = X[base].reset_index(drop=True)
    rk = pickle.load(open(os.path.join(P.PRED, 'ranks.pkl'), 'rb'))
    S1 = pd.read_parquet(os.path.join(P.PRED, 'per_mol.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    V = P.v5j_load()
    assert V is not None
    # 特徴の表 (stage_run と同じ: 9 lane の MM2-A は A′ の A の列)
    RAW = {}
    for l in MM:
        F = pd.read_parquet(os.path.join(P.FEAT120, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        RAW[l], _ = P.aprime_swap(F, l)
    RAW['j_c1np'] = pd.read_parquet(P.JC1NP); RAW['j_c1x'] = pd.read_parquet(P.JC1X)
    FL = {}
    for l, F in RAW.items():
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any(), l
        FL[l] = P.rel(F, 'molecule_id')
    # seed 7 で 2 腕を学び直す (決定の対の記述)
    bst = {a: P.train(T, P.ARMS[a]['feats'], 7, TR_['arms'][a]['n_trees']) for a in ARMS2}
    # identity: seed 7 の順位が ranks.pkl と全分子一致
    ident = {}
    for a in ARMS2:
        mis = 0
        for l, F in FL.items():
            r = FT.ranks(F, bst[a].predict(F[P.ARMS[a]['feats']]))
            for m in F.molecule_id.unique():
                mis += int(int(r.get(m, 0)) != int(rk[(a, 7)].get((l, m), 0)))
        ident[a] = mis
    assert all(v == 0 for v in ident.values()), ('seed 7 の再学習が ranks.pkl と違う', ident)
    out = dict(prop='PROP-123', stage='p123-an (考察の検証、判定に使わない)', identity_seed7_mismatch=ident, panels={})

    def rr8(a, l, mids):
        return np.array([FT.rr([rk[(a, sd)].get((l, m), 0) for m in mids]) for sd in P.SEEDS8]).mean(0)

    # ---- MM2-A の C1 (層の割り当ては per_mol の C1 の cell)
    mk = PS.cell_mask(S1, 'C1')
    C = S1[mk & S1.lane.isin(MM)]
    Ms = []
    for l in MM:
        F = FL[l]; M = mol_table(F)
        ids = C[C.lane == l].molecule_id.values
        M = M.reindex(ids); M['lane'] = l
        M['ref'] = C[C.lane == l].set_index('molecule_id').base.reindex(ids).values
        for a in ARMS2:
            M[a] = rr8(a, l, ids)
        Ms.append(M)
    M = pd.concat(Ms)
    M['band'] = pd.cut(M.lmax.fillna(0), P.BINS, labels=P.LBL)
    M['d_rel'] = M.c_rel - M.b2_abs; M['d_c'] = M.c_rel - M.ref; M['d_b'] = M.b2_abs - M.ref
    cols = dict(crel_vs_abs='d_rel', crel_vs_ref='d_c', abs_vs_ref='d_b')
    dec = {}
    for l in MM:
        F = FL[l]
        ML = M[M.lane == l]
        Fl = F[F.molecule_id.isin(ML.index)]
        preds = {a: bst[a].predict(Fl[P.ARMS[a]['feats']]) for a in ARMS2}
        dec[l] = decisive(Fl.reset_index(drop=True), ML, preds, 'band')
    dsum = {}
    for a in ARMS2:
        dsum[a] = {k: sum(dec[l][a][k] for l in MM) for k in ('n_lib1', 'n_lib1_lost', 'top_is_e1_1', 'top_is_A_1', 'top_is_fz_1', 'top_has_lib')}
    dsum['lib1_only_lost_by'] = {a: sum(dec[l]['lib1_only_lost_by'][a] for l in MM) for a in ARMS2}
    dsum['nonlib1_only_won_by'] = {a: sum(dec[l]['nonlib1_only_won_by'][a] for l in MM) for a in ARMS2}
    dsum['lost_by_band'] = {a: pd.DataFrame([dec[l][a]['lost_by_band'] for l in MM]).sum().astype(int).to_dict() for a in ARMS2}
    out['panels']['mm2a_c1'] = dict(
        n=int(len(M)), f_lib1=round(float(M.lib1.mean()), 3), lmax_q=[round(float(x), 3) for x in np.nanpercentile(M.lmax, [25, 50, 75])],
        f_e1_lt1=round(float((M.e1band == 'lt1').mean()), 3),
        mean=dict(crel_vs_abs=round(float(M.d_rel.mean()), 4), crel_vs_ref=round(float(M.d_c.mean()), 4)),
        by_lib1=decomp(M, cols, ['lib1']), by_lib1_band=decomp(M, cols, ['lib1', 'band']),
        lib1_rate_by_band={str(b): dict(n=int(len(g)), lib1=round(float(g.lib1.mean()), 3)) for b, g in M.groupby('band', observed=True)},
        decisive_seed7=dsum)
    # ---- J の 2 lane
    for l in ('j_c1np', 'j_c1x'):
        F = FL[l]
        M = mol_table(F)
        ids = M.index.values
        M['ref'] = V[l].reindex(ids).values
        assert M.ref.notna().all(), l
        for a in ARMS2:
            M[a] = rr8(a, l, ids)
        M['d_rel'] = M.c_rel - M.b2_abs; M['d_c'] = M.c_rel - M.ref; M['d_b'] = M.b2_abs - M.ref
        M['lhi'] = np.where(M.lmax.fillna(0) >= 0.8, 'lmax>=0.8', 'lmax<0.8')
        preds = {a: bst[a].predict(F[P.ARMS[a]['feats']]) for a in ARMS2}
        out['panels'][l] = dict(
            n=int(len(M)), f_lib1=round(float(M.lib1.mean()), 3), lmax_q=[round(float(x), 3) for x in np.nanpercentile(M.lmax, [25, 50, 75])],
            f_e1_lt1=round(float((M.e1band == 'lt1').mean()), 3), ref_mrr=round(float(M.ref.mean()), 4),
            ref_mrr_lib1=round(float(M.ref[M.lib1].mean()), 4), ref_mrr_nonlib1=round(float(M.ref[~M.lib1].mean()), 4),
            f_lib1_by_e1=M.groupby('e1band').lib1.mean().round(3).to_dict(),
            mean=dict(crel_vs_abs=round(float(M.d_rel.mean()), 4), crel_vs_ref=round(float(M.d_c.mean()), 4)),
            by_lib1=decomp(M, cols, ['lib1']), by_lib1_e1=decomp(M, cols, ['lib1', 'e1band']),
            by_lmax_e1=decomp(M, cols, ['lhi', 'e1band']), by_lib1_lmax_e1=decomp(M, cols, ['lib1', 'lhi', 'e1band']),
            mrr=dict(c_rel_lib1=round(float(M.c_rel[M.lib1].mean()), 4), c_rel_nonlib1=round(float(M.c_rel[~M.lib1].mean()), 4)),
            decisive_seed7=decisive(F, M, preds, 'e1band'))
    out['review1'] = review1(FL, V, rk, T, TR_)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, 'an.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('an.json を書いた', json.dumps({k: dict(f_lib1=v['f_lib1'], mean=v['mean']) for k, v in out['panels'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
