"""PROP-140 段 0 G0-3 小さな C (.venv、CPU)。40k・single の z の 2 腕 (b40 = Q_up1 single @40k、ps = Q_ps single @40k、各 2 seed の平均) で
C の fz の列 (fz・fz_z・fz_gap・rank_fz、p140-rule の z_consumers_frozen) だけを作り直し、δ@up1 の形 (p134/fit.py: H で学ぶ 150 列の C、
木の数は p134-base の fit_rule のまま、守りなし) を 8 seed 学び直して D_EV1 の paired 差 (ps − b40) を読む。

  --stage tables : p140/feat117 (p117_feat --up1 --alt-z の共通の表と alt_<arm>/) を p117_score.load_lane に通し (fz_z・fz_gap・rank_fz の cap は
                   その式のまま)、p134/feat/<lane> の行 (A の集合、固定) に (molecule_id, key) で 4 列を写す → data/processed/p140/g03/feat_<arm>/<lane>.parquet
                   identity: 共通の表の今の z の列で同じことをすると p134/feat の 4 列と一致する (assert)
  --stage fit    : 腕ごとに 8 seed (p134/fit の SEEDS8) を H の base 全体で学び (木は固定)、EV1 の順位 → data/processed/p140/g03/<arm>_ranks.pkl
  --stage judge  : D_EV1 の paired 差 (ps − b40)、CI = hi_s (塊の bootstrap 2,000 の SE と seed の τ)。線 (p140-rule g03): hi_s の上端 < 0 で止める。
                   記述: 層ごと・遠い帯・正解の gl_rank ≤ 3 / > 3 (吸収の早見、M5)・b40 − δ@up1 (p134 の 80k の z の C) の橋
                   → experiments/evidence/p140-g03/g03.json、分子ごと data/processed/p140/g03/per_mol.parquet
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/g03.py --stage tables|fit|judge
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SRC = os.path.join(PR, 'p140/feat117')
OUT = os.path.join(PR, 'p140/g03')
EV = os.path.join(ROOT, 'experiments/evidence/p140-g03')
FEAT134 = os.path.join(PR, 'p134/feat')
LANES = ['h', 'h_c1', 'ev1']
ARMS = ['b40', 'ps']
COLS4 = ['fz', 'fz_z', 'fz_gap', 'rank_fz']
T0 = time.time()


def log(*a):
    print(f'[p140 g03 {time.time()-T0:.0f}s]', *a, flush=True)


def stage_tables():
    import p117_score as S
    te = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    S._LAY['ev1'] = S.lay_from_test(te)
    rep = {}

    def load(lane, d):
        def fpath(l_, ext):
            return os.path.join(d, f'{l_}.{ext}') if ext == 'parquet' else os.path.join(SRC, f'{l_}.{ext}')
        S.fpath = fpath
        T, _ = S.load_lane(lane)
        T['molecule_id'] = T.molecule_id.astype(str); T['key'] = T.key.astype(str)
        assert not T.duplicated(['molecule_id', 'key']).any(), (lane, d, '(molecule_id, key) が重複')
        return T[['molecule_id', 'key'] + COLS4]

    for lane in LANES:
        B = pd.read_parquet(os.path.join(FEAT134, f'{lane}.parquet'))
        B['molecule_id'] = B.molecule_id.astype(str); B['key'] = B.key.astype(str)
        assert not B.duplicated(['molecule_id', 'key']).any(), lane
        r = dict(rows=len(B), mols=int(B.molecule_id.nunique()))
        # identity: 今の z の列 (共通の表の fz・rank_fz) で p134/feat の 4 列を再現する
        T0_ = load(lane, SRC)
        J = B[['molecule_id', 'key'] + COLS4].merge(T0_, on=['molecule_id', 'key'], how='left', suffixes=('', '_n'), validate='one_to_one')
        miss = int(J.fz_n.isna().sum())
        assert miss == 0, (lane, 'p134/feat の行が共通の表に無い', miss)
        dif = {c: float(np.nanmax(np.abs(J[c].values.astype(np.float64) - J[c + '_n'].values.astype(np.float64)))) for c in COLS4}
        log(lane, 'identity', dif)
        assert all(v <= 1e-5 for v in dif.values()), (lane, 'identity 不成立', dif)
        r['identity_maxabs'] = dif
        for arm in ARMS:
            d = os.path.join(SRC, f'alt_{arm}')
            Ta = load(lane, d)
            Ja = B[['molecule_id', 'key']].merge(Ta, on=['molecule_id', 'key'], how='left', validate='one_to_one')
            assert Ja.fz.notna().all(), (lane, arm, '腕の表に行が無い')
            A = B.copy()
            for c in COLS4:
                A[c] = Ja[c].values.astype(B[c].dtype)
            assert (A.fz != B.fz).mean() > 0.5, (lane, arm, 'fz がほとんど替わらない (配線)')
            od = os.path.join(OUT, f'feat_{arm}'); os.makedirs(od, exist_ok=True)
            A.to_parquet(os.path.join(od, f'{lane}.parquet'), index=False)
            y = A.y.astype(bool)
            r[arm] = dict(corr_fz_vs_now=float(np.corrcoef(A.fz, B.fz)[0, 1]),
                          truth_rank_fz_median=float(A.rank_fz[y].median()), truth_rank_fz_median_now=float(B.rank_fz[y].median()))
            log(lane, arm, r[arm])
        rep[lane] = r
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'tables.json'), 'w'), indent=1, ensure_ascii=False)
    log('tables 済み')


def stage_fit():
    import fit as F
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-base/fit_rule.json')))
    feats, mv, n = R['features'], R['mono'], R['n_trees']
    for arm in ARMS:
        po = os.path.join(OUT, f'{arm}_ranks.pkl')
        if os.path.exists(po):
            log(arm, '済み'); continue
        d = os.path.join(OUT, f'feat_{arm}')
        X, base, cnt = F.h_table(d)
        assert cnt == R['train']['queries'], (arm, cnt, R['train']['queries'])
        T = X[base].reset_index(drop=True)
        E = pd.read_parquet(os.path.join(d, 'ev1.parquet')); E['molecule_id'] = E.molecule_id.astype(str)
        assert E.y.any() and all(c in E.columns for c in feats)
        rk = {}
        for sd in F.SEEDS8:
            bst = F.D.train(T, feats, mv, sd, n)
            assert bst.current_iteration() == n
            t = F.FT.ranks(E, bst.predict(E[feats]))
            rk.update({(sd, m): int(v) for m, v in t.items()})
            log(arm, 'seed', sd)
        pickle.dump(dict(rk=rk, seeds=F.SEEDS8, n_trees=n), open(po, 'wb'))


def stage_judge():
    import fit as F
    import p114_map as MP
    import p119_score as PS
    J = PS._J
    E = F.ev1_frame()
    seeds = F.SEEDS8
    per = {}
    for arm in ARMS:
        o = pickle.load(open(os.path.join(OUT, f'{arm}_ranks.pkl'), 'rb'))
        assert o['seeds'] == seeds
        per[arm] = np.array([F.FT.rr([o['rk'].get((sd, m), 0) for m in E.molecule_id]) for sd in seeds])
        E[arm] = per[arm].mean(0)
        assert (E[arm] > 0).any(), (arm, 'RR が全 0 (配線)')
    # δ@up1 (p134 の 80k の z の C、同じ 8 seed) の橋
    rk0 = pickle.load(open(os.path.join(PR, 'p134/fit/pred/ranks.pkl'), 'rb'))['rk']
    E['now'] = np.array([F.FT.rr([rk0.get((sd, 'ev1', m), 0) for m in E.molecule_id]) for sd in seeds]).mean(0)
    W, CE = F.W, F.CELLS_EV1

    def contrast(a, b, perA=None, perB=None):
        c = J.contrast_v119(E, a, b, CE, W, 2000, F.BSEED, MP.Boot)
        reps = {cc: J.boot_cell_v119(E.assign(_d=E[a] - E[b]), cc, '_d', CE, 2000, F.BSEED, MP.Boot)[0] for cc in W}
        tau = None
        if perA is not None:
            ds = np.array([sum(W[cc] * float((perA[i] - perB[i])[E.layer.values == cc].mean()) for cc in W) for i in range(len(seeds))])
            tau = float(ds.std(ddof=1) / np.sqrt(len(ds)))
        m = J.summ_v117(c['D3']['d'], J.d3_v119(reps, W), tau=tau)
        return dict(D_EV1=m, cells={cc: dict(n=c[cc]['n'], pt=c[cc]['d'], lo=c[cc]['lo'], hi=c[cc]['hi'], se=c[cc]['se']) for cc in W})
    main = contrast('ps', 'b40', per['ps'], per['b40'])
    stop = bool(main['D_EV1']['hi_s'] < 0)
    log('D_EV1 ps − b40', json.dumps(main, default=float), '止める' if stop else '止めない')
    out = dict(prop='PROP-140', id='p140-g03', line='hi_s の上端 < 0 で止める (p140-rule g03)', stop=stop,
               verdict=('止まる (はっきり負)' if stop else ('tie 以上' if main['D_EV1']['lo_s'] <= 0 else '正')), main=main,
               mrr={arm: {cc: float(E.loc[E.layer == cc, arm].mean()) for cc in W} for arm in ARMS + ['now']},
               bridge_b40_minus_now=contrast('b40', 'now'),
               design='δ@up1 の 150 列・単調・木の数 (p134-base fit_rule) のまま、fz・fz_z・fz_gap・rank_fz だけ腕の z。守りなし。8 seed = p134 SEEDS8')
    # 記述: 正解の gl_rank (吸収の早見)・遠い帯
    Fev = pd.read_parquet(os.path.join(FEAT134, 'ev1.parquet'), columns=['molecule_id', 'y', 'gl_rank']); Fev['molecule_id'] = Fev.molecule_id.astype(str)
    gr = Fev[Fev.y.astype(bool)].groupby('molecule_id').gl_rank.min()
    E['gl'] = E.molecule_id.map(gr)
    E['gl_cls'] = np.where(E.gl.isna(), 'na', np.where(E.gl <= 3, 'le3', 'gt3'))
    E['d'] = E.ps - E.b40
    out['by_gl'] = {f'{ly}|{g}': dict(n=int(len(x)), d=float(x.d.mean())) for (ly, g), x in E.groupby(['layer', 'gl_cls'])}
    try:
        fb = pd.read_parquet(os.path.join(PR, 'p140/g02/g02_arms_per_mol.parquet'))
        fb['molecule_id'] = fb.molecule_id.astype(str)
        E = E.merge(fb[['molecule_id', 'far', 'ps70', 'd_out']].drop_duplicates('molecule_id'), on='molecule_id', how='left', validate='one_to_one')
        out['by_band'] = {f'{ly}|far={b}': dict(n=int(len(x)), d=float(x.d.mean())) for (ly, b), x in E.groupby(['layer', 'far'])}
        x = E[(E.layer == 'C2a') & (E.far == True)]  # noqa: E712
        out['c2a_far_by_ps70'] = {str(k): dict(n=int(len(v)), d=float(v.d.mean())) for k, v in x.groupby('ps70')}
        out['corr_d_vs_g02_d_out'] = {ly: float(np.corrcoef(v.d, v.d_out)[0, 1]) for ly, v in E[E.d_out.notna()].groupby('layer')}
    except Exception as e:  # 記述だけ (線に使わない)
        out['by_band'] = f'未 ({e!r})'
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'g03.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    E.to_parquet(os.path.join(OUT, 'per_mol.parquet'), index=False)
    log('g03.json を書いた', out['verdict'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['tables', 'fit', 'judge'])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dict(tables=stage_tables, fit=stage_fit, judge=stage_judge)[a.stage]()
