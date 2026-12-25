"""PROP-111 段 3 (CPU、.venv): 入れ子の 5 fold で格子を選び、S4 (p111-rule) を読む。A は読まない (封印のまま)。
fold: B は兄弟の塊 (mm2b_layers の cluster) で、今の行は query (molecule_id、c1/c2/c3 は同じ fold) で、seed 111 の並べ替えから 5 つに分ける
      (B の draw 0・1 は同じ bidx → 同じ fold。B と今の行の正解の構造の重なりは 0 を assert)
格子: w ∈ {0, 0.15, 0.3, 0.6} × k ∈ {1, 2} × 今の c1 を外す {no, yes} (w = 0 は B を落とし k に依らない、計 14)
      w = B の行の総重み ÷ 今の行の総重み (学習に入る group 数で数える)。lambdarank の group の重み = 行の重みの平均なので、
      B の group の行に一定の重み c = w × n_cur_groups / n_B_groups を置く (今の行は 1)
各 (格子, fold): 他 4 fold の今の行 + B 行で学び (δ′ の params、seed 0-3 の 4 本の平均)、外の fold の B の draw 0 と今の行の c1・c2・c3 の group を点数づけ
      → data/processed/p111/tune/oof/<cfg>_f<f>.pkl (再開できる)
採点: B の draw 0 = A と同じ e1 (order_list: metric key の重複除去 60 本 + pool_v1 の知名度 μ0.15 → RR@60、p110_score.rr)。
      今の行 = group の窓の中で点の順に並べた最初の正例の順位の逆数 (60 位まで、重複除去と知名度なし = 学習の行の形のまま)
      Δ は同じ fold の w = 0・c1 を外さない腕 (base) との分子ごとの差。G = 0.2·ΔB + 0.8·Δc23
入れ子 (R3): 外の fold f ごとに、f 以外の 4 fold の OOF で G 最大の格子を選び (同点 = G の差 < 0.001 は w の小さい側 → k = 1 → c1 を外さない側)、
      f の OOF で ΔB・Δc23 を読む → ΔB_nest・G_nest。OOF は全 5 fold の学習で 1 回だけ作り使い回す (§4、内の選びは外の fold の行で学んだ模型の OOF を見る近似)
S4: ΔB_nest の 95% CI (B の塊単位 bootstrap 10,000) の上端 < +0.005 → 止める、または G_nest の 95% CI (B は塊・今の行は query の独立 bootstrap を
      同じ回で組む) の上端 < 0 → 止める。最後に全 5 fold の OOF で選んだ格子を段 4 の設定にする
出力: experiments/evidence/p111-tune/tune.json (集計)、data/processed/p111/tune/{folds,per_b,per_cur}.parquet (git 外)
usage: CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv/bin/python scripts/p111_tune.py --stage all [--jobs 4]
"""
import argparse, json, multiprocessing as mp, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402

P111 = SC.P111
SMOKE = os.environ.get('P111_SMOKE') == '1'   # 3 round で全経路を通す (出力は tune_smoke/、evidence は書かない)
TD = os.path.join(P111, 'tune_smoke' if SMOKE else 'tune'); OOF = os.path.join(TD, 'oof')
EV = os.path.join(ROOT, 'experiments/evidence/p111-tune' + ('_smoke' if SMOKE else ''))
SEEDS = (0, 1, 2, 3); NFOLD = 5; FSEED = 111
WS = (0.15, 0.3, 0.6)


def grid():
    g = [dict(name='w0_c1no', w=0.0, k=0, drop=False), dict(name='w0_c1yes', w=0.0, k=0, drop=True)]
    for w in WS:
        for k in (1, 2):
            for drop in (False, True):
                g.append(dict(name=f'w{w}_k{k}_c1{"yes" if drop else "no"}', w=w, k=k, drop=drop))
    return g


BASE = 'w0_c1no'
G_ = {}   # fork で worker に渡す大きな配列


def load():
    feats, params, rounds = TR.rk_meta()
    X, y, g, keys = TR.cur_rows(feats)
    gs = TR.gsizes(g); st = np.r_[0, np.cumsum(gs)]
    lay = pd.read_parquet(os.path.join(P111, 'mm2b_layers.parquet')).set_index('bidx')
    rng = np.random.default_rng(FSEED)
    cl = np.array(sorted(lay.cluster.unique())); cf = dict(zip(cl[rng.permutation(len(cl))], np.arange(len(cl)) % NFOLD))
    mids = np.array(sorted({k[0] for k in keys})); mf = dict(zip(mids[rng.permutation(len(mids))], np.arange(len(mids)) % NFOLD))
    B = {}
    for dr in (0, 1):
        rec = pickle.load(open(os.path.join(TR.ROWS, f'mm2b_k{dr}.pkl'), 'rb'))
        assert rec['feats'] == feats
        items = []
        for m, r in sorted(rec['rec'].items()):
            if r['M'] is None:
                continue
            b = int(m.split('_')[1]); items.append((m, r['M'], r['y'].astype(np.float32), cf[lay.loc[b, 'cluster']], b))
        B[dr] = items
    # 漏れ: B と今の行の正解の構造の重なり 0
    import p103_s2_p2rk as P2K
    Q = pd.read_parquet(P2K.QV1); qk = {k for ks in Q[Q['drop'] == ''].truth_keys for k in ks}
    assert not (set(lay.key) & qk), '[p111 tune] B と今の行の正解の構造が重なる'
    G_.update(feats=feats, params=params, rounds=3 if SMOKE else rounds, X=X, y=y.astype(np.float32), st=st, keys=keys,
              gfold=np.array([mf[k[0]] for k in keys]), gcls=np.array([k[1] for k in keys]), B=B, lay=lay, cf=cf, mf=mf)
    return G_


def job(args):
    cfg, f, nth = args
    out = os.path.join(OOF, f'{cfg["name"]}_f{f}.pkl')
    if os.path.exists(out):
        return out, 0.0
    import lightgbm as lgb
    t0 = time.time()
    X, y, st, gfold, gcls = G_['X'], G_['y'], G_['st'], G_['gfold'], G_['gcls']
    tr = (gfold != f) & ~((gcls == 'c1') & cfg['drop'])
    gi = np.flatnonzero(tr)
    rows = np.concatenate([np.arange(st[i], st[i + 1]) for i in gi])
    Xs, ys, gss = [X[rows]], [y[rows]], [np.diff(st)[gi]]
    ws = [np.ones(len(rows), np.float32)]
    nB = 0
    if cfg['w'] > 0:
        bi = [it for dr in range(cfg['k']) for it in G_['B'][dr] if it[3] != f]
        nB = len(bi)
        c = cfg['w'] * len(gi) / nB
        Xs += [it[1] for it in bi]; ys += [it[2] for it in bi]; gss.append(np.array([len(it[2]) for it in bi]))
        ws += [np.full(len(it[2]), c, np.float32) for it in bi]
    Xt = np.ascontiguousarray(np.concatenate(Xs)); yt = np.concatenate(ys); gt = np.concatenate(gss)
    wt = np.concatenate(ws) if cfg['w'] > 0 else None
    bs = []
    for s in SEEDS:
        p = dict(G_['params'], num_threads=nth, seed=s, bagging_seed=s, feature_fraction_seed=s)
        ds = lgb.Dataset(Xt, label=yt, group=gt, weight=wt, feature_name=G_['feats'], free_raw_data=False)
        bs.append(lgb.train(p, ds, num_boost_round=G_['rounds']))
    pr = lambda M: np.mean([b.predict(M, num_threads=nth) for b in bs], 0)
    sb = {it[0]: pr(it[1]) for it in G_['B'][0] if it[3] == f}
    te = np.flatnonzero(gfold == f)
    Xe = X[np.concatenate([np.arange(st[i], st[i + 1]) for i in te])]
    se = pr(Xe); cut = np.cumsum([st[i + 1] - st[i] for i in te])[:-1]
    sc = dict(zip(te.tolist(), np.split(se, cut)))
    meta = dict(cfg=cfg, fold=f, n_cur_groups=len(gi), n_B_groups=nB, n_rows=len(yt), secs=round(time.time() - t0))
    tmp = out + '.tmp'
    pickle.dump(dict(B=sb, cur=sc, meta=meta), open(tmp, 'wb'), protocol=4); os.replace(tmp, out)
    print('[p111 tune job]', json.dumps(meta, ensure_ascii=False), flush=True)
    return out, meta['secs']


def stage_train(njobs):
    os.makedirs(OOF, exist_ok=True)
    load()
    nth = max(1, int(os.environ.get('CASMI_MAX_WORKERS', '32')) // njobs)
    todo = [(c, f, nth) for c in grid() for f in range(NFOLD)]
    print(f'[p111 tune] jobs {len(todo)} × seeds {len(SEEDS)}、並列 {njobs} × threads {nth}', flush=True)
    ctx = mp.get_context('fork')
    with ctx.Pool(njobs) as P:
        for out, secs in P.imap_unordered(job, todo):
            pass
    miss = [f'{c["name"]}_f{f}' for c, f, _ in todo if not os.path.exists(os.path.join(OOF, f'{c["name"]}_f{f}.pkl'))]
    assert not miss, miss


def rr_group(s, y, n=60):
    o = np.argsort(-s, kind='stable'); pos = np.flatnonzero(y[o] > 0)
    return 1.0 / (pos[0] + 1) if len(pos) and pos[0] < n else 0.0


def boot_samples(d, cl, n=10000, seed=111):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    u, inv = np.unique(np.asarray(cl), return_inverse=True)
    s = np.bincount(inv, weights=d); c = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(u), (n, len(u)))
    return s[idx].sum(1) / c[idx].sum(1)


def ci(b):
    return [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def stage_score():
    G = load() if not G_ else G_
    mk = SC.mk_factory(); pop = SC.pop_v1()
    d0 = SC.feats111('mm2b_k0')
    truth = pd.read_parquet(os.path.join(P111, 'panels/mm2b_k0/truth.parquet')); tk = dict(zip(truth.molecule_id.astype(str), truth.key))
    lay = G['lay']; y, st = G['y'], G['st']
    cfgs = grid(); names = [c['name'] for c in cfgs]
    Bm = [it for it in G['B'][0]]
    pb = pd.DataFrame(dict(molecule_id=[it[0] for it in Bm], fold=[it[3] for it in Bm], bidx=[it[4] for it in Bm]))
    pb['cluster'] = lay.loc[pb.bidx, 'cluster'].values; pb['elem'] = lay.loc[pb.bidx, 'elem'].values
    pc = pd.DataFrame(dict(gi=np.arange(len(G['keys'])), mid=[k[0] for k in G['keys']], cls=G['gcls'], fold=G['gfold']))
    meta = {}; nconst = 0
    for c in cfgs:
        rb, rc = {}, {}
        for f in range(NFOLD):
            o = pickle.load(open(os.path.join(OOF, f'{c["name"]}_f{f}.pkl'), 'rb'))
            meta[f'{c["name"]}_f{f}'] = o['meta']
            for m, s in o['B'].items():
                r = d0['mol'][m]
                assert len(s) == len(r['smiles']), m
                nconst += int(len(s) > 1 and np.std(s) == 0)
                idx, _, _ = SC.order_list(s, r, pop)
                rb[m] = SC.rr([r['smiles'][i] for i in idx], tk[m], mk, 60)
            for gi, s in o['cur'].items():
                rc[gi] = rr_group(s, y[st[gi]:st[gi + 1]])
        assert len(rb) == len(pb) and len(rc) == len(pc), (c['name'], len(rb), len(rc))
        pb[c['name']] = pb.molecule_id.map(rb); pc[c['name']] = pc.gi.map(rc)
    assert nconst < 0.01 * len(pb) * len(cfgs), ('[p111 tune] 点が一定の分子が多い (配線)', nconst)
    c23 = pc.cls.isin(['c2', 'c3'])
    for n in names:
        pb[f'd_{n}'] = pb[n] - pb[BASE]; pc[f'd_{n}'] = pc[n] - pc[BASE]

    def g_on(folds, n):
        b = pb[pb.fold.isin(folds)]; c = pc[c23 & pc.fold.isin(folds)]
        dB = float(b[f'd_{n}'].mean()); dC = float(c[f'd_{n}'].mean())
        return 0.2 * dB + 0.8 * dC, dB, dC

    def select(folds):
        sc = {n: g_on(folds, n)[0] for n in names}
        best = max(sc.values())
        cand = [c for c in cfgs if sc[c['name']] >= best - 0.001]
        cand.sort(key=lambda c: (c['w'], c['k'] if c['w'] > 0 else 0, c['drop']))
        return cand[0]['name'], sc

    nest = []
    pb['d_nest'] = np.nan; pc['d_nest'] = np.nan
    for f in range(NFOLD):
        sel, sc = select([x for x in range(NFOLD) if x != f])
        pb.loc[pb.fold == f, 'd_nest'] = pb.loc[pb.fold == f, f'd_{sel}']
        pc.loc[pc.fold == f, 'd_nest'] = pc.loc[pc.fold == f, f'd_{sel}']
        G_f, dB_f, dC_f = g_on([f], sel)
        nest.append(dict(outer=f, selected=sel, G_inner=round(sc[sel], 5), G_inner_top3=sorted(((round(v, 5), k) for k, v in sc.items()), reverse=True)[:3],
                         dB_outer=round(dB_f, 4), dC23_outer=round(dC_f, 4)))
    bB = boot_samples(pb.d_nest.values, pb.cluster.values)
    cc = pc[c23]; bC = boot_samples(cc.d_nest.values, cc.mid.values, seed=112)
    bG = 0.2 * bB + 0.8 * bC
    dBn, dCn = float(pb.d_nest.mean()), float(cc.d_nest.mean()); Gn = 0.2 * dBn + 0.8 * dCn
    ciB, ciG = ci(bB), ci(bG)
    s4 = dict(dB_nest=round(dBn, 4), dB_nest_ci=ciB, dC23_nest=round(dCn, 4), dC23_nest_ci=ci(bC), G_nest=round(Gn, 5), G_nest_ci=ciG,
              stop_dB=bool(ciB[1] < 0.005), stop_G=bool(ciG[1] < 0.0), line_dB=0.005, line_G=0.0)
    s4['stop'] = s4['stop_dB'] or s4['stop_G']
    # 記述: 格子ごとの全 5 fold の OOF (選びの楽観を含む)
    table = {}
    for n in names:
        row = dict(dB=round(float(pb[f'd_{n}'].mean()), 4), dB_ci=ci(boot_samples(pb[f'd_{n}'].values, pb.cluster.values)),
                   rrB=round(float(pb[n].mean()), 4))
        for cl_ in ('c1', 'c2', 'c3'):
            x = pc[pc.cls == cl_]; row[f'd_{cl_}'] = round(float(x[f'd_{n}'].mean()), 4); row[f'rr_{cl_}'] = round(float(x[n].mean()), 4)
        row['dC23'] = round(float(pc[c23][f'd_{n}'].mean()), 4)
        row['dC23_ci'] = ci(boot_samples(pc[c23][f'd_{n}'].values, pc[c23].mid.values, seed=112))
        row['G'] = round(0.2 * row['dB'] + 0.8 * float(pc[c23][f'd_{n}'].mean()), 5)
        row['dB_CHNO'] = round(float(pb[pb.elem == 'CHNO'][f'd_{n}'].mean()), 4)
        table[n] = row
    final, scf = select(list(range(NFOLD)))
    # S1b の仮定の検査: 得 (Δ > 0) のうち δ′ の窓の fz の 1 位が正解の分子から来る割合 (最終の格子と w の最大の格子)
    rec0 = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))['rec']
    pb['fz_ok'] = pb.molecule_id.map({m: r['fz_top1_ok'] for m, r in rec0.items()})
    share = {}
    for n in {final, 'w0.6_k2_c1no', 'w0.3_k1_c1no'}:
        if n == BASE:
            continue
        dpos = pb[f'd_{n}'].clip(lower=0); dneg = pb[f'd_{n}'].clip(upper=0)
        share[n] = dict(gain_from_fz_ok=round(float(dpos[pb.fz_ok].sum() / max(dpos.sum(), 1e-12)), 3),
                        loss_from_fz_ok=round(float(dneg[pb.fz_ok].sum() / min(dneg.sum(), -1e-12)), 3),
                        n_up=int((pb[f'd_{n}'] > 1e-12).sum()), n_down=int((pb[f'd_{n}'] < -1e-12).sum()))
    res = dict(rule='p111-rule S4 (CI の上端で読む): ΔB_nest の上端 < +0.005 または G_nest の上端 < 0 → 止める', A_read=False,
               n_B=len(pb), n_B_clusters=int(pb.cluster.nunique()), n_cur_groups=len(pc), n_c23_groups=int(c23.sum()), n_c23_query=int(pc[c23].mid.nunique()),
               folds_B=pb.fold.value_counts().sort_index().tolist(), folds_cur=pc.fold.value_counts().sort_index().tolist(),
               S4=s4, nest=nest, final_selected=final, final_G=round(scf[final], 5), table=table, s1b_assumption_share=share,
               base_oof=dict(rrB=table[BASE]['rrB'], rr_c1=table[BASE]['rr_c1'], rr_c2=table[BASE]['rr_c2'], rr_c3=table[BASE]['rr_c3'],
                             note='w = 0 の OOF (4/5 の今の行で学ぶ)。δ′ の ranker の B の e1 は 0.8147 (s1b.json、全行で学ぶ・B は学習外)'),
               train_secs=sum(v['secs'] for v in meta.values()), jobs=len(meta))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'tune.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pb.to_parquet(os.path.join(TD, 'per_b.parquet')); pc.drop(columns=[]).to_parquet(os.path.join(TD, 'per_cur.parquet'))
    print('[p111 tune S4]', json.dumps(dict(S4=s4, nest=nest, final=final), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    if a.stage in ('train', 'all'):
        stage_train(a.jobs)
    if a.stage in ('score', 'all'):
        stage_score()
