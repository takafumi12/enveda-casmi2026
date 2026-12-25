"""PROP-134 ① 監査と台帳 (e): engine 1 (ranker 9c′) の点を学習内の組と学習外の組で比べる (.venv、CPU、読むだけ。学習・GPU なし)。

入力 (どれも既存の保存物。読めない・0 件は assert で落とす):
  学習内 (9c′ の ranker の学習の問い = H・J-e180・MM2-B。点はどれも OOF):
    H_e1h   data/processed/p123/e1h/e1h.pkl (9c′ の学習だけの経路を H の兄弟の塊 5 割りで学び直した OOF、窓 = 本番と同じ order_list、
            PROP-120 段 0b の作りで h_c1 を h_c1″ (写しを除いた C1、PROP-122・123) に替えた版 = p123_fit.E1H。δ の H の表
            p128/feat/h*.parquet の e1_raw・e1_rank はこれ)。use の問いだけ、層 = 問いの表の C1/C2a/C2b
    H_112 / J-e180 / MM2-B   data/processed/p112/oof/w0.15_k1_c1no_f{0..4}.pkl (9c′ の設定の 5 fold の OOF、p112_oof.py。fold は分子単位で
            兄弟は割れない)。H・J-e180 = 学習の行の群 (c1/c2/c3、窓 = 学習の行のまま、知名度なし・重複除去なし → 1 位 = raw の最大)、
            MM2-B = draw 0 の capture (p111/e1/dprime/mm2b_k0) に order_list (知名度つき、本番と同じ窓)
  学習外:
    9 lane  data/processed/p120/e1lane/<lane>.pkl (capture の M に 9c′ → order_list の上位 60、p120_feat.e1_lane) と
            panel の truth.parquet の SMILES の metric key (MM2-A 3・MB32・E180 400・E180 の残り 3・jnp_c1)
    J-c1np  data/processed/p122/e1j/e1j.pkl、J-c1x data/processed/p123/e1jx/e1j.pkl (e1_J− = 9c′ の経路から J-e180 と J の構造を抜いて学び直した
            ranker の点。9c′ そのものではない)
  δ の点 (守りの監査): 8 本の δ の重み data/processed/p128/c0/models/delta_s*.txt (まとめた C = 確率・raw の 8 seed の平均) を
            p128/feat/<lane>.parquet (9 lane・j_c1np・j_c1x) に当てる。H は p128/fit/oof.pkl の δ の 8 seed の OOF (base の問い)。
            守り = c127.guard (θ = p128-s1 の採用値 1.9543…、格子 = p128-rule の H の OOF の分位)
  測れない組: J-alt・J-e180 の lane 版・J-np(c2) (p130/feat の表は e1 の窓の点が全欠け = p120_feat.NOE1)・HOLDX (特徴がまだ無い、GPU が要る)
一致の判定: 窓の候補と正解は casmi.metric の metric_key (cache は p120/mkey.pkl を読むだけ、足りない分は手元で計算し
            data/processed/p134/audit_c/mkey.pkl に保存)、または保存物の既存の正解の旗 (y)。
出力: experiments/evidence/p134-audit/c_engine1.json (集計だけ)、experiments/evidence/p134-audit/c_calib.png (帯ごとの 1 位の正解率)、
      git 外の作業物 data/processed/p134/audit_c/{mkey.pkl,oof112_records.parquet} (再実行を速くするだけ)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/audit_c.py [--plot-only]
"""
import json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); SCR = os.path.dirname(HERE); ROOT = os.path.dirname(SCR)
sys.path.insert(0, SCR); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(ROOT, 'data/processed')
EV = os.path.join(ROOT, 'experiments/evidence/p134-audit')
OWN = os.path.join(PR, 'p134/audit_c')
LANES9 = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1']
GROUP = {'MM2-A': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'MB32': ['mb32'], 'E180_400': ['e180_400'], 'E180_rest': ['rest_0', 'rest_1', 'rest_2'],
         'jnp_c1': ['jnp_c1'], 'J-c1np': ['j_c1np'], 'J-c1x': ['j_c1x']}
L2G = {l: g for g, ls in GROUP.items() for l in ls}
OUTSIDE = list(GROUP)
T0 = time.time()
NW = int(os.environ.get('CASMI_MAX_WORKERS', '4'))


def log(*a):
    print(f'[p134 audit_c {time.time()-T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- metric key (読むだけの cache + 自前の cache)
_MK = {}


def _mk1(s):
    from casmi.metric import metric_key
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def mkeys(smis):
    if not _MK:
        _MK.update(pickle.load(open(os.path.join(PR, 'p120/mkey.pkl'), 'rb')))
        f = os.path.join(OWN, 'mkey.pkl')
        if os.path.exists(f):
            _MK.update(pickle.load(open(f, 'rb')))
    miss = sorted({s for s in smis if s not in _MK})
    if miss:
        from casmi.metric import rdkit_version_ok
        assert rdkit_version_ok(), 'rdkit が 2026.03.3 でない'
        import multiprocessing as mp
        log('metric key を計算', len(miss))
        with mp.Pool(NW) as p:
            new = dict(p.map(_mk1, miss, chunksize=64))
        _MK.update(new)
        os.makedirs(OWN, exist_ok=True)
        f = os.path.join(OWN, 'mkey.pkl')
        old = pickle.load(open(f, 'rb')) if os.path.exists(f) else {}
        old.update(new); pickle.dump(old, open(f, 'wb'))
    return [_MK[s] for s in smis]


# ---------------------------------------------------------------- 問いごとの記録 (メモリの中だけ、evidence には集計だけ)
def rec(set_, layer, qid, top1_raw, ok_order, ok_raw, cov, rr25, nwin):
    return dict(set=set_, layer=layer, qid=qid, top1_raw=float(top1_raw), ok=bool(ok_order), ok_raw=bool(ok_raw), cov=bool(cov),
                rr=float(rr25), nwin=int(nwin))


def first_pos(yo, n=25):
    p = np.flatnonzero(np.asarray(yo) > 0)
    return 1.0 / (p[0] + 1) if len(p) and p[0] < n else 0.0


def from_res(res, set_, lane, layer_of):
    """e1h / e1j の形 (窓の全候補の score・y、top_idx = order_list の上位 60)"""
    out, n_noe1 = [], 0
    for (l, m), r in res.items():
        if l != lane:
            continue
        ly = layer_of(r)
        if ly is None:
            continue
        if not r.get('has'):
            n_noe1 += 1; continue
        y = np.asarray(r['y']) > 0; sc = np.asarray(r['score'], float); idx = np.asarray(r['top_idx'])
        assert len(idx) > 0 and len(y) == len(sc), (lane, m)
        out.append(rec(set_, ly, f'{l}:{m}', sc[idx[0]], y[idx[0]], y[int(np.argmax(sc))], y[idx].any(), first_pos(y[idx]), len(idx)))
    return out, n_noe1


def e1h_sets():
    e = pickle.load(open(os.path.join(PR, 'p123/e1h/e1h.pkl'), 'rb'))['res']   # p123_fit.E1H = δ の H の表の e1 (h_c1 は h_c1″)
    lay = lambda r: r['layer'] if r.get('use') and r.get('layer') in ('C1', 'C2a', 'C2b') else None  # noqa: E731
    R, nn = [], {}
    for lane in ('h', 'h_c1'):
        o, n = from_res(e, 'H_e1h', lane, lay); R += o; nn[lane] = n
    assert len(R) > 1000, len(R)
    return R, nn, e


def ej_sets():
    R, nn = [], {}
    for set_, lane, f in (('J-c1np', 'j_c1np', 'p122/e1j/e1j.pkl'), ('J-c1x', 'j_c1x', 'p123/e1jx/e1j.pkl')):
        e = pickle.load(open(os.path.join(PR, f), 'rb'))['res']
        o, n = from_res(e, set_, lane, lambda r: 'C1'); R += o; nn[set_] = n
        assert len(o) > 200, (set_, len(o))
    return R, nn


def lane_sets():
    import p114_spec as SP
    R, chk = [], {}
    for lane in LANES9:
        E = pickle.load(open(os.path.join(PR, 'p120/e1lane', f'{lane}.pkl'), 'rb'))
        T = pd.read_parquet(os.path.join(SP.spec(lane)['comp'], 'truth.parquet')); T['molecule_id'] = T.molecule_id.astype(str)
        tk = dict(zip(T.molecule_id, mkeys(T.smiles.tolist())))
        F = pd.read_parquet(os.path.join(PR, 'p128/feat', f'{lane}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        # 照合 1: 表の正解の行の metric key = truth の SMILES の metric key
        ty = F[F.y].groupby('molecule_id').mkey.agg(set)
        bad_t = int(sum(tk.get(m) not in ks for m, ks in ty.items()))
        # 層: per_mol9 (p128-s1b) の lane・layer
        PM = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet')); PM = PM[PM.lane == lane]
        ly = dict(zip(PM.molecule_id.astype(str), PM.layer))
        allsmi = [s for v in E.values() for s in v[0]]
        mk = dict(zip(allsmi, mkeys(allsmi)))
        e1top_tab = F[F.e1_rank == 1].groupby('molecule_id').y.any()
        bad_top, n_top = 0, 0
        n = 0
        for m, (smis, raw, _) in E.items():
            if not smis or m not in tk:
                continue
            y = np.array([mk[s] is not None and mk[s] == tk[m] for s in smis])
            raw = np.asarray(raw, float)
            R.append(rec(L2G[lane], ly.get(m, 'C1' if lane.startswith(('mm2a', 'jnp')) else 'NA'), f'{lane}:{m}', raw[0], y[0],
                         y[int(np.argmax(raw))], y.any(), first_pos(y), len(smis)))
            n += 1
            if m in e1top_tab.index:   # 照合 2: e1 の 1 位の行が表に居る分子で、表の y = 窓の 1 位の正解
                n_top += 1; bad_top += int(bool(e1top_tab[m]) != bool(y[0]))
        assert n > 20, (lane, n)
        chk[lane] = dict(n=n, truth_key_mismatch=bad_t, n_e1top_in_table=n_top, e1top_flag_mismatch=bad_top)
        log(lane, chk[lane])
    return R, chk


def oof112_sets():
    """9c′ の設定の 5 fold OOF (p112_oof.py)。H・J-e180 = 学習の行の群、MM2-B = draw 0 の capture に order_list"""
    import p111_tune as TU
    import p111_score as SC
    G = TU.load()
    y, st, keys = G['y'], G['st'], G['keys']
    d0 = SC.feats111('mm2b_k0'); pop = SC.pop_v1()
    T = pd.read_parquet(os.path.join(SC.P111, 'panels/mm2b_k0/truth.parquet')); T['molecule_id'] = T.molecule_id.astype(str)
    tk = dict(zip(T.molecule_id, mkeys(T.smiles.tolist())))
    mkeys([x for it in G['B'][0] for x in d0['mol'][it[0]]['smiles']])   # まとめて cache に
    R = []; seen_c, seen_b = set(), set()
    CL = {'c1': 'C1', 'c2': 'C2a', 'c3': 'C2b'}
    for f in range(5):
        o = pickle.load(open(os.path.join(PR, 'p112/oof', f'w0.15_k1_c1no_f{f}.pkl'), 'rb'))
        assert o['meta']['cfg']['name'] == 'w0.15_k1_c1no' and o['meta']['fold'] == f
        for gi, s in o['cur'].items():
            assert gi not in seen_c; seen_c.add(gi)
            yy = y[st[gi]:st[gi + 1]] > 0; s = np.asarray(s, float); assert len(s) == len(yy)
            mid, cls = keys[gi]
            set_ = 'H_112' if str(mid).startswith('H_') else ('J-e180' if str(mid).startswith('J_') else None)
            assert set_, mid
            oo = np.argsort(-s, kind='stable')
            R.append(rec(set_, CL[cls], f'{mid}:{cls}', s[oo[0]], yy[oo[0]], yy[oo[0]], yy.any(), first_pos(yy[oo]), len(s)))
        for m, s in o['B'].items():
            assert m not in seen_b; seen_b.add(m)
            r = d0['mol'][m]; s = np.asarray(s, float); assert len(s) == len(r['smiles'])
            idx, _, _ = SC.order_list(s, r, pop)
            sm = [r['smiles'][i] for i in idx]
            yy = np.array([k is not None and k == tk[m] for k in mkeys(sm)])
            R.append(rec('MM2-B', 'C1', m, s[idx[0]], yy[0], yy[int(np.argmax(s[idx]))], yy.any(), first_pos(yy), len(idx)))
    assert len(seen_c) == len(keys), (len(seen_c), len(keys))
    assert len(seen_b) == len(G['B'][0]), (len(seen_b), len(G['B'][0]))
    return R


# ---------------------------------------------------------------- 集計
QS = (0.1, 0.25, 0.5, 0.75, 0.9)


def summ(D):
    q = np.quantile(D.top1_raw, QS)
    return dict(n=int(len(D)), top1_acc=round(float(D.ok.mean()), 4), top1_acc_rawmax=round(float(D.ok_raw.mean()), 4),
                coverage_window=round(float(D['cov'].mean()), 4), mrr25=round(float(D.rr.mean()), 4),
                top1_acc_given_cov=round(float(D.ok[D['cov']].mean()), 4) if D['cov'].any() else None,
                top1_raw_q={f'q{int(x*100)}': round(float(v), 3) for x, v in zip(QS, q)}, win_median=float(np.median(D.nwin)))


def calib(D, edges):
    b = np.digitize(D.top1_raw.values, edges[1:-1])
    out = []
    for i in range(len(edges) - 1):
        s = D[b == i]
        out.append(dict(band=i, n=int(len(s)), acc=round(float(s.ok.mean()), 4) if len(s) else None,
                        acc_given_cov=round(float(s.ok[s['cov']].mean()), 4) if s['cov'].any() else None))
    return out


def ece(D, edges, ref):
    """H の帯ごとの正解率 (ref) を「予言」として、組の帯ごとの正解率との差の重み付き平均 (分子の割合で重み)"""
    c = calib(D, edges); n = sum(x['n'] for x in c)
    d = [(x['n'] / n) * (x['acc'] - r['acc']) for x, r in zip(c, ref) if x['n'] and x['acc'] is not None and r['acc'] is not None]
    return round(float(sum(d)), 4)


# ---------------------------------------------------------------- δ の守り
def delta_models():
    import lightgbm as lgb
    fj = json.load(open(os.path.join(PR, 'p128/c0/features.json')))
    feats = fj['feats']
    ms = sorted(os.listdir(os.path.join(PR, 'p128/c0/models')))
    assert len(ms) == 8, ms
    return feats, [lgb.Booster(model_file=os.path.join(PR, 'p128/c0/models', m)) for m in ms]


def tpos(R, mids):
    t = R[R.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def rrv(p):
    p = np.asarray(p, float)
    return np.where(p > 0, 1.0 / np.maximum(p, 1), 0.0)


def guard_eval(D, drop, grids):
    """D = (m, s, r, a, k, e1top, y, smiles)。θ ごとに分子の正解の位置と発火"""
    from c127.guard import ranked_table, guard
    Rt = ranked_table(D, drop_nosmiles=drop)
    mids = sorted(D.m.unique())
    pos0 = tpos(Rt, mids)
    _, info0 = guard(Rt, 0.0)
    out = {}
    for th in grids:
        Xg, info = guard(Rt, th)
        out[th] = (tpos(Xg, mids), info.fire.reindex(mids).fillna(False).values.astype(bool))
    inf0 = info0.reindex(mids)
    return mids, pos0, out, inf0


def guard_summary(pos0, posg, fire, inf0, theta):
    c1, g1 = pos0 == 1, posg == 1
    ep = inf0.e_pos.fillna(0).values
    gap = inf0.gap.values[(ep >= 2) & ~np.isnan(inf0.gap.values)]
    return dict(theta=theta, n=int(len(pos0)), fire_rate=round(float(fire.mean()), 4), n_fire=int(fire.sum()),
                e1top_absent=round(float((ep == 0).mean()), 4), e1top_is_top=round(float((ep == 1).mean()), 4),
                delta_top1=round(float(c1.mean()), 4), guard_top1=round(float(g1.mean()), 4),
                loss_top1=int((c1 & ~g1).sum()), gain_top1=int((~c1 & g1).sum()),
                mrr_delta=round(float(rrv(pos0).mean()), 4), mrr_guard=round(float(rrv(posg).mean()), 4),
                dmrr=round(float((rrv(posg) - rrv(pos0)).mean()), 4),
                gap_q={f'q{int(q*100)}': round(float(np.quantile(gap, q)), 3) for q in (0.25, 0.5, 0.75, 0.9)} if len(gap) > 4 else None)


def select(curve):
    """MRR 最大の θ (同点 = 差 < 1e-12 は小さい θ)"""
    ths = sorted(curve, key=lambda t: (t == float('inf'), t))
    best = max(curve.values())
    return next(t for t in ths if curve[t] >= best - 1e-12)


def fmt(t):
    return 'inf' if t == float('inf') else round(float(t), 3)


def main():
    os.makedirs(EV, exist_ok=True)
    out = dict(prop='PROP-134', part='(e) engine 1 の点の学習内 / 学習外', note=__doc__.split('\n')[0])
    # ---- 1〜3 engine 1
    Rh, noe1_h, e1h = e1h_sets(); log('H_e1h', len(Rh))
    Rj, noe1_j = ej_sets(); log('J', len(Rj))
    Rl, chk_l = lane_sets(); log('lane', len(Rl))
    fo = os.path.join(OWN, 'oof112_records.parquet')   # 分子ごとの記録は git 外に (再実行を速くするだけ)
    if os.path.exists(fo):
        Ro = pd.read_parquet(fo).to_dict('records')
    else:
        Ro = oof112_sets(); os.makedirs(OWN, exist_ok=True); pd.DataFrame(Ro).to_parquet(fo)
    log('p112 OOF', len(Ro))
    D = pd.DataFrame(Rh + Rj + Rl + Ro)
    # 照合: H_e1h の 1 位の正解 = H の表 (p128/feat) の e1_rank == 1 の行の y (表に居る分子)
    hb = 0; hn = 0
    for lane in ('h', 'h_c1'):
        F = pd.read_parquet(os.path.join(PR, 'p128/feat', f'{lane}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        t = F[F.e1_rank == 1].groupby('molecule_id').y.any()
        dd = D[D.set == 'H_e1h'].set_index('qid').ok
        for m, v in t.items():
            q = f'{lane}:{m}'
            if q in dd.index:
                hn += 1; hb += int(bool(v) != bool(dd[q]))
    out['identity'] = dict(lane=chk_l, H_e1h_vs_table=dict(n=hn, e1top_flag_mismatch=hb), noe1=dict(H=noe1_h, J=noe1_j))
    assert hb <= 3 and hn > 500, ('H の e1 の 1 位の旗が表と違う', hb, hn)
    assert all(v['truth_key_mismatch'] == 0 and v['e1top_flag_mismatch'] == 0 for v in chk_l.values()), chk_l
    INSIDE = ['H_e1h', 'H_112', 'J-e180', 'MM2-B']
    sets = INSIDE + OUTSIDE
    for s in sets:
        assert (D.set == s).sum() > 20, s
    out['engine1'] = {s: summ(D[D.set == s]) for s in sets}
    out['engine1_by_layer'] = {s: {ly: summ(g) for ly, g in D[D.set == s].groupby('layer') if len(g) >= 10}
                               for s in sets if D[D.set == s].layer.nunique() > 1}
    out['engine1_pooled'] = dict(outside_all=summ(D[D.set.isin(OUTSIDE)]),
                                 outside_C1=summ(D[D.set.isin(OUTSIDE) & (D.layer == 'C1')]),
                                 H_e1h_C1=summ(D[(D.set == 'H_e1h') & (D.layer == 'C1')]))
    # ---- 3 較正: 帯は H_e1h の 1 位の点の 10 分位
    H = D[D.set == 'H_e1h']
    edges = np.r_[-np.inf, np.quantile(H.top1_raw, np.arange(0.1, 1.0, 0.1)), np.inf]
    ref = calib(H, edges)
    out['calibration'] = dict(edges=[None if not np.isfinite(e) else round(float(e), 3) for e in edges],
                              note='帯 = H_e1h (use の問い) の e1 の 1 位の raw の 10 分位。acc = 帯の中の 1 位の正解率、acc_given_cov = 窓に正解が居る問いだけ。'
                                   'shift = Σ (組の帯の割合) × (組の帯の正解率 − H の同じ帯の正解率) (負 = 同じ点でも H より当たらない)',
                              by_set={s: calib(D[D.set == s], edges) for s in sets},
                              by_set_C1={s: calib(D[(D.set == s) & (D.layer == 'C1')], edges) for s in ['H_e1h', 'H_112', 'MM2-B', 'MM2-A', 'jnp_c1', 'J-c1np', 'J-c1x']},
                              shift_vs_H={s: ece(D[D.set == s], edges, ref) for s in sets if s != 'H_e1h'})
    refc1 = calib(H[H.layer == 'C1'], edges)
    out['calibration']['shift_vs_H_C1'] = {s: ece(D[(D.set == s) & (D.layer == 'C1')], edges, refc1)
                                           for s in ['H_112', 'MM2-B', 'MM2-A', 'jnp_c1', 'J-c1np', 'J-c1x']}
    # ---- 4・5 守り
    s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1/s1.json')))
    RR = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    TH = float(s1['guard']['theta_value']); GRID = [float(x) for x in RR['theta']['grid']]
    assert abs(TH - GRID[RR['theta']['labels'].index(s1['guard']['theta_sel'])]) < 1e-12
    FINE = sorted(set([0.0] + list(np.round(np.arange(0.25, 10.01, 0.25), 4)) + [float('inf')] + GRID))
    feats, bst = delta_models()
    G = {}
    # H: δ の H の OOF (base の問い、drop_nosmiles=False = θ の格子と同じ作り)
    import p128_fit as Q
    X, base, _ = Q.P.h_table()
    o = pickle.load(open(os.path.join(PR, 'p128/fit/oof.pkl'), 'rb'))
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
    sds = sorted(o['oof']['delta']); assert len(sds) == 8
    pm = np.mean([o['oof']['delta'][sd][0] for sd in sds], 0); rm = np.mean([o['oof']['delta'][sd][1] for sd in sds], 0)
    Fh = X[base]
    Dh = pd.DataFrame(dict(m=Fh.qid.values, s=pm[Fh.index], r=rm[Fh.index], a=Fh.A_a_rank.values, k=Fh.mkey.fillna('#' + Fh.key).values,
                           e1top=(Fh.e1_rank == 1).values, y=Fh.y.values, smiles=Fh.smiles.values))
    hl = Fh.groupby('qid').layer.first()
    G['H_oof'] = (Dh, False, hl)
    for lane in LANES9 + ['j_c1np', 'j_c1x']:
        F = pd.read_parquet(os.path.join(PR, 'p128/feat', f'{lane}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any() and (F.e1_rank == 1).any(), lane
        pr = np.mean([b.predict(F[feats]) for b in bst], 0); rw = np.mean([b.predict(F[feats], raw_score=True) for b in bst], 0)
        Dl = pd.DataFrame(dict(m=F.molecule_id.values, s=pr, r=rw, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                               e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values))
        G[lane] = (Dl, True, None)
    PM = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet')); PM['molecule_id'] = PM.molecule_id.astype(str)
    res, curves, idc, per = {}, {}, {}, {}
    grids = sorted(set(GRID + FINE + [TH]), key=lambda t: (t == float('inf'), t))
    for name, (Dx, drop, lay) in G.items():
        mids, pos0, gg, inf0 = guard_eval(Dx, drop, grids)
        per[name] = dict(mids=mids, pos0=pos0, gg=gg, inf0=inf0, lay=lay)
        if name in LANES9:   # 照合: まとめた δ・δ+守りの RR = p128-s1b の dA・dAg
            p = PM[PM.lane == name].set_index('molecule_id').reindex(mids)
            idc[name] = dict(n=len(mids), dA=int((np.abs(rrv(pos0) - p.dA.values) > 1e-9).sum()),
                             dAg=int((np.abs(rrv(gg[TH][0]) - p.dAg.values) > 1e-9).sum()))
        log(name, 'guard', idc.get(name))
    assert all(v['dA'] == 0 and v['dAg'] == 0 for v in idc.values()), ('まとめた δ が p128-s1b と違う', idc)
    # H の格子の再現
    ih = per['H_oof']['inf0']; gh = ih.gap[(ih.e_pos >= 2) & ih.gap.notna()]
    qv = [float(np.quantile(gh, q)) for q in (0.25, 0.5, 0.75, 0.9)]
    assert np.allclose(qv, GRID[1:5], atol=1e-9), ('H の θ の格子が rules.json と違う', qv, GRID)
    out['identity']['delta_vs_s1b'] = idc; out['identity']['H_grid_reproduced'] = True

    def pool(names, sel=None):
        p0 = np.concatenate([per[n]['pos0'] if sel is None else per[n]['pos0'][sel[n]] for n in names])
        gg = {t: (np.concatenate([per[n]['gg'][t][0] if sel is None else per[n]['gg'][t][0][sel[n]] for n in names]),
                  np.concatenate([per[n]['gg'][t][1] if sel is None else per[n]['gg'][t][1][sel[n]] for n in names])) for t in grids}
        inf = pd.concat([per[n]['inf0'] if sel is None else per[n]['inf0'][sel[n]] for n in names])
        return p0, gg, inf

    units = {'H_oof': ['H_oof']}
    for g, ls in GROUP.items():
        units[g] = ls
    units['outside_all'] = LANES9 + ['j_c1np', 'j_c1x']
    units['outside_C1'] = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'j_c1np', 'j_c1x']
    units['outside_C2'] = ['mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
    hsel = {}
    for ly in ('C1', 'C2a', 'C2b'):
        hsel[ly] = {'H_oof': (per['H_oof']['lay'].reindex(per['H_oof']['mids']).values == ly)}

    def one(p0, gg, inf, half=None):
        s = guard_summary(p0, gg[TH][0], gg[TH][1], inf, TH)
        cur = {t: float(rrv(gg[t][0]).mean()) for t in grids}
        cg = {t: cur[t] for t in GRID}; cf = {t: cur[t] for t in FINE}
        ep = inf.e_pos.fillna(0).values; gp = inf.gap.values[(ep >= 2) & ~np.isnan(inf.gap.values)]
        own = [0.0] + [float(np.quantile(gp, q)) for q in (0.25, 0.5, 0.75, 0.9)] + [float('inf')] if len(gp) > 4 else None
        s['curve_H_grid'] = {fmt(t): round(cg[t] - cur[0.0], 4) for t in GRID}
        s['theta_sel_H_grid'] = fmt(select(cg))
        s['theta_sel_fine'] = fmt(select(cf)); s['dmrr_at_fine_sel'] = round(cf[select(cf)] - cur[0.0], 4)
        if own:   # 組の自分の分位の格子 (値は細かい格子の最も近い点に寄せて読む)
            fin = [t for t in FINE if np.isfinite(t)]
            snap = [t if not np.isfinite(t) or t == 0 else min(fin, key=lambda f: abs(f - t)) for t in own]
            s['own_grid'] = [fmt(t) for t in own]
            s['theta_sel_own_grid'] = fmt(select({t: cur[t] for t in snap}))
        return s
    for u, ns in units.items():
        p0, gg, inf = pool(ns)
        res[u] = one(p0, gg, inf)
    for ly, sel in hsel.items():
        p0, gg, inf = pool(['H_oof'], sel)
        res[f'H_oof_{ly}'] = one(p0, gg, inf)
    # 選ぶ半分・読む半分 (正解の metric key の crc32 % 2、PROP-128 と同じ) での選び直しの安定
    def halves(name):
        Dx = G[name][0]
        k = Dx[Dx.y].groupby('m').k.min()
        return np.array([zlib.crc32(str(k[m] if m in k.index else m).encode()) % 2 for m in per[name]['mids']])
    HV = {n: halves(n) for n in per}
    half_sel = {}
    for u, ns in units.items():
        r = {}
        for h in (0, 1):
            p0, gg, inf = pool(ns, {n: HV[n] == h for n in ns})
            cg = {t: float(rrv(gg[t][0]).mean()) for t in GRID}
            r[f'half{h}_theta_sel_H_grid'] = fmt(select(cg))
        half_sel[u] = r
    out['guard'] = dict(theta_adopted=TH, grid_H=[fmt(t) for t in GRID], fine_grid='0, 0.25 刻み 0.25〜10, ∞ と H の格子',
                        note='δ = 8 本の重みのまとめた C (確率の平均で並べ raw の平均で守りの差、LB の実物と同じ)。H は δ の H の OOF (base 1,143 問い、'
                             'drop_nosmiles=False)、lane・J は p128/feat の表 (drop_nosmiles=True)。loss/gain = δ の 1 位の正解が守りで誤り/誤りが正解になった分子の数。'
                             'curve = (δ+守り − δ) の MRR、θ_sel = その組の MRR が最大の θ (同点は小さい側)。'
                             'PROP-128 の公式の選び方は lane の選ぶ半分の D3_tt (seed ごとの RR の平均) で、ここは組ごと・まとめた C の読み直し',
                        by_unit=res, halves=half_sel,
                        gap_q_H=dict(zip(['q25', 'q50', 'q75', 'q90'], [round(x, 3) for x in qv])))
    out['not_measurable'] = {
        'J-alt': 'p130/feat/j_alt の e1_raw・e1_rank は全欠け (p120_feat.NOE1、e1 の ranker の OOF の点が無い)。9c′ の点を出すには capture の NB の走り (GPU) が要る',
        'J-e180 の lane 版 / J-np(c2)': '同じ (p130/feat の j_e180・j_np は e1 の窓の点が全欠け)。J-e180 は p112 の OOF (学習の行の群) でだけ測った',
        'HOLDX': '問いの特徴がまだ無い (GPU が要る) ので測れない',
        'H・J-e180・MM2-B の δ の守り': 'H は δ の H の OOF で測った。J-e180・MM2-B は δ の表が無い (守りは測れず e1 の量だけ)'}
    # 学習内の構造と学習外の組の正解の構造の重なり (metric key)
    Qp = pd.read_parquet(os.path.join(PR, 'p100/queries.parquet')); Qp = Qp[Qp['drop'] == '']
    import p111_score as SC
    Tb = pd.read_parquet(os.path.join(SC.P111, 'panels/mm2b_k0/truth.parquet'))
    trk = {p: set(k for k in mkeys(g.truth_smiles.tolist()) if k) for p, g in Qp.groupby('panel')}
    trk['mm2b'] = set(k for k in mkeys(Tb.smiles.tolist()) if k)
    ov = {}
    import p114_spec as SP
    for g, ls in GROUP.items():
        ks = set()
        for l in ls:
            if l.startswith('j_'):
                F = pd.read_parquet(os.path.join(PR, 'p128/feat', f'{l}.parquet')); ks |= set(F[F.y].mkey.dropna())
            else:
                T = pd.read_parquet(os.path.join(SP.spec(l)['comp'], 'truth.parquet')); ks |= set(k for k in mkeys(T.smiles.tolist()) if k)
        ov[g] = dict(n_keys=len(ks), **{f'in_{p}': len(ks & s) for p, s in trk.items()})
    out['train_overlap'] = dict(note='学習外の組の正解の metric key のうち、9c′ の学習の問い (p100 queries の h・j_e180、MM2-B draw 0) の正解に在る数', by_set=ov)
    json.dump(out, open(os.path.join(EV, 'c_engine1.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    log('書いた', os.path.join(EV, 'c_engine1.json'))
    plot(out, edges)


def plot(out, edges):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ff = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'   # この機械で日本語が出る唯一の font
    if os.path.exists(ff):
        font_manager.fontManager.addfont(ff); plt.rcParams['font.family'] = ['DejaVu Sans', font_manager.FontProperties(fname=ff).get_name()]   # ASCII は DejaVu、日本語は fallback
    PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
    C = out['calibration']['by_set']
    xl = [f'{i+1}' for i in range(len(edges) - 1)]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, facecolor='#fcfcfb')
    panels = [('学習内 (OOF)', ['H_e1h', 'H_112', 'J-e180', 'MM2-B']),
              ('学習外', ['MM2-A', 'MB32', 'E180_400', 'E180_rest', 'jnp_c1', 'J-c1np', 'J-c1x'])]
    for ax, (tt, ss) in zip(axs, panels):
        ax.set_facecolor('#fcfcfb')
        ref = [b['acc'] for b in C['H_e1h']]
        ax.plot(range(len(ref)), ref, color='#8a8984', lw=1, ls='--', label='H_e1h (基準)' if tt != '学習内 (OOF)' else None, zorder=1)
        for i, s in enumerate(ss):
            v = [b['acc'] if b['n'] >= 10 else np.nan for b in C[s]]
            ax.plot(range(len(v)), v, color=PAL[i], lw=2, marker='o', ms=5, label=f'{s} (n={out["engine1"][s]["n"]})', zorder=2)
        ax.set_title(tt, fontsize=11, color='#0b0b0b')
        ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, fontsize=8, color='#52514e')
        ax.set_xlabel('e1 の 1 位の点の帯 (H_e1h の 10 分位、1 = 低い)', fontsize=9, color='#52514e')
        ax.grid(axis='y', color='#e4e3df', lw=0.6); ax.set_ylim(0, 1)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    axs[0].set_ylabel('1 位の正解率 (帯の中の問い、n<10 の帯は省く)', fontsize=9, color='#52514e')
    fig.suptitle('engine 1 (9c′) の 1 位の点の較正 — 学習内と学習外', fontsize=12, color='#0b0b0b')
    fig.tight_layout()
    fig.savefig(os.path.join(EV, 'c_calib.png'), dpi=130)
    log('図', os.path.join(EV, 'c_calib.png'))


if __name__ == '__main__':
    if '--plot-only' in sys.argv:   # c_engine1.json から図だけ描き直す
        o = json.load(open(os.path.join(EV, 'c_engine1.json')))
        plot(o, np.array([-np.inf if e is None and i == 0 else (np.inf if e is None else e) for i, e in enumerate(o['calibration']['edges'])]))
    else:
        main()
