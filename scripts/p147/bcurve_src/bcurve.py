"""B の可能性の速い検査: 今の C (NPX@R、155 列) の学習曲線。H の問いを構造の塊 (roles_v2 の cluster、870) の単位で
1/8・1/4・1/2 に無作為に間引き (rep ごとに 1 本の並べ替えの先頭 = 入れ子)、np の交差の半分はそのまま、木の数は seed 7 の 5 割りの早期停止の中央値、
全部の学習は SEEDS4 (7,17,27,37)。1× は p136 の保存の NPX@R の pred.pkl の先頭 4 seed (同じ作り、identity を 1 腕で確かめる)。
θ は基準の NPX@R の H の OOF の規則の θ に固定 (腕ごとに選び直さない)。
  --stage arms --rep k [--frac 0.125,0.25,0.5] [--cols all|e1]
  --stage ident --arm NPX_r1_h0
  --stage score [--cols all|e1]
"""
import argparse, hashlib, json, os, pickle, sys, time
os.environ['P136XR_VAR'] = 'R'
ROOT = '/path/to/enveda'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa
import pandas as pd  # noqa
import fit_xr as XR  # noqa

FX, GD, S2 = XR.FX, XR.GD, XR.S2
FA = FX.FA
ARMS_R = os.path.join(XR.MAIN, 'processed/p136/fit_xr/R/arms')
OUT = '/path/to/enveda/data/processed/p147/gmech/bcurve'   # 元は scratchpad/bcurve (11-14 に写した。写したのは all/ と score_*.json)
SPL = list(XR.SPL)
SEEDS4 = FX.SEEDS16[:4]
LAY = ('C1', 'C2a', 'C2b')
NCL = 870
T0 = time.time()


def log(*a):
    print(f'[bcurve {time.time()-T0:.0f}s]', *a, flush=True)


def feats_of(cols):
    f, mv = FA.feats_mono()
    assert len(f) == 155
    if cols == 'all':
        return list(f), list(mv)
    k = [i for i, c in enumerate(f) if c.startswith('e1__')]
    assert len(k) == 126
    return [f[i] for i in k], [mv[i] for i in k]


def perm(rep):
    cl = sorted(set(FX.h_cluster().dropna()))
    assert len(cl) == NCL, len(cl)
    sd = int.from_bytes(hashlib.sha256(f'bcurve-rep{rep}'.encode()).digest()[:8], 'big')
    return list(np.array(cl)[np.random.default_rng(sd).permutation(NCL)])


_EV1 = {}


def ev1(feats):
    k = tuple(feats)
    if k not in _EV1:
        _EV1[k] = pd.read_parquet(os.path.join(FX.F4.FEAT, 'ev1.parquet'), columns=feats)
    return _EV1[k]


def fit_one(T, feats, mv, nm):
    t = {}
    nb = []
    for k in range(5):
        b = FA.train(T[T.f != k], feats, mv, 7, None, t, V=T[T.f == k])
        nb.append(int(b.best_iteration))
    n = max(1, int(np.median(nb)))
    F = ev1(feats)
    pred = {'ev1': {}}
    for sd in SEEDS4:
        b = FA.train(T, feats, mv, sd, n, t)
        assert b.current_iteration() == n
        pred['ev1'][sd] = (b.predict(F[feats]), b.predict(F[feats], raw_score=True))
    return dict(pred=pred, seeds=SEEDS4, n_trees=n, n_trees_by_fold=nb)


def stage_arms(rep, fracs, cols):
    feats, mv = feats_of(cols)
    P = perm(rep)
    hc = FX.h_cluster()
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            T, C, inf = FX.build_T(nm)
            FX.seal_check(T, C, nm)            # 全部の T で封印 (間引いた T はその部分集合)
            cl = T.molecule_id.astype(str).map(hc)
            hk = (T.kind == 'H').values
            assert cl[hk].notna().all()
            for fr in fracs:
                fn = os.path.join(OUT, cols, f'rep{rep}', f'f{fr}', f'{nm}.pkl')
                if os.path.exists(fn):
                    continue
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                keep = set(P[:int(round(fr * NCL))]) if fr < 1 else set(P)
                on = ~hk | cl.isin(keep).values
                Ts = T[on].reset_index(drop=True)
                o = fit_one(Ts, feats, mv, nm)
                o['n_h_q'] = int(Ts.qid[Ts.kind == 'H'].nunique())
                o['n_h_q_by_layer'] = Ts[Ts.kind == 'H'].drop_duplicates('qid').layer.value_counts().to_dict()
                o['n_np_q'] = int(Ts.qid[Ts.kind == 'np'].nunique())
                pickle.dump(o, open(fn, 'wb'))
                log(cols, rep, fr, nm, 'trees', o['n_trees'], o['n_trees_by_fold'], 'hq', o['n_h_q'], o['n_h_q_by_layer'])


def stage_ident(nm):
    feats, mv = feats_of('all')
    T, C, inf = FX.build_T(nm)
    o = fit_one(T, feats, mv, nm)
    b = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb'))
    d = max(float(np.abs(o['pred']['ev1'][sd][0] - b['pred']['ev1'][sd][0]).max()) for sd in SEEDS4)
    log('ident', nm, 'trees', o['n_trees'], 'base', b['n_trees'], 'max|d|', d)
    pickle.dump(o, open(os.path.join(OUT, f'ident_{nm}.pkl'), 'wb'))


def stage_score(cols, reps, fracs):
    S2.set_partner(XR.E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    ss = FX.seal_sets()['near']
    TH = {}
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            TH[nm] = FX.theta_of(os.path.join(ARMS_R, nm, 'oof.pkl'))['theta_value']
    log('theta', TH)

    def arm_xr(load):
        XRv = {'on': {}, 'off': {}}
        for r in SPL:
            C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
            n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
            rr = {}
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                rr[h] = FX.agg_arm(nm, TH[nm], ke, n=4, pr=load(nm))
            for v in ('on', 'off'):
                XRv[v][r], _, _ = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
        XB = {v: np.mean([XRv[v][r] for r in SPL], 0) for v in XRv}
        return XRv, XB

    def base_loader(off):
        def ld(nm):
            b = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb'))
            sd = b['seeds'][off:off + 4]
            return dict(pred={'ev1': {s: b['pred']['ev1'][s] for s in sd}}, seeds=sd, n_trees=b['n_trees'])
        return ld

    def sub_loader(rep, fr):
        return lambda nm: pickle.load(open(os.path.join(OUT, cols, f'rep{rep}', f'f{fr}', f'{nm}.pkl'), 'rb'))

    mkl = {c: lay == c for c in LAY}
    res = dict(cols=cols, seeds=SEEDS4, theta='基準 NPX@R の H の OOF の規則の θ に固定', theta_values=TH, tau=TAU, points={})
    if cols == 'all':
        base = {0: arm_xr(base_loader(0)), 1: arm_xr(base_loader(4))}
    else:
        base = {0: arm_xr(sub_loader(0, 1.0))}
    XRb, XBb = base[0]
    for k, (xr, xb) in base.items():
        res['points'][f'1|b{k}'] = dict(frac=1.0, rep=f'base_seeds{k}', lv={v: FX.lvx(xb[v], mkl) for v in xb},
                                        d_vs_full={v: S2.pair_read(E, xb[v], XBb[v], cells, lay, xr[v], XRb[v], TAU) for v in xb} if k else None)
    for rep in reps:
        for fr in fracs:
            if fr == 1.0 and cols != 'all' and rep == 0:
                continue
            if not all(os.path.exists(os.path.join(OUT, cols, f'rep{rep}', f'f{fr}', f'NPX_{r}_h{h}.pkl')) for r in SPL for h in (0, 1)):
                log('欠け', rep, fr); continue
            xr, xb = arm_xr(sub_loader(rep, fr))
            ld = sub_loader(rep, fr)
            nt = [ld(f'NPX_{r}_h{h}')['n_trees'] for r in SPL for h in (0, 1)]
            hq = ld('NPX_r1_h0')['n_h_q_by_layer']
            res['points'][f'{fr}|r{rep}'] = dict(frac=fr, rep=rep, n_trees=nt, n_h_q_by_layer=hq,
                                                lv={v: FX.lvx(xb[v], mkl) for v in xb},
                                                d_vs_full={v: S2.pair_read(E, xb[v], XBb[v], cells, lay, xr[v], XRb[v], TAU) for v in xb})
            p = res['points'][f'{fr}|r{rep}']
            log(fr, rep, 'on', {c: round(p['d_vs_full']['on'][c]['pt'], 4) for c in ('C1', 'C2a', 'C2b', 'D_EV1x')},
                'off', {c: round(p['d_vs_full']['off'][c]['pt'], 4) for c in ('C1', 'C2a', 'C2b', 'D_EV1x')})
    # 傾き (log2 の問いの数あたり)。点 = 腕ごとの水準
    sl = {}
    for v in ('on', 'off'):
        for c in LAY + ('D_EV1',):
            xs, ys = [], []
            for k, p in res['points'].items():
                xs.append(np.log2(p['frac'])); ys.append(p['lv'][v][c])
            xs, ys = np.array(xs), np.array(ys)
            sl[f'{v}|{c}|all'] = float(np.polyfit(xs, ys, 1)[0]) if len(set(xs)) > 1 else None
            m = xs >= -1
            sl[f'{v}|{c}|half_to_full'] = float(np.polyfit(xs[m], ys[m], 1)[0]) if len(set(xs[m])) > 1 else None
    res['slopes'] = sl
    json.dump(res, open(os.path.join(OUT, f'score_{cols}.json'), 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('slopes', sl)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--reps', default='0,1,2')
    ap.add_argument('--frac', default='0.125,0.25,0.5')
    ap.add_argument('--cols', default='all')
    ap.add_argument('--arm', default='NPX_r1_h0')
    a = ap.parse_args()
    fr = [float(x) for x in a.frac.split(',')]
    if a.stage == 'arms':
        stage_arms(a.rep, fr, a.cols)
    elif a.stage == 'ident':
        stage_ident(a.arm)
    else:
        stage_score(a.cols, [int(x) for x in a.reps.split(',')], fr)
