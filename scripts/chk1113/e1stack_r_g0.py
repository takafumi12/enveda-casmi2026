"""c1104-E1STACK の R 版の gate 0 (11-13 の安い検査 #4、ledger c1104-e1stack-r-g0)。読みの線は
experiments/evidence/c1104-e1stack-r-g0/rule.json に値の前に固定した。scripts/p136/stack_gate0.py の型を今の土台 (NPX@R の交差 10 本) に。

engine 1 (R_m) の ranker の点を C の 155 列に 1 列 (stk) 足して NPX@R を学び直す。H の行の点は C の割りごとに学び直した ranker の OOF の窓
(data/processed/p136/e1_up1_m/h_w・h_c1_w、ranker/oof_m の重み)、np の行と予測の lane はその lane の窓。
  --stage arms --var nan|rank61 : 10 本 × (seed 7 の 5 割りの早期停止 → 木の数の中央値、全部の学習 4 seed)
                                   → data/processed/chk1113/e1stack/<var>/<NPX_*>/pred.pkl (fit_x の pred.pkl の形) と h_es7.pkl (早期停止の割りの H の予測)
  --stage score : 源の目印 (cue)・H の D_H (seed 7 の割りの予測、守りなし)・EV1 の D_EV1^x (stack − 同じ 4 seed の NPX@R、守りつき・なし) → evidence stack.json
提出に使わない試しの C (roles の台帳に足さない)。
usage: P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/chk1113/e1stack_r_g0.py --stage ...
"""
import argparse, json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX, GD, S2 = XR.FX, XR.GD, XR.S2
FA = FX.FA
MAIN = XR.MAIN
ARMS_R = os.path.join(MAIN, 'processed/p136/fit_xr/R/arms')
OUTD = os.path.join(MAIN, 'processed/chk1113/e1stack')
EVD = os.path.join(ROOT, 'experiments/evidence/c1104-e1stack-r-g0')
E1W_R = XR.E1W_R
FEAT_R = XR.FEAT_R
AOUT = os.path.join(MAIN, 'processed/p134/a_out')
SPL = list(XR.SPL)
SEEDS4 = FX.SEEDS16[:4]
LAY = ('C1', 'C2a', 'C2b')
W = GD.W
T0 = time.time()


def log(*a):
    print(f'[chk1113 e1stack {time.time()-T0:.0f}s]', *a, flush=True)


def stk_of(Wd, var):
    if var == 'nan':
        return Wd.e1_raw.values.astype(float)
    if var == 'rank61':
        return Wd.e1_rank.fillna(61.0).values.astype(float)
    raise KeyError(var)


_WIN = {}


def win(lane):
    if lane not in _WIN:
        Wd = pd.read_parquet(os.path.join(E1W_R, f'{lane}_w.parquet'))
        Wd['molecule_id'] = Wd.molecule_id.astype(str)
        _WIN[lane] = Wd
    return _WIN[lane]


def attach_rows(T, var):
    """学習の行 (H は lane h・h_c1、np は ev1) に (molecule_id, key) で窓の点を付ける"""
    out = np.full(len(T), np.nan)
    ln = np.where(T.kind.values == 'np', 'ev1', T.lane.values.astype(object))
    for l in sorted(set(ln)):
        m = ln == l
        Wd = win(l)
        ix = pd.Series(np.arange(len(Wd)), index=pd.MultiIndex.from_arrays([Wd.molecule_id.values, Wd.key.values]))
        assert ix.index.is_unique, l
        j = ix.reindex(pd.MultiIndex.from_arrays([T.molecule_id.astype(str).values[m], T.key.values[m]])).values
        assert not np.isnan(j).any(), (l, '窓に無い学習の行', int(np.isnan(j).sum()))
        out[m] = stk_of(Wd, var)[j.astype(int)]
    return out


def lane_stk(var):
    FL = {}
    for l in FA.LANES:
        F = pd.read_parquet(os.path.join(FEAT_R, f'{l}.parquet'), columns=['molecule_id', 'key'])
        Wd = win(l)
        assert len(F) == len(Wd) and (F.molecule_id.astype(str).values == Wd.molecule_id.values).all() and (F.key.values == Wd.key.values).all(), l
        FL[l] = stk_of(Wd, var)
    return FL


def stage_arms(var):
    feats, mv = FA.feats_mono()
    assert len(feats) == 155 and 'stk' not in feats
    fa, ma = feats + ['stk'], list(mv) + [0]
    base_frames = FA.lane_frames(feats)
    LS = lane_stk(var)
    FL = {l: F.assign(stk=LS[l]) for l, F in base_frames.items()}
    os.makedirs(os.path.join(OUTD, var), exist_ok=True)
    info = {}
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            AD = os.path.join(OUTD, var, nm)
            if os.path.exists(os.path.join(AD, 'pred.pkl')):
                log(nm, '済み (飛ばす)'); continue
            os.makedirs(AD, exist_ok=True)
            T, C, inf = FX.build_T(nm)
            FX.seal_check(T, C, nm)
            T = T.assign(stk=attach_rows(T, var))
            assert np.isfinite(T.stk.fillna(0).values).all() and T.stk.notna().any() and float(np.nanstd(T.stk.values)) > 0
            hk = T.kind.values == 'H'
            cue = dict(present_H=float(np.isfinite(T.stk.values[hk]).mean()) if var == 'nan' else None)
            t = dict(inf.get('t_layer', {}))
            nb, es = [], {}
            for k in range(5):
                b = FA.train(T[T.f != k], fa, ma, 7, None, t, V=T[T.f == k])
                nb.append(int(b.best_iteration))
                ev = np.where((T.f.values == k) & hk)[0]
                es[k] = (ev, b.predict(T.iloc[ev][fa], num_iteration=b.best_iteration), b.predict(T.iloc[ev][fa], num_iteration=b.best_iteration, raw_score=True))
            n = max(1, int(np.median(nb)))
            pred = {l: {} for l in FA.LANES}
            gain = []
            for sd in SEEDS4:
                b = FA.train(T, fa, ma, sd, n, t)
                assert b.current_iteration() == n
                g = b.feature_importance('gain'); gain.append(float(g[-1] / g.sum()))
                for l, F in FL.items():
                    pred[l][sd] = (b.predict(F[fa]), b.predict(F[fa], raw_score=True))
            pickle.dump(dict(pred=pred, seeds=SEEDS4, n_trees=n), open(os.path.join(AD, 'pred.pkl'), 'wb'))
            pickle.dump(dict(es=es, qid=T.qid.values, key=T.key.values), open(os.path.join(AD, 'h_es7.pkl'), 'wb'))
            base_n = json.load(open(os.path.join(XR.EVD, 'arms', f'{nm}.json')))['n_trees']
            info[nm] = dict(n_trees=n, n_trees_by_fold=nb, n_trees_base=base_n, gain_share_stk=float(np.mean(gain)), cue=cue)
            json.dump(info[nm], open(os.path.join(AD, 'info.json'), 'w'), indent=1)
            log(var, nm, 'trees', n, nb, 'base', base_n, 'gain', round(info[nm]['gain_share_stk'], 4))


def cue_tables():
    """δ の行を DB (engine 1 の pool_v1 に居る、a_out の f_pool) / DB 外 に分け、窓の点の有無と分布を H・EV1 で"""
    out = {}
    for nm, lanes in (('H', ('h', 'h_c1')), ('EV1', ('ev1',))):
        parts = []
        for l in lanes:
            F = pd.read_parquet(os.path.join(FEAT_R, f'{l}.parquet'), columns=['molecule_id', 'key', 'y'])
            F['molecule_id'] = F.molecule_id.astype(str)
            Wd = win(l)
            assert (F.molecule_id.values == Wd.molecule_id.values).all() and (F.key.values == Wd.key.values).all()
            A = pd.read_parquet(os.path.join(AOUT, f'{l}.parquet'), columns=['molecule_id', 'key', 'f_pool', 'f_pconly', 'f_e2', 'f_coco', 'f_train', 'f_lib', 'from_pc'])
            A['molecule_id'] = A.molecule_id.astype(str)
            A = A.drop_duplicates(['molecule_id', 'key'])
            M = F.merge(A, on=['molecule_id', 'key'], how='left', validate='m:1')
            assert len(M) == len(F) and M.f_pool.notna().all(), (l, 'a_out に無い δ の行', int(M.f_pool.isna().sum()))
            M['e1_raw'] = Wd.e1_raw.values; M['lane'] = l
            parts.append(M)
        M = pd.concat(parts, ignore_index=True)
        if nm == 'EV1':
            E, _, _ = FX.frame()
            ly = dict(zip(E.molecule_id.astype(str), E.layer)); M['layer'] = M.molecule_id.map(ly)
            yk = FX.fe_lane('ev1').y.values; M['y'] = yk                     # casmi.metric の key の正解の旗
        else:
            X, inT = FX.h_x_y()
            q = X.drop_duplicates('qid').set_index('qid').layer
            M['layer'] = (M.lane + ':' + M.molecule_id).map(q)
            assert M.layer.notna().mean() > 0.9, ('H の層が引けない', float(M.layer.notna().mean()))
            ym = dict(zip(zip(X.qid, X.key), X.y))
            M['y'] = [bool(ym.get((l + ':' + a, b), False)) for l, a, b in zip(M.lane, M.molecule_id, M.key)]
        M['src'] = np.where(M.f_pool.values.astype(bool), 'DB', np.where(M.f_pconly.values.astype(bool), 'pc_only', np.where(M.f_e2.values.astype(bool), 'e2_only', 'other')))
        M['has'] = np.isfinite(M.e1_raw.values)
        r = dict(n_rows=int(len(M)), src_share=M.src.value_counts(normalize=True).round(4).to_dict(),
                 present_by_src={s: dict(n=int(len(g)), present=round(float(g.has.mean()), 4)) for s, g in M.groupby('src')},
                 present_DB_minus_nonDB=round(float(M.has[M.src == 'DB'].mean() - M.has[M.src != 'DB'].mean()), 4),
                 raw_q_by_src={s: [round(float(x), 3) for x in np.quantile(g.e1_raw[g.has], [0.1, 0.5, 0.9])] for s, g in M.groupby('src') if g.has.sum() >= 20},
                 truth={ly: dict(n=int(g.molecule_id.nunique()),
                                 truth_src=g.src.value_counts(normalize=True).round(3).to_dict(),
                                 truth_present=round(float(g.has.mean()), 4),
                                 truth_present_by_src={s: round(float(gg.has.mean()), 4) for s, gg in g.groupby('src')})
                        for ly, g in M[M.y.astype(bool)].groupby('layer')},
                 nontruth_present_by_layer_src={f'{ly}|{s}': round(float(g.has.mean()), 4) for (ly, s), g in M[~M.y.astype(bool)].groupby(['layer', 'src'])})
        # 点の有無で「DB の行か」を当てる AUC (有無は 0/1 なので、ROC の 1 点)
        tp = float(M.has[M.src == 'DB'].mean()); fp = float(M.has[M.src != 'DB'].mean())
        r['has_as_DB_marker'] = dict(tpr=round(tp, 4), fpr=round(fp, 4), auc=round(0.5 * (1 + tp - fp), 4))
        out[nm] = r
        log('cue', nm, r['present_by_src'], 'DB−nonDB', r['present_DB_minus_nonDB'])
    return out


def h_side(var):
    """H の守りなしの D_H: stack の seed 7 の早期停止の割りの予測 vs NPX@R の oof.pkl の seed 7 (同じ作り: 5 割り・早期停止・seed 7)"""
    S2.set_partner(E1W_R)
    X, inT = FX.h_x_y()
    ix = {(q, k): i for i, (q, k) in enumerate(zip(X.qid, X.key)) if inT[i]}
    res = {}
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            o = pickle.load(open(os.path.join(ARMS_R, nm, 'oof.pkl'), 'rb'))
            pos_ = np.array([ix[(q, k)] for q, k in zip(o['qid'], o['key'])])
            S = pickle.load(open(os.path.join(OUTD, var, nm, 'h_es7.pkl'), 'rb'))
            pa = np.full(len(X), np.nan); ra = np.full(len(X), np.nan)
            for k, (ev, p_, r_) in S['es'].items():
                ii = np.array([ix[(q, kk)] for q, kk in zip(S['qid'][ev], S['key'][ev])])
                pa[ii] = p_; ra[ii] = r_
            pb = np.full(len(X), np.nan); rb = np.full(len(X), np.nan)
            pb[pos_] = o['oof'][7][0]; rb[pos_] = o['oof'][7][1]
            rows = np.zeros(len(X), bool); rows[pos_] = True
            assert np.isfinite(pa[rows]).all() and np.isfinite(pb[rows]).all()
            F = X[rows]
            mids, posa, _ = GD.guard_pos_ids(F.qid.values, F, pa[rows], ra[rows], [0.0])
            _, posb, _ = GD.guard_pos_ids(F.qid.values, F, pb[rows], rb[rows], [0.0])
            q = F.drop_duplicates('qid').set_index('qid').layer.reindex(mids).values
            d = GD.FT.rr(posa[0]) - GD.FT.rr(posb[0])
            res[nm] = {c: float(d[q == c].mean()) for c in LAY}
            res[nm]['D_H'] = float(sum(W[c] * res[nm][c] for c in LAY))
    return dict(per_arm=res, mean={c: float(np.mean([v[c] for v in res.values()])) for c in LAY + ('D_H',)})


def stage_score():
    pj = os.path.join(EVD, 'stack.json')
    assert not os.path.exists(pj), pj
    rule = json.load(open(os.path.join(EVD, 'rule.json')))
    S2.set_partner(E1W_R)
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')}
    ss = FX.seal_sets()['near']
    S34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))
    e1ok = S2.partner_top1_correct(ke)
    rep = dict(id='c1104-e1stack-r-g0', rule_file='experiments/evidence/c1104-e1stack-r-g0/rule.json', seeds=SEEDS4,
               pythonhashseed=os.environ.get('PYTHONHASHSEED'), cue=cue_tables(), vars={})
    TH = {}
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            th = FX.theta_of(os.path.join(ARMS_R, nm, 'oof.pkl'))
            assert abs(th['theta_value'] - S34['theta'][nm]['R']['value']) < 1e-3, nm
            TH[nm] = th['theta_value']
    for var in ('nan', 'rank61'):
        if not all(os.path.exists(os.path.join(OUTD, var, f'NPX_{r}_h{h}', 'pred.pkl')) for r in SPL for h in (0, 1)):
            log(var, '腕が揃っていない (飛ばす)'); continue
        XRv = {v: {} for v in ('b_on', 'b_off', 's_on', 's_off')}; REC = {'b': {}, 's': {}}
        info = {}
        for r in SPL:
            C0, C1_ = FX.cross_of(f'p137-npx-{r}', 0), FX.cross_of(f'p137-npx-{r}', 1)
            n0, n1 = ss[f'p137-npx-{r}/0'], ss[f'p137-npx-{r}/1']
            rr = {}
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                pb = pickle.load(open(os.path.join(ARMS_R, nm, 'pred.pkl'), 'rb')); ps = pickle.load(open(os.path.join(OUTD, var, nm, 'pred.pkl'), 'rb'))
                assert pb['seeds'][:4] == ps['seeds'] == SEEDS4
                a = FX.agg_arm(nm, TH[nm], ke, n=4, pr=pb); b = FX.agg_arm(nm, TH[nm], ke, n=4, pr=ps)
                rr[h] = dict(b_on=a['on'], b_off=a['off'], s_on=b['on'], s_off=b['off'], fb=a['fire'], fs=b['fire'], pb=a['p0'], ps=b['p0'])
                info[nm] = json.load(open(os.path.join(OUTD, var, nm, 'info.json')))
            for v in XRv:
                XRv[v][r], u0, u1 = FX.combine(E, rr[0][v], rr[1][v], C0, C1_, n0, n1)
            for k, (fk, pk, on, off) in (('b', ('fb', 'pb', 'b_on', 'b_off')), ('s', ('fs', 'ps', 's_on', 's_off'))):
                REC[k][r] = ({hh: dict(fire=rr[hh][fk], p0=rr[hh][pk], on=rr[hh][on], off=rr[hh][off]) for hh in (0, 1)}, u0, u1)
        XB = {v: np.mean([XRv[v][r] for r in SPL], 0) for v in XRv}
        rd = dict(stackguard_minus_deltaguard=S2.pair_read(E, XB['s_on'], XB['b_on'], cells, lay, XRv['s_on'], XRv['b_on'], TAU),
                  stack_minus_delta=S2.pair_read(E, XB['s_off'], XB['b_off'], cells, lay, XRv['s_off'], XRv['b_off'], TAU))
        rep['vars'][var] = dict(reads=rd, levels={v: FX.lvx(XB[v], {c: lay == c for c in LAY}) for v in XB},
                                guard_counts=dict(base=S2.guard_rec(REC['b'], lay, e1ok), stack=S2.guard_rec(REC['s'], lay, e1ok)),
                                fit=dict(n_trees={k: v['n_trees'] for k, v in info.items()}, n_trees_base={k: v['n_trees_base'] for k, v in info.items()},
                                         gain_share_stk_mean=float(np.mean([v['gain_share_stk'] for v in info.values()]))),
                                H_off_seed7=h_side(var))
        for nmr, x in rd.items():
            log(var, nmr, {c: (x[c]['pt'], x[c]['lo'], x[c]['hi']) for c in ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x')})
        log(var, 'H', rep['vars'][var]['H_off_seed7']['mean'])
    m = rep['vars']['nan']['reads']['stackguard_minus_deltaguard']
    D_, C2b = m['D_EV1x'], m['C2b']
    if D_['lo'] > 0 and D_['pt'] >= 0.003:
        vk = 'need_prop'
    elif D_['hi'] < 0.002 or (D_['pt'] <= 0 and C2b['pt'] <= -0.01):
        vk = 'exclude'
    else:
        vk = 'tie'
    cue_hit = {k: v['present_DB_minus_nonDB'] >= 0.3 for k, v in rep['cue'].items()}
    rep.update(verdict_key=vk, verdict=rule['verdict'][vk], cue_marker=cue_hit, secs=round(time.time() - T0, 1))
    json.dump(rep, open(pj, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('verdict', vk, D_, 'cue', cue_hit)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['arms', 'score', 'cue'])
    ap.add_argument('--var', default='nan', choices=['nan', 'rank61'])
    a = ap.parse_args()
    if a.stage == 'arms':
        stage_arms(a.var)
    elif a.stage == 'cue':
        print(json.dumps(cue_tables(), ensure_ascii=False)[:3000])
    else:
        stage_score()
