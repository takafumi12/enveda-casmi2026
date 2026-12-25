"""PROP-136 設計レビュー 2 巡目 M11 (c): stack の腕の gate 0 (今の engine 1 = O の点で、CPU、前段の学習なし)。

δ@up1 (`p134-base`) の C の 150 列に、engine 1 の ranker (9c′) の点を 1 列だけ足して C を学び直す。R を作る前に
「点を C に渡す道」の得と、点の有無が型の目印になる危険 (e1 の点は engine 1 の窓 = 上位 60 の行にしか無い) を読む。
  表   : H = p134/feat の h・h_c1 + e1 の窓の点 (H は 5 割りの OOF、p134/e1_up1/<lane>_w.parquet)。EV1・守り 6 lane は 9c′ をそのまま
  腕   : 窓の外の行の扱いを 4 通り (列は 1 本、単調の制約なし)
         nan    = e1_raw、窓の外は欠け
         zero   = e1_raw、窓の外は 0
         rank61 = e1_rank、窓の外は 61 (順位の外の値)
         gap    = e1_gap (問いの中の最大との差)、窓の外は欠け
  学習 : p134 fit と同じ器 (p128_fit.train・重み・単調)。木の数は腕ごとに同じ規則 (seed 7 の 5 割りの早期停止の中央値)、先頭 8 seed
  対照 : δ@up1 の保存の 8 本 (identity control: θ 0・q50 が p134-base の d8・g8 と全分子一致)。seed 7 を同じ器で学び直し保存の重みと順位が一致するかも記録
  守り : θ は p134-base の q50 の値のまま掛ける (腕ごとの選び直しはしない = 記述)
読み : EV1 の D_EV1 とセル (塊の paired bootstrap 2,000)、源ごと、C2b を「正解が窓の内 / 外」で、上書き・救い、守り 3 つ (記述)。
       9c′ は up1 の特徴で学び直していないので、読みは「道と危険の存在の確認」に限る。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p136/stack_gate0.py
       (試し: P136_SMOKE=1 … = 腕 nan だけ・seed 2 本、出力は P136_EV に)
"""
import json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'p134'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import guard as G134  # noqa: E402  (scripts/p134/guard.py)

FIT, FT, D, P = G134.FIT, G134.FT, G134.D, G134.P
W, LANES, OUT = FIT.W, FIT.LANES, FIT.OUT
SMOKE = os.environ.get('P136_SMOKE') == '1'
SEEDS8 = FIT.SEEDS8[:2] if SMOKE else FIT.SEEDS8
EV = os.environ.get('P136_EV', os.path.join(ROOT, 'experiments/evidence/p136-stack-gate0'))
ARMS = ['nan'] if SMOKE else ['nan', 'zero', 'rank61', 'gap']
NB, BSEED = 2000, 20261110
T0 = time.time()


def log(*a):
    print(f'[p136 stack {time.time()-T0:.0f}s]', *a, flush=True)


def stk(F, arm):
    if arm == 'nan':
        return F.e1_raw.values.astype(float)
    if arm == 'zero':
        return F.e1_raw.fillna(0.0).values.astype(float)
    if arm == 'rank61':
        return F.e1_rank.fillna(61.0).values.astype(float)
    if arm == 'gap':
        return F.e1_gap.values.astype(float)
    raise KeyError(arm)


def main():
    import lightgbm as lgb
    import p114_map as MP
    import p119_score as PS
    J = PS._J
    assert SMOKE or 'scratchpad' not in EV
    os.makedirs(EV, exist_ok=True)
    pout = os.path.join(EV, 'stack.json')
    assert not os.path.exists(pout), f'{pout} は書き済み (上書きしない)'
    RG = json.load(open(os.path.join(G134.EVR, 'guard_rule.json'))); RF = json.load(open(os.path.join(G134.EVR, 'fit_rule.json')))
    GJ = json.load(open(os.path.join(G134.EVR, 'guard.json')))
    assert GJ['theta']['sel'] == 'q50'
    th = [0.0, RG['theta']['grid'][RG['theta']['labels'].index('q50')]]
    feats, mv, n0 = RF['features'], RF['mono'], RF['n_trees']
    assert 'stk' not in feats and len(feats) == 150
    X, base, cnt = G134.h_x()
    assert cnt == RF['train']['queries']
    o = pickle.load(open(os.path.join(OUT, 'oof.pkl'), 'rb'))
    assert (o['qid'] == X.qid.values).all() and (o['base'] == base.values).all()
    T = X[base].reset_index(drop=True)
    FL = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(G134.FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        FL[l] = G134.attach_e1(F, l).reset_index(drop=True)
    log('表', len(T), cnt, {l: len(F) for l, F in FL.items()})
    # ---- H と EV1 の「点が在る行」の割合 (型の目印になりうるかの素の数)
    tq = T[T.y.astype(bool).values]
    cue = dict(H=dict(rows_with_e1={ly: float(g.e1_raw.notna().mean()) for ly, g in T.groupby('layer')},
                      truth_in_window={ly: float(g.groupby('qid').e1_raw.apply(lambda s: s.notna().any()).mean()) for ly, g in tq.groupby('layer')},
                      n_q={ly: int(g.qid.nunique()) for ly, g in T.groupby('layer')}))
    # ---- 対照 = 保存の 8 本
    GP, GF = {}, {}

    def put(arm, sd, b, cols, FLa):
        for l, F in FLa.items():
            pr = b.predict(F[cols]); rw = b.predict(F[cols], raw_score=True)
            mids, pos, fire = G134.guard_pos_ids(F.molecule_id.values, F, pr, rw, th)
            for j, t in enumerate(('0', 'q50')):
                GP[(arm, t, sd, l)] = dict(zip(mids, pos[j])); GF[(arm, t, sd, l)] = dict(zip(mids, fire[j]))
    for sd in SEEDS8:
        b = lgb.Booster(model_file=os.path.join(OUT, 'models', f'delta_up1_s{sd}.txt'))
        assert b.current_iteration() == n0
        put('base', sd, b, feats, FL)
    # 同じ器で seed 7 を学び直し、保存の重みと EV1 の順位が一致するか (記録)
    b7 = D.train(T, feats, mv, 7, n0)
    r_new = FT.ranks(FL['ev1'], b7.predict(FL['ev1'][feats]))
    same = np.mean([GP[('base', '0', 7, 'ev1')].get(m, 0) == int(r_new.get(m, 0)) for m in sorted(set(FL['ev1'].molecule_id))])
    log('seed 7 の学び直しと保存の重みの EV1 の順位の一致', round(float(same), 4))
    # ---- stack の腕
    info = {}
    for arm in ARMS:
        Ta = T.assign(stk=stk(T, arm)); Xa = X.assign(stk=stk(X, arm))
        FLa = {l: F.assign(stk=stk(F, arm)) for l, F in FL.items()}
        fa, ma = feats + ['stk'], mv + [0]
        assert np.isfinite(Ta.stk.fillna(0).values).all() and Ta.stk.notna().any() and float(np.nanstd(Ta.stk.values)) > 0
        nb, oof7 = [], np.full(len(X), np.nan)
        for k in range(5):
            bst = D.train(Ta[Ta.f != k], fa, ma, 7, None, V=Ta[Ta.f == k])
            nb.append(int(bst.best_iteration))
            ev = X.index[base & (X.f == k)]
            oof7[ev] = bst.predict(Xa.loc[ev, fa], num_iteration=bst.best_iteration)
        n = int(np.median(nb))
        lay = X[base].drop_duplicates('qid').set_index('qid').layer
        qa = P.qrr(X, pd.Series(oof7, index=X.index), base); qb = P.qrr(X, pd.Series(o['oof'][7][0], index=X.index), base)
        gain = []
        for sd in SEEDS8:
            b = D.train(Ta, fa, ma, sd, n)
            g = b.feature_importance('gain'); gain.append(float(g[-1] / g.sum()))
            put(arm, sd, b, fa, FLa)
        info[arm] = dict(n_trees=n, n_trees_by_fold=nb, n_trees_base=n0, gain_share_stk=float(np.mean(gain)),
                         gain_rank_stk=int((np.argsort(-g) == len(fa) - 1).nonzero()[0][0]) + 1,
                         h_oof_seed7={ly: dict(stack=float(qa[lay.index[lay == ly]].mean()), base=float(qb[lay.index[lay == ly]].mean()),
                                               d=float((qa - qb)[lay.index[lay == ly]].mean())) for ly in W})
        log(arm, 'trees', n, nb, 'gain', round(info[arm]['gain_share_stk'], 4), 'H OOF s7', {ly: round(v['d'], 4) for ly, v in info[arm]['h_oof_seed7'].items()})

    def rr(keys, a, t):
        return np.array([FT.rr([GP[(a, t, sd, l)].get(m, 0) for l, m in keys]) for sd in SEEDS8])

    def ps(keys, a, t):
        return np.array([[GP[(a, t, sd, l)].get(m, 0) for l, m in keys] for sd in SEEDS8])

    def fr(keys, a, t):
        return np.array([[bool(GF[(a, t, sd, l)].get(m, False)) for l, m in keys] for sd in SEEDS8])
    # ---- EV1
    E = FIT.ev1_frame(); E['molecule_id'] = E.molecule_id.astype(str)
    ke = list(zip(E.lane, E.molecule_id)); lay = E.layer.values; src = E.source.values; mid = E.molecule_id.values
    E['d8'] = rr(ke, 'base', '0').mean(0); E['g8'] = rr(ke, 'base', 'q50').mean(0)
    if not SMOKE:
        ref = pd.read_parquet(os.path.join(OUT, 'pred', 'ev1_guard_per_mol.parquet')).set_index('molecule_id')
        assert np.allclose(E.d8.values, ref.d8.reindex(E.molecule_id).values) and np.allclose(E.g8.values, ref.g8.reindex(E.molecule_id).values), \
            'identity control: p134-base の d8・g8 を再現しない'
        log('identity control 通過 (d8・g8 が p134-base と全分子一致)')
    Fe = FL['ev1']; tru = Fe[Fe.y.astype(bool).values]
    v_win = np.isin(mid, list(set(tru[tru.e1_raw.notna()].molecule_id))); v_tab = np.isin(mid, list(set(tru.molecule_id)))
    v_e1ok = np.isin(mid, list(set(tru[tru.e1_rank == 1].molecule_id)))
    cue['EV1'] = dict(rows_with_e1={cc: float(Fe[Fe.molecule_id.isin(mid[lay == cc])].e1_raw.notna().mean()) for cc in W},
                      truth_in_window={cc: float(v_win[lay == cc].mean()) for cc in W})
    strata = {'C2b_win': (lay == 'C2b') & v_win, 'C2b_tab_out': (lay == 'C2b') & v_tab & ~v_win, 'C2b_notab': (lay == 'C2b') & ~v_tab,
              'C1_e1ok': (lay == 'C1') & v_e1ok, 'C1_e1ng': (lay == 'C1') & ~v_e1ok, 'C2a_e1ok': (lay == 'C2a') & v_e1ok, 'C2a_e1ng': (lay == 'C2a') & ~v_e1ok}
    p0 = ps(ke, 'base', '0'); pg = ps(ke, 'base', 'q50'); fb = fr(ke, 'base', 'q50')
    res = dict(prop='PROP-136', stage='設計レビュー 2 巡目 M11 (c): stack の腕の gate 0 (O の点)', smoke=SMOKE, seeds=SEEDS8,
               base='p134-base (δ@up1 の保存の 8 本・EV1 1,571・守り 3 つ・θ q50 の値)', theta_q50=th[1],
               identity=dict(d8_g8='p134-base の ev1_guard_per_mol.parquet と全分子一致' if not SMOKE else 'smoke (省略)',
                             retrain_seed7_same_rank_share=float(same)),
               arms_def=dict(nan='e1_raw、窓の外は欠け', zero='e1_raw、窓の外は 0', rank61='e1_rank、窓の外は 61', gap='e1_gap、窓の外は欠け'),
               cue=cue, fit=info,
               base_levels=dict(delta=dict(D_EV1=FIT.d_ev1(E, 'd8'), cells={cc: float(E.d8[lay == cc].mean()) for cc in W}),
                                delta_guard=dict(D_EV1=FIT.d_ev1(E, 'g8'), cells={cc: float(E.g8[lay == cc].mean()) for cc in W}),
                                strata_n={k: int(v.sum()) for k, v in strata.items()},
                                strata_delta={k: float(E.d8[v].mean()) for k, v in strata.items()},
                                c_top1={k: float((p0 == 1)[:, v].sum(1).mean()) for k, v in strata.items()},
                                overwrite={cc: float(((p0 == 1) & fb)[:, lay == cc].sum(1).mean()) for cc in W},
                                rescue={cc: float(((p0 != 1) & fb & (pg == 1))[:, lay == cc].sum(1).mean()) for cc in W}),
               ev1={}, guards={})

    def contrast(a, b):
        c = J.contrast_v119(E, a, b, FIT.CELLS_EV1, W, NB, BSEED, MP.Boot)
        reps = {cc: J.boot_cell_v119(E.assign(_d=E[a] - E[b]), cc, '_d', FIT.CELLS_EV1, NB, BSEED, MP.Boot)[0] for cc in W}
        sm = J.summ_v117(c['D3']['d'], J.d3_v119(reps, W), tau=0.0)
        return dict(D_EV1=dict(pt=sm['pt'], lo=sm['lo'], hi=sm['hi'], se=sm['se']),
                    cells={cc: dict(pt=c[cc]['d'], lo=c[cc]['lo'], hi=c[cc]['hi'], se=c[cc]['se']) for cc in W})
    for arm in ARMS:
        s0, sg = f's_{arm}', f'sg_{arm}'
        q0 = ps(ke, arm, '0'); qg = ps(ke, arm, 'q50'); fa_ = fr(ke, arm, 'q50')
        per0 = rr(ke, arm, '0'); perb = rr(ke, 'base', '0')
        E[s0] = per0.mean(0); E[sg] = rr(ke, arm, 'q50').mean(0)
        ds = np.array([sum(W[cc] * float((per0[k] - perb[k])[lay == cc].mean()) for cc in W) for k in range(len(SEEDS8))])
        r = dict(
            stack_minus_delta=contrast(s0, 'd8'), tau_seed=float(ds.std(ddof=1) / np.sqrt(len(ds))),
            stackguard_minus_deltaguard=contrast(sg, 'g8'), stack_minus_deltaguard=contrast(s0, 'g8'), stackguard_minus_stack=contrast(sg, s0),
            level=dict(stack=FIT.d_ev1(E, s0), stack_guard=FIT.d_ev1(E, sg)),
            by_source={f'{ly}|{s}': dict(n=int(len(g)), stack_minus_delta=float((g[s0] - g.d8).mean()), stackguard_minus_deltaguard=float((g[sg] - g.g8).mean()))
                       for (ly, s), g in E.groupby(['layer', 'source'])},
            strata={k: dict(n=int(v.sum()), stack_minus_delta=float((E[s0] - E.d8)[v].mean()), stackguard_minus_deltaguard=float((E[sg] - E.g8)[v].mean()),
                            c_top1_base=float((p0 == 1)[:, v].sum(1).mean()), c_top1_stack=float((q0 == 1)[:, v].sum(1).mean()),
                            top1_lost=float(((p0 == 1) & (q0 != 1))[:, v].sum(1).mean()), top1_won=float(((p0 != 1) & (q0 == 1))[:, v].sum(1).mean()))
                    for k, v in strata.items()},
            top1={cc: dict(base=float((p0 == 1)[:, lay == cc].mean()), stack=float((q0 == 1)[:, lay == cc].mean()),
                           base_guard=float((pg == 1)[:, lay == cc].mean()), stack_guard=float((qg == 1)[:, lay == cc].mean())) for cc in W},
            fire_rate=float(fa_.mean()), fire_rate_base=float(fb.mean()),
            overwrite={cc: float(((q0 == 1) & fa_)[:, lay == cc].sum(1).mean()) for cc in W},
            rescue={cc: float(((q0 != 1) & fa_ & (qg == 1))[:, lay == cc].sum(1).mean()) for cc in W},
            # 守りが今救えていない分子 (C の 1 位が誤り・e1 の 1 位は正解・発火しない) を stack が 1 位にした数
            unfired_e1ok_won={cc: float(((p0 != 1) & ~fb & (q0 == 1))[:, (lay == cc) & v_e1ok].sum(1).mean()) for cc in W},
            unfired_e1ok_n={cc: float(((p0 != 1) & ~fb)[:, (lay == cc) & v_e1ok].sum(1).mean()) for cc in W})
        res['ev1'][arm] = r
        log('EV1', arm, 'stack−δ', round(r['stack_minus_delta']['D_EV1']['pt'], 4), {cc: round(r['stack_minus_delta']['cells'][cc]['pt'], 4) for cc in W},
            '| +守り 同士', round(r['stackguard_minus_deltaguard']['D_EV1']['pt'], 4), '| stack−(δ+守り)', round(r['stack_minus_deltaguard']['D_EV1']['pt'], 4))
    # ---- 守り 3 つ (層の平均の水準、記述)
    Gf = FIT.guard_frame(); Gf['molecule_id'] = Gf.molecule_id.astype(str)
    kg = list(zip(Gf.new_lane, Gf.molecule_id))
    gl = Gf.lane.map(lambda l: 'mm2a' if l.startswith('mm2a') else 'mb32' if l == 'mb32' else 'e180').values
    lv = {'delta': rr(kg, 'base', '0').mean(0), 'delta_guard': rr(kg, 'base', 'q50').mean(0)}
    for arm in ARMS:
        lv[f'stack_{arm}'] = rr(kg, arm, '0').mean(0); lv[f'stackguard_{arm}'] = rr(kg, arm, 'q50').mean(0)
    for g in ('mm2a', 'mb32', 'e180'):
        res['guards'][g] = dict(n=int((gl == g).sum()), **{k: float(v[gl == g].mean()) for k, v in lv.items()})
        log('守り', g, {k: round(v, 4) for k, v in res['guards'][g].items()})
    json.dump(res, open(pout, 'w'), indent=1, ensure_ascii=False, default=float)
    log('書いた', pout)


if __name__ == '__main__':
    main()
