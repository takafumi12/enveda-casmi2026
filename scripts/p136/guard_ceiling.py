"""PROP-136 設計レビュー B3: 守りの経路の上限 (gate 0、CPU 数分、学習なし)。

δ の C の 150 列に engine 1 の ranker の点は無く、ranker の学び直しは守りの相手 (e1top = e1_rank == 1) を通してだけ δ に入る。
`p134-base` の保存物 (δ@up1 の先頭 8 本・EV1 と守り 3 つの表・engine 1 自身の窓の点) で、相手を差し替えたときの δ+守り を数える。
  act : 今の相手 (9c′ の 1 位)。ev1_guard_per_mol.parquet の g8 と全分子一致を assert (identity control)
  win : 正解が engine 1 の窓 (上位 60 を表に写した行、e1_raw が在る) に居る分子では相手 = 正解。居ない分子は今の相手のまま
  tab : 正解が δ の表に居る分子では相手 = 正解 (窓の外も含む = 守りの形そのものの天井、ranker では届かない)
θ は今の値 (q50) と ∞ (e が 2 位以下なら必ず上げる)。C の点・表・seed は変えない (列の経路は 0 と置く)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/guard_ceiling.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'p134'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import guard as G134  # noqa: E402  (scripts/p134/guard.py)

FIT, FT = G134.FIT, G134.FT
W, SEEDS8, LANES, OUT = FIT.W, FIT.SEEDS8, FIT.LANES, FIT.OUT
EV = os.path.join(ROOT, 'experiments/evidence/p136-guard-ceiling')
T0 = time.time()


def log(*a):
    print(f'[p136 ceiling {time.time()-T0:.0f}s]', *a, flush=True)


def swap(F, mode):
    """相手を正解に差し替えた e1_rank。戻り (F2, 差し替えた分子の集合)"""
    if mode == 'act':
        return F, set()
    t = F[F.y.astype(bool).values]
    if mode == 'win':
        t = t[t.e1_raw.notna().values]
    # 分子ごとに正解の行を 1 つ (e1_raw の大きい順、無ければ先頭)
    t = t.assign(_r=t.e1_raw.fillna(-np.inf)).sort_values(['molecule_id', '_r'], ascending=[True, False], kind='stable')
    pick = t.groupby('molecule_id', sort=False).head(1).index
    ms = set(F.loc[pick, 'molecule_id'])
    r = F.e1_rank.values.astype(float).copy()
    inm = F.molecule_id.isin(ms).values
    r[inm & (r == 1)] = 2.0
    r[F.index.get_indexer(pick)] = 1.0
    F2 = F.copy(); F2['e1_rank'] = r
    assert (F2[F2.e1_rank == 1].groupby('molecule_id').size().reindex(sorted(ms)) == 1).all()
    return F2, ms


def main():
    import lightgbm as lgb
    RG = json.load(open(os.path.join(G134.EVR, 'guard_rule.json'))); RF = json.load(open(os.path.join(G134.EVR, 'fit_rule.json')))
    GJ = json.load(open(os.path.join(G134.EVR, 'guard.json')))
    grid, TL = RG['theta']['grid'], RG['theta']['labels']
    assert GJ['theta']['sel'] == 'q50'
    th = [0.0, grid[TL.index('q50')], float('inf')]; thn = ['0', 'q50', 'inf']
    feats, n_trees = RF['features'], RF['n_trees']
    models = {sd: lgb.Booster(model_file=os.path.join(OUT, 'models', f'delta_up1_s{sd}.txt')) for sd in SEEDS8}
    assert all(b.current_iteration() == n_trees for b in models.values())
    FL = {}
    for l in LANES:
        F = pd.read_parquet(os.path.join(G134.FEAT, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        FL[l] = G134.attach_e1(F, l).reset_index(drop=True)
    MODES = ('act', 'win', 'tab')
    GP, GF, SW, C1ok = {}, {}, {}, {}
    for l, F in FL.items():
        FS = {md: swap(F, md) for md in MODES}
        for md in MODES:
            SW[(md, l)] = FS[md][1]
        for sd, b in models.items():
            pr = b.predict(F[feats]); rw = b.predict(F[feats], raw_score=True)
            for md in MODES:
                mids, pos, fire = G134.guard_pos_ids(F.molecule_id.values, FS[md][0], pr, rw, th)
                for j, t in enumerate(thn):
                    GP[(md, t, sd, l)] = dict(zip(mids, pos[j])); GF[(md, t, sd, l)] = dict(zip(mids, fire[j]))
        log(l, len(F), {md: len(SW[(md, l)]) for md in MODES})

    def rr(keys, md, t):
        return np.array([FT.rr([GP[(md, t, sd, l)].get(m, 0) for l, m in keys]) for sd in SEEDS8])

    def fr(keys, md, t):
        return np.array([[bool(GF[(md, t, sd, l)].get(m, False)) for l, m in keys] for sd in SEEDS8])

    def ps(keys, md, t):
        return np.array([[GP[(md, t, sd, l)].get(m, 0) for l, m in keys] for sd in SEEDS8])
    # ---- EV1
    E = FIT.ev1_frame(); E['molecule_id'] = E.molecule_id.astype(str)
    ke = list(zip(E.lane, E.molecule_id)); lay = E.layer.values
    E['d8'] = rr(ke, 'act', '0').mean(0)
    ref = pd.read_parquet(os.path.join(OUT, 'pred', 'ev1_guard_per_mol.parquet')).set_index('molecule_id')
    E['act_q50'] = rr(ke, 'act', 'q50').mean(0)
    assert np.allclose(E.d8.values, ref.d8.reindex(E.molecule_id).values) and np.allclose(E.act_q50.values, ref.g8.reindex(E.molecule_id).values), \
        'identity control: p134-base の d8・g8 を再現しない'
    log('identity control 通過 (d8・g8 が p134-base と全分子一致)')
    Fe = FL['ev1']
    tru = Fe[Fe.y.astype(bool).values]
    e1ok = set(tru[tru.e1_rank == 1].molecule_id); inwin = set(tru[tru.e1_raw.notna()].molecule_id); intab = set(tru.molecule_id)
    has_e = set(Fe[Fe.e1_rank == 1].molecule_id)
    p0 = ps(ke, 'act', '0'); fa = fr(ke, 'act', 'q50')
    mid = E.molecule_id.values
    v_e1ok = np.isin(mid, list(e1ok)); v_win = np.isin(mid, list(inwin)); v_tab = np.isin(mid, list(intab)); v_has = np.isin(mid, list(has_e))
    res = dict(prop='PROP-136', stage='設計レビュー B3: 守りの経路の上限 (gate 0)', base='p134-base (δ@up1 の先頭 8 本・EV1 1,571・守り 3 つ・θ q50)',
               theta=dict(q50=th[1]), identity_control='d8・g8 が ev1_guard_per_mol.parquet と全分子一致',
               modes=dict(act='今の相手 (9c′ の 1 位)', win='正解が engine 1 の窓に居れば相手 = 正解', tab='正解が δ の表に居れば相手 = 正解 (窓の外も、ranker では届かない天井)'),
               counts={}, ev1={}, guards={})
    for cc in W:
        k = lay == cc
        cw = (p0 != 1)   # C の 1 位が誤り (seed ごと)
        res['counts'][cc] = dict(
            n=int(k.sum()), e_exists=int((k & v_has).sum()), e1top_correct=int((k & v_e1ok).sum()), truth_in_window=int((k & v_win).sum()),
            truth_in_table=int((k & v_tab).sum()), c_top1_correct=float((p0 == 1)[:, k].sum(1).mean()), fire_act=float(fa[:, k].sum(1).mean()),
            # 相手の伸びしろ: C の 1 位が誤りで、正解が窓に居るが e1 の 1 位でない
            cwrong_win_e1wrong=float((cw & (k & v_win & ~v_e1ok))[:, :].sum(1).mean()),
            cwrong_win_e1wrong_fired=float((cw & fa & (k & v_win & ~v_e1ok)).sum(1).mean()),
            cwrong_e1ok_notfired=float((cw & ~fa & (k & v_e1ok)).sum(1).mean()),
            cright_fired_e1wrong=float(((p0 == 1) & fa & (k & ~v_e1ok)).sum(1).mean()),
            cwrong_tab_notwin=float((cw & (k & v_tab & ~v_win)).sum(1).mean()))
    for md in MODES:
        for t in ('q50', 'inf'):
            nm = f'{md}_{t}'
            E[nm] = rr(ke, md, t).mean(0)
            f_ = fr(ke, md, t)
            res['ev1'][nm] = dict(D_EV1=FIT.d_ev1(E, nm), minus_delta=FIT.d_ev1(E, nm) - FIT.d_ev1(E, 'd8'),
                                  minus_act_q50=FIT.d_ev1(E, nm) - FIT.d_ev1(E, 'act_q50'),
                                  cells={cc: dict(level=float(E.loc[lay == cc, nm].mean()), minus_act_q50=float((E[nm] - E.act_q50)[lay == cc].mean()))
                                         for cc in W},
                                  fire_rate=float(f_.mean()), top1={cc: float((ps(ke, md, t) == 1)[:, lay == cc].mean()) for cc in W})
            log('EV1', nm, round(res['ev1'][nm]['D_EV1'], 4), 'Δ act', round(res['ev1'][nm]['minus_act_q50'], 4),
                {cc: round(res['ev1'][nm]['cells'][cc]['minus_act_q50'], 4) for cc in W})
    res['ev1']['delta'] = dict(D_EV1=FIT.d_ev1(E, 'd8'), top1={cc: float((p0 == 1)[:, lay == cc].mean()) for cc in W})
    # e1 の 1 位の正答率 (層ごと) と、正答率を p まで上げたときの線形の内挿 (差し替える分子を伸びしろの中から一様に選ぶ期待値)
    res['e1_top1_acc'] = {cc: dict(act=float(v_e1ok[lay == cc].mean()), win_ceiling=float(v_win[lay == cc].mean())) for cc in W}
    # 換算 [仮]: 手元 → LB は同じ対 (守りの on/off) の実測の比。δ 0.361 → δ+守り 0.372 (submission-p128d-lb・p128g-lb、LB 1 対) ÷ 手元 +0.0279 (p134-base)
    lb_ratio = (0.372 - 0.361) / GJ['ev1']['q50']['diff']['pt']
    room = {cc: res['e1_top1_acc'][cc]['win_ceiling'] - res['e1_top1_acc'][cc]['act'] for cc in W}
    up = res['ev1']['win_q50']['minus_act_q50']; up_inf = res['ev1']['win_inf']['minus_act_q50']
    res['transfer'] = dict(
        lb_per_hand=lb_ratio, src='(0.372 − 0.361) ÷ p134-base の δ+守り − δ の D_EV1。LB 1 対 (SE ~0.01) なので比は 0〜0.8 の幅で読む [仮]',
        room_e1_top1=room,
        fired_share_of_room={cc: res['counts'][cc]['cwrong_win_e1wrong_fired'] / max(res['counts'][cc]['cwrong_win_e1wrong'], 1e-9) for cc in W},
        ceiling=dict(q50=dict(D_EV1=up, LB=up * lb_ratio), inf=dict(D_EV1=up_inf, LB=up_inf * lb_ratio)),
        scenario={str(f): dict(D_EV1_q50=f * up, LB_q50=f * up * lb_ratio,
                               e1_top1={cc: res['e1_top1_acc'][cc]['act'] + f * room[cc] for cc in W}) for f in (0.1, 0.18, 0.25, 0.5, 1.0)},
        note='f = 伸びしろ (正解が窓に居るのに e1 の 1 位でない分子) のうち直る割合。直る分子を伸びしろから一様に選ぶ期待値 = 上限 × f (分子ごとに独立なので線形)。'
             'ceiling の inf は相手が窓の中で完全なときに θ を ∞ まで広げた外側の値 (θ は H の OOF で選ぶ規則なので、相手が良くなれば q50 より広い θ が選ばれうる)')
    # ---- 守り 3 つ (層の平均の水準、記述)
    Gf = FIT.guard_frame(); Gf['molecule_id'] = Gf.molecule_id.astype(str)
    kg = list(zip(Gf.new_lane, Gf.molecule_id))
    gl = Gf.lane.map(lambda l: 'mm2a' if l.startswith('mm2a') else 'mb32' if l == 'mb32' else 'e180').values
    lv = {'delta': rr(kg, 'act', '0').mean(0)}
    for md in MODES:
        for t in ('q50', 'inf'):
            lv[f'{md}_{t}'] = rr(kg, md, t).mean(0)
    for g in ('mm2a', 'mb32', 'e180'):
        res['guards'][g] = dict(n=int((gl == g).sum()), **{k: float(v[gl == g].mean()) for k, v in lv.items()})
        log('守り', g, {k: round(v, 4) for k, v in res['guards'][g].items()})
    json.dump(res, open(os.path.join(EV, 'ceiling.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('書いた', os.path.join(EV, 'ceiling.json'))


if __name__ == '__main__':
    main()
