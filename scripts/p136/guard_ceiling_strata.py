"""PROP-136 設計レビュー 2 巡目 M12: 守りの経路の上限を源と損の側で層別に置き直す (CPU 数分、学習なし)。

`scripts/p136/guard_ceiling.py` (`p136-guard-ceiling`) と同じ器 (δ@up1 の保存の 8 本・EV1・θ q50 の値、C・表・seed は固定) で、相手 (e1 の 1 位) の差し替えを足す。
  win   : 正解が engine 1 の窓に居る分子は相手 = 正解 (前回の上限、照合用)
  win3  : そのうち正解の e1 の順位が 2〜3 の分子だけ相手 = 正解 (惜しい分子 = 学び直しで実際に直りやすい層)
  r2    : 全分子で相手を「表の上で e1 の次の順位の行」に替える (学び直しの揺れで 1 位が入れ替わる分子の代役)。
          e1 の 1 位が正解の分子では救いを壊す側、正解が窓の外の C2b では上書きが動く側の読み
読み  : 源 (np_examples / 他) × 層ごとの差、伸びしろのうち今の θ で発火している割合 (全体と 2〜3 位)、r2 の損を「今 e1 が正解の分子」と
        「C2b で正解が窓の外」に分けた値と上書き数。揺れの割合 p (§2.4 の見込み 5〜10%) を掛けると損の見込みになる (分子ごとに独立なので線形)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/guard_ceiling_strata.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'p134')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import guard as G134  # noqa: E402
import guard_ceiling as GC  # noqa: E402

FIT, FT = G134.FIT, G134.FT
W, SEEDS8, OUT = FIT.W, FIT.SEEDS8, FIT.OUT
EV = os.path.join(ROOT, 'experiments/evidence/p136-guard-ceiling-strata')
T0 = time.time()


def log(*a):
    print(f'[p136 strata {time.time()-T0:.0f}s]', *a, flush=True)


def repoint(F, pick):
    """pick の行を相手 (e1_rank = 1) にし、元の 1 位を 2 に下げる"""
    ms = set(F.loc[pick, 'molecule_id'])
    r = F.e1_rank.values.astype(float).copy()
    r[F.molecule_id.isin(ms).values & (r == 1)] = 2.0
    r[F.index.get_indexer(pick)] = 1.0
    F2 = F.copy(); F2['e1_rank'] = r
    assert (F2[F2.e1_rank == 1].groupby('molecule_id').size().reindex(sorted(ms)) == 1).all()
    return F2, ms


def main():
    import lightgbm as lgb
    os.makedirs(EV, exist_ok=True)
    RG = json.load(open(os.path.join(G134.EVR, 'guard_rule.json'))); RF = json.load(open(os.path.join(G134.EVR, 'fit_rule.json')))
    th = [0.0, RG['theta']['grid'][RG['theta']['labels'].index('q50')]]
    feats, n_trees = RF['features'], RF['n_trees']
    models = {sd: lgb.Booster(model_file=os.path.join(OUT, 'models', f'delta_up1_s{sd}.txt')) for sd in SEEDS8}
    assert all(b.current_iteration() == n_trees for b in models.values())
    F = pd.read_parquet(os.path.join(G134.FEAT, 'ev1.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
    F = G134.attach_e1(F, 'ev1').reset_index(drop=True)
    tru = F[F.y.astype(bool).values]
    best = tru.assign(_r=tru.e1_rank.fillna(np.inf)).sort_values(['molecule_id', '_r'], kind='stable').groupby('molecule_id', sort=False).head(1)
    trank = best.set_index('molecule_id')._r                       # 正解の e1 の順位 (窓の外 = inf)
    FS = {'act': (F, set()), 'win': GC.swap(F, 'win')}
    FS['win3'] = repoint(F, best.index[(best._r >= 2) & (best._r <= 3)])
    nx = F[F.e1_rank > 1].sort_values(['molecule_id', 'e1_rank'], kind='stable').groupby('molecule_id', sort=False).head(1).index
    FS['r2'] = repoint(F, nx)
    MODES = list(FS)
    GP, GF = {}, {}
    for sd, b in models.items():
        pr = b.predict(F[feats]); rw = b.predict(F[feats], raw_score=True)
        for md in MODES:
            mids, pos, fire = G134.guard_pos_ids(F.molecule_id.values, FS[md][0], pr, rw, th)
            for j, t in enumerate(('0', 'q50')):
                GP[(md, t, sd)] = dict(zip(mids, pos[j])); GF[(md, t, sd)] = dict(zip(mids, fire[j]))
    E = FIT.ev1_frame(); E['molecule_id'] = E.molecule_id.astype(str)
    mid, lay, src = E.molecule_id.values, E.layer.values, E.source.values

    def ps(md, t):
        return np.array([[GP[(md, t, sd)].get(m, 0) for m in mid] for sd in SEEDS8])

    def fr(md, t):
        return np.array([[bool(GF[(md, t, sd)].get(m, False)) for m in mid] for sd in SEEDS8])
    E['d8'] = FT.rr(ps('act', '0')).mean(0)
    for md in MODES:
        E[md] = FT.rr(ps(md, 'q50')).mean(0)
    ref = pd.read_parquet(os.path.join(OUT, 'pred', 'ev1_guard_per_mol.parquet')).set_index('molecule_id')
    assert np.allclose(E.d8.values, ref.d8.reindex(mid).values) and np.allclose(E.act.values, ref.g8.reindex(mid).values), 'identity control'
    C0 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-guard-ceiling/ceiling.json')))
    up = FIT.d_ev1(E, 'win') - FIT.d_ev1(E, 'act')
    assert abs(up - C0['ev1']['win_q50']['minus_act_q50']) < 1e-9, '前回の上限 (win_q50) を再現しない'
    log('identity control 通過 (d8・g8・win_q50 が前回と一致)', round(up, 4))
    tr = trank.reindex(mid).values                                  # 表に正解が無い分子は NaN
    v_e1ok = tr == 1; v_23 = (tr >= 2) & (tr <= 3); v_4p = (tr >= 4) & np.isfinite(tr); v_out = ~np.isfinite(tr) | np.isnan(tr)
    p0 = ps('act', '0'); pa = ps('act', 'q50'); fa = fr('act', 'q50')
    cw = p0 != 1
    w_lay = np.array([W[c] for c in lay]); n_lay = np.array([(lay == c).sum() for c in lay])
    contrib = w_lay / n_lay                                          # 分子 1 つの RR の差が D_EV1 に入る重み

    def dsum(col, mask):
        return float(((E[col] - E.act).values * contrib)[mask].sum())
    res = dict(prop='PROP-136', stage='設計レビュー 2 巡目 M12: 守りの経路の上限の層別', base='p134-base (δ@up1 の先頭 8 本・EV1 1,571・θ q50 の値)',
               identity_control='d8・g8 が p134-base と全分子一致、win_q50 − act_q50 が p136-guard-ceiling と一致', theta_q50=th[1],
               modes=dict(win='正解が窓に居れば相手 = 正解', win3='正解の e1 の順位が 2〜3 の分子だけ相手 = 正解', r2='全分子で相手を e1 の次の順位の行に'),
               D_EV1={md: FIT.d_ev1(E, md) - FIT.d_ev1(E, 'act') for md in MODES if md != 'act'})
    # ---- (a) 惜しい分子 (正解の e1 の順位 2〜3)
    res['truth_e1_rank'] = {cc: dict(n=int((lay == cc).sum()), r1=int(((lay == cc) & v_e1ok).sum()), r2_3=int(((lay == cc) & v_23).sum()),
                                     r4_60=int(((lay == cc) & v_4p).sum()), out=int(((lay == cc) & v_out).sum())) for cc in W}
    res['room'] = {}
    for nm, v in (('r2_3', v_23), ('r4_60', v_4p)):
        res['room'][nm] = {cc: dict(
            n=int(((lay == cc) & v).sum()), cwrong=float((cw & ((lay == cc) & v))[:].sum(1).mean()),
            cwrong_fired=float((cw & fa & ((lay == cc) & v)).sum(1).mean()),
            win_minus_act=float((E.win - E.act)[(lay == cc) & v].mean()) if ((lay == cc) & v).any() else 0.0,
            D_EV1_part=dsum('win', (lay == cc) & v)) for cc in W}
        for cc in W:
            d = res['room'][nm][cc]; d['fired_share'] = d['cwrong_fired'] / max(d['cwrong'], 1e-9)
    res['win3_cells'] = {cc: float((E.win3 - E.act)[lay == cc].mean()) for cc in W}
    # ---- (b) 源ごと
    res['by_source'] = {}
    for (ly, s), g in E.groupby(['layer', 'source']):
        k = (lay == ly) & (src == s)
        res['by_source'][f'{ly}|{s}'] = dict(
            n=int(k.sum()), e1top_correct=float(v_e1ok[k].mean()), truth_r2_3=float(v_23[k].mean()), truth_out=float(v_out[k].mean()),
            guard_now=float((E.act - E.d8)[k].mean()), win_minus_act=float((E.win - E.act)[k].mean()), win3_minus_act=float((E.win3 - E.act)[k].mean()),
            D_EV1_part_win=dsum('win', k), D_EV1_part_win3=dsum('win3', k), fire_rate=float(fa[:, k].mean()),
            r2_minus_act=float((E.r2 - E.act)[k].mean()), D_EV1_part_r2=dsum('r2', k))
    npx = (src == 'np_examples')
    res['split_npex'] = dict(win=dict(np_examples=dsum('win', npx), other=dsum('win', ~npx)), win3=dict(np_examples=dsum('win3', npx), other=dsum('win3', ~npx)),
                             note='D_EV1 の差への寄与の和 (np_examples は EV1 の C1 の 241 分子)。R_m は np_examples を模擬の問いに持てないので、'
                                  '手元で (i) が届くのは other の側だけ')
    # ---- (c) 損の側: 相手が次の順位に入れ替わる (揺れの代役)
    pr2 = ps('r2', 'q50'); f2 = fr('r2', 'q50')
    loss = {}
    for nm, v in (('e1ok', v_e1ok), ('truth_r2_3', v_23), ('truth_r4_60', v_4p), ('truth_out', v_out)):
        loss[nm] = {cc: dict(n=int(((lay == cc) & v).sum()), r2_minus_act=float((E.r2 - E.act)[(lay == cc) & v].mean()) if ((lay == cc) & v).any() else 0.0,
                             D_EV1_part=dsum('r2', (lay == cc) & v),
                             overwrite_act=float(((p0 == 1) & fa)[:, (lay == cc) & v].sum(1).mean()),
                             overwrite_r2=float(((p0 == 1) & f2)[:, (lay == cc) & v].sum(1).mean()),
                             rescue_act=float(((p0 != 1) & fa & (pa == 1))[:, (lay == cc) & v].sum(1).mean()),
                             rescue_r2=float(((p0 != 1) & f2 & (pr2 == 1))[:, (lay == cc) & v].sum(1).mean()),
                             fire_act=float(fa[:, (lay == cc) & v].sum(1).mean()), fire_r2=float(f2[:, (lay == cc) & v].sum(1).mean()),
                             c_top1=float((p0 == 1)[:, (lay == cc) & v].sum(1).mean())) for cc in W}
    res['loss_r2'] = loss
    tot = FIT.d_ev1(E, 'r2') - FIT.d_ev1(E, 'act')
    res['loss_r2_total'] = dict(D_EV1=tot, by_group={nm: float(sum(v[cc]['D_EV1_part'] for cc in W)) for nm, v in loss.items()},
                                expected={str(p): p * tot for p in (0.05, 0.10, 0.20)},
                                note='全分子で相手を次の順位に替えた差 × 揺れで 1 位が替わる分子の割合 p (分子ごとに独立なので線形)。'
                                     '次の順位への入れ替わりは「正解 → 誤り」と「誤り → 正解 (2 位が正解の分子)」の両方を含む')
    # 対称な揺れの純の読み: 1 位と 2 位が入れ替わる分子が p あるとき、得 = truth_r2 の分子、損 = e1ok の分子
    v_2 = tr == 2
    res['swap12'] = dict(n_truth_r2={cc: int(((lay == cc) & v_2).sum()) for cc in W},
                         gain_truth_r2=float(dsum('r2', v_2)), loss_e1ok=float(dsum('r2', v_e1ok)), other=float(tot - dsum('r2', v_2) - dsum('r2', v_e1ok)))
    json.dump(res, open(os.path.join(EV, 'strata.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('D_EV1', {k: round(v, 4) for k, v in res['D_EV1'].items()})
    log('win の源', res['split_npex'])
    log('r2 の損', {k: round(v, 4) for k, v in res['loss_r2_total']['by_group'].items()}, res['swap12'])
    log('書いた', os.path.join(EV, 'strata.json'))


if __name__ == '__main__':
    main()
