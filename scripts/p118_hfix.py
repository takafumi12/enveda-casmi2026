"""PROP-118 の考察の記述 (考察レビュー R4・R2、判定は変えない)。.venv。

R4: H 組の割りの (a) を全 H の (a) と同じ本数 (seed ごとの n_a = 48・54・48・53) に固定した binary で学び直し、
    X (b・c・d・d2、preds の 4 seed 平均) − a_fix の D3_H と、Δ_F = ½·D3_T (score.json のまま) + ½·D3_H を出す。
    学習は p118_score.py と同じ関数 (fold_Q・train_table・prm・dsets)、早期停止なしで n_a 本だけ。
R2: E180 C2b で X だけが上位 n に持つ分子が b・c・d2 で同じ集合か (preds の点で在否を取り直す)。
出力: experiments/evidence/p118-an/hfix.json
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p118_score as M  # noqa: E402

S = M.S
EVO = os.path.join(M.ROOT, 'experiments/evidence/p118-an')


def main():
    import lightgbm as lgb
    sc = json.load(open(os.path.join(M.ROOT, 'experiments/evidence/p118-s1/score.json')))
    NA = {int(s): v['n_a'] for s, v in sc['trees']['T'].items()}
    assert sorted(NA) == M.SEEDS4, NA
    Q, _ = S.h_queries()
    PH = M.panels_H(Q)
    HT = {l: M.load_lane_tagged(l)[0] for l in ('h', 'h_c1')}
    afix = {l: {sd: np.full(len(T), np.nan, np.float32) for sd in M.SEEDS4} for l, T in HT.items()}
    for k in range(5):
        Qk, evq = M.fold_Q(Q, k)
        Xk, _ = M.train_table(Qk)
        evm = set(evq.molecule_id)
        rows = {l: np.where(HT[l].molecule_id.isin(evm).values)[0] for l in HT}
        tr = Xk[~Xk.valid]
        for sd in M.SEEDS4:
            p = M.prm('binary', sd); p.pop('eval_at', None); p['metric'] = 'binary_logloss'
            dtr = lgb.Dataset(tr[M.FEATS], tr.y.astype(int), weight=tr['w'])
            bst = lgb.train(p, dtr, num_boost_round=NA[sd])
            for l, T in HT.items():
                if len(rows[l]):
                    afix[l][sd][rows[l]] = bst.predict(T.iloc[rows[l]][M.FEATS])
            M.log('fold', k, 'seed', sd, 'n', NA[sd])
    PHl = {l: PH[PH.pan == l] for l in HT}
    IN = {}
    sc_arm = {}
    for l, T in HT.items():
        a = np.mean([afix[l][sd] for sd in M.SEEDS4], 0)
        assert not np.isnan(a).any(), l
        pr = pd.read_parquet(os.path.join(M.OUT, 'preds', f'{l}.parquet'))
        assert (pr.molecule_id.values == T.molecule_id.values).all() and (pr.key.values == T.key.values).all(), l
        sc_arm[l] = dict(a_fix=a, **{x: pr[x].values for x in ('a', 'b', 'c', 'd', 'd2')})
    for x in ('a_fix', 'a', 'b', 'c', 'd', 'd2'):
        IN[x] = np.r_[M.inset_rows(HT['h'], M.bnd(HT['h']), PHl['h'], sc_arm['h'][x]),
                      M.inset_rows(HT['h_c1'], M.bnd(HT['h_c1']), PHl['h_c1'], sc_arm['h_c1'][x])]
    P = pd.concat([PHl['h'], PHl['h_c1']], ignore_index=True)
    bH = S.Boot(P.cl.values, P.lay.values, M.BSEED['H'])
    mC1 = (P.pan == 'h_c1').values; mA = (P.layer == 'C2a').values; mB = (P.layer == 'C2b').values
    out = dict(n_a_by_seed=NA, H={}, note='記述 (考察レビュー R4)。判定の行は p118-s1 のまま')
    for x in ('a', 'b', 'c', 'd', 'd2'):
        v = IN[x].astype(float) - IN['a_fix']
        g = (bH.G(v, mC1), bH.G(v, mA), bH.G(v, mB))
        d = S.d3(*g)
        o = dict(D3_H=S.summ(*d), G_C1=S.summ(*g[0]), G_C2a=S.summ(*g[1]), G_C2b=S.summ(*g[2]),
                 n_x_only=int((IN[x] & ~IN['a_fix']).sum()), n_afix_only=int((~IN[x] & IN['a_fix']).sum()))
        if x != 'a':
            t = sc['arms'][x]['D3_T']['pt']
            o['D3_T_from_s1'] = t
            o['Delta_F_pt'] = 0.5 * t + 0.5 * o['D3_H']['pt']
        out['H'][f'{x}-a_fix'] = o
    # R2: E180 C2b の X だけの分子
    D = S.load_judge(list(S.E180))
    d = D['e180']; T = d['T']; br = M.bnd(T)
    PE = d['P']
    pr = pd.concat([pd.read_parquet(os.path.join(M.OUT, 'preds', f'{ln}.parquet')) for ln in S.E180], ignore_index=True)
    assert len(pr) == len(T) and (pr.molecule_id.values == T.molecule_id.values).all(), 'e180 の並び'
    ins = {x: M.inset_rows(T, br, PE, pr[x].values) for x in ('a', 'b', 'c', 'd', 'd2')}
    xo = {x: sorted(PE.molecule_id.values[ins[x] & ~ins['a']].tolist()) for x in ('b', 'c', 'd', 'd2')}
    ao = {x: sorted(PE.molecule_id.values[~ins[x] & ins['a']].tolist()) for x in ('b', 'c', 'd', 'd2')}
    out['R2_e180'] = dict(x_only_n={x: len(v) for x, v in xo.items()}, a_only_n={x: len(v) for x, v in ao.items()},
                          bc_same=xo['b'] == xo['c'], c_d2_same=xo['c'] == xo['d2'],
                          inter_bcd2=len(set(xo['b']) & set(xo['c']) & set(xo['d2'])), d_in_c=len(set(xo['d']) & set(xo['c'])))
    os.makedirs(EVO, exist_ok=True)
    json.dump(out, open(os.path.join(EVO, 'hfix.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: (v if k != 'H' else {a: dict(D3_H=w['D3_H'], dF=w.get('Delta_F_pt'), G_C2b=w['G_C2b']['pt'], G_C1=w['G_C1']['pt'], G_C2a=w['G_C2a']['pt'], xo=w['n_x_only'], ao=w['n_afix_only']) for a, w in v.items()}) for k, v in out.items()}, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
