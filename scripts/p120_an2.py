"""PROP-120 考察レビュー 1 巡の反映 (.venv、CPU): lib の帯で C2b の得と C1 の損を同じ軸に並べる (B1・R6)、library の順の MRR (R4)、
h_c1 を lib の最大 ≥ 0.99 で分ける (R2)、問い単位の特徴の分布を学習の層と lane で並べる (R3)、半分を超える seed で動いた分子の数 (m1)、
β_allow − β_deny の層ごとの内訳 (B3)、帯の中の r の腕 (R5)。学習はしない (p120-s1 の ranks.pkl・per_mol.parquet と feat を読む)。
出力: experiments/evidence/p120-an/an2.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p120_an2.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p120-an')
BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
LBL = ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95']
LANES = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2', 'e180_400', 'mb32']


def qfeat(F):
    """問い単位の特徴: lib の最大・e1_raw の最大・e1 の点の本数・nref の最大・正解の lib"""
    g = F.groupby('molecule_id')
    Q = pd.DataFrame(dict(lmax=g.lib.max(), e1max=g.e1_raw.max(), n_e1=g.e1_raw.count(), nrefmax=g.nref.max()))
    t = F[F.y].drop_duplicates('molecule_id').set_index('molecule_id')
    Q['t_lib'] = t.lib.reindex(Q.index); Q['t_pc'] = t.pc_rank.notna().reindex(Q.index)
    return Q.reset_index()


def main():
    out = {}
    P = pd.read_parquet(os.path.join(FT.PRED, 'per_mol.parquet'))
    rk = pickle.load(open(os.path.join(FT.PRED, 'ranks.pkl'), 'rb'))
    FL = {l: pd.read_parquet(os.path.join(FT.FEAT, f'{l}.parquet')) for l in LANES + ['h', 'h_c1']}
    Q = pd.concat([qfeat(FL[l]).assign(lane=l) for l in LANES])
    M = P.merge(Q, on=['lane', 'molecule_id'], how='left')
    assert M[M.layer != 'C3'].lmax.notna().all(), 'feat に居ない分子'
    M['d'] = M.beta_allow - M.base
    M['grp'] = np.where(M.lane.str.startswith('mm2a'), 'mm2a_C1', np.where(M.lane == 'jnp_c1', 'jnp_c1',
                        np.where(M.layer == 'C2b', 'C2b', np.where(M.lane == 'mb32', 'mb32_C2a', 'other'))))
    M['bin'] = pd.cut(M.lmax.fillna(0), BINS, labels=LBL)
    # (B1・R6) lib の帯
    band = {}
    for k, g in M[M.grp != 'other'].groupby('grp'):
        tot = float(g.d.sum())
        band[k] = {}
        for b, gg in g.groupby('bin', observed=True):
            band[k][str(b)] = dict(n=int(len(gg)), d_mean=float(gg.d.mean()), d_sum=float(gg.d.sum()), share_of_sum=float(gg.d.sum() / tot) if tot else None,
                                   v5=float(gg.base.mean()), beta_allow=float(gg.beta_allow.mean()), r08=float(gg.beta_allow_r08.mean()),
                                   beta_deny=float(gg.beta_deny.mean()), truth_lib_med=float(gg.t_lib.median()) if gg.t_lib.notna().any() else None,
                                   truth_pc_frac=float(gg.t_pc.mean()) if gg.t_pc.notna().any() else None)
        g7 = g[g.lmax.fillna(0) >= 0.7]
        band[k]['lmax_ge07'] = dict(n=int(len(g7)), n_all=int(len(g)), d_sum=float(g7.d.sum()), d_sum_all=tot,
                                    v5=float(g7.base.mean()) if len(g7) else None, beta_allow=float(g7.beta_allow.mean()) if len(g7) else None,
                                    r08=float(g7.beta_allow_r08.mean()) if len(g7) else None)
    out['band'] = band
    # (R4) library の順の MRR
    lo = {}
    for l in ['mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'h_c1']:
        F = FL[l]
        o = F.lib.values * 1e6 + F.fz.values.clip(-1e5, 1e5) / 1e5
        t = FT.ranks(F, o); mids = F.molecule_id.unique()
        lo[l] = float(FT.rr(pd.Series(t).reindex(mids).fillna(0).values).mean())
    lo['mm2a_mean'] = float(np.mean([lo[f'mm2a_{i}'] for i in range(3)]))
    lo['v5_mm2a'] = float(P[P.lane.str.startswith('mm2a')].base.mean())
    out['lib_order_mrr'] = lo
    # (R2) h_c1 を lib の最大 ≥ 0.99 で分ける
    Hq = qfeat(FL['h_c1']); F = FL['h_c1']
    t = F[F.y].drop_duplicates('molecule_id').set_index('molecule_id')
    Hq['t_librank1'] = (t.lib_rank == 1).reindex(Hq.molecule_id).values
    X, base, cnt = FT.h_table()
    used = set(X[base & ~X.gen51 & (X.lane == 'h_c1')].molecule_id)
    out['h_c1_split'] = {}
    for nm, s in (('lmax_ge099', Hq.lmax >= 0.99), ('lmax_lt099', Hq.lmax < 0.99)):
        g = Hq[s]
        out['h_c1_split'][nm] = dict(n=int(len(g)), n_train_main=int(g.molecule_id.isin(used).sum()), truth_lib_med=float(g.t_lib.median()),
                                     truth_librank1=float(np.nanmean(g.t_librank1.astype(float))))
    # (R3) 問い単位の特徴の分布: 学習の層 (h・h_c1、主の学習の問い) と lane
    qd = {}
    T = X[base & ~X.gen51]
    for ly, g in T.groupby('layer'):
        Fq = qfeat(g)
        qd[f'H:{ly}'] = {c: float(Fq[c].median()) for c in ('lmax', 'e1max', 'n_e1', 'nrefmax')} | dict(n=int(len(Fq)))
    for k, g in M[M.grp != 'other'].groupby('grp'):
        qd[f'lane:{k}'] = {c: float(g[c].median()) for c in ('lmax', 'e1max', 'n_e1', 'nrefmax')} | dict(n=int(len(g)))
    out['query_feat_median'] = qd
    # (m1) 半分を超える seed で動いた分子の数
    key = list(zip(P.lane, P.molecule_id))
    rb = pd.read_parquet(os.path.join(FT.PR, 'p119/s1_per_mol_final.parquet'))
    rb = dict(zip(zip(rb.lane, rb.molecule_id), rb.base))
    per = np.array([FT.rr([rk[('beta_allow', sd)].get(k, 0) for k in key]) for sd in FT.SEEDS8])
    b = np.array([rb[k] for k in key])
    up = ((per - b) > 1e-9).sum(0) > 4; dn = ((per - b) < -1e-9).sum(0) > 4
    out['moved_majority_seed'] = {k: dict(up=int(up[(M.grp == k).values].sum()), down=int(dn[(M.grp == k).values].sum()))
                                  for k in ('mm2a_C1', 'jnp_c1', 'C2b', 'mb32_C2a')}
    # (B3) β_allow − β_deny の層ごと
    W = {'mm2a_C1': 0.2, 'mb32_C2a': 0.3, 'C2b': 0.3}
    out['allow_minus_deny'] = {k: dict(d=float((M[M.grp == k].beta_allow - M[M.grp == k].beta_deny).mean()),
                                       d3_part=W[k] * float((M[M.grp == k].beta_allow - M[M.grp == k].beta_deny).mean())) for k in W}
    out['beta_deny_mm2a'] = float(M[M.grp == 'mm2a_C1'].beta_deny.mean())
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'an2.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(out, ensure_ascii=False, default=float, indent=0)[:6000])


if __name__ == '__main__':
    main()
