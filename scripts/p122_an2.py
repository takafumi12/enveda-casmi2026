"""PROP-122 考察レビュー 1 巡の検証 (.venv、CPU、学習なし、~1 分): p122-an の移植の層の選び方と腕の間の差を確かめる。
  (1) 移植の層の検証: 「MM2-A のマスごとの Δ (− lib の順) × 移植先のマスの構成」を、実測のある組 (β′: MM2-A → J-c1np・MM2-A → jnp_c1、
      v5: MM2-A → jnp_c1) で当てられるかを、層 = 4 マス (cell)・正解の lib の帯 (tb)・正解の e1_raw の帯 (eb)・cell × eb・tb × eb で並べる
      (分子の bootstrap 1,000、移植元と移植先の両方を引き直す)。当てられた層で v5 相当の J-c1np − lib の順を出す
  (2) β′_allow_unw − β′_allow の paired の差 (C1 の panel ごと、分子の bootstrap 2,000 + seed の τ) と、問いの lib の最大の帯ごとの差
  (3) h_c1′ の R95 が作った目印: 学習の問いの lib の最大 ≥ 0.95 の帯 (層・lib の 1 位の正解) と、MM2-A の同じ帯の β′・v5 − lib の順
出力: experiments/evidence/p122-an/an2.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p122_an2.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
import p122_fit as PF  # noqa: E402
from p122_an import lib_score, e1_score, order_ranks, rr_of  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p122-an')
LANES = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'j_c1np')
TB = ([-0.01, 0.5, 0.7, 0.8, 0.9, 1.01], ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '>=0.9'])
EB = ([-100, -1, 0, 1, 100], ['<-1', '-1-0', '0-1', '>=1'])
LB = ([-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01], ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95'])
ARMS = ('bp_allow', 'bp_allow_unw')


def log(*a):
    print('[p122 an2]', *a, flush=True)


def panels():
    FL = {l: pd.read_parquet(os.path.join(PF.FEAT120, f'{l}.parquet')) for l in LANES if l != 'j_c1np'}
    FL['j_c1np'] = pd.read_parquet(os.path.join(PF.FEATC, 'j_c1np.parquet'))
    rk = pickle.load(open(os.path.join(PF.PRED, 'ranks.pkl'), 'rb'))
    S1 = pd.read_parquet(os.path.join(FT.PR, 'p119/s1_per_mol_final.parquet'))
    v5 = {(l, m): b for l, m, b in zip(S1.lane, S1.molecule_id, S1.base)}
    per = {}
    for l in LANES:
        F = FL[l]; mids = sorted(F.molecule_id.unique())
        D = pd.DataFrame(dict(molecule_id=mids))
        D['lib'] = rr_of(order_ranks(F, lib_score(F)), mids)
        D['e1'] = rr_of(order_ranks(F, e1_score(F)), mids)
        for a in ARMS:
            per_s = np.array([FT.rr([rk[(a, sd)].get((l, m), 0) for m in mids]) for sd in PF.SEEDS8])
            D[a] = per_s.mean(0)
            for i, sd in enumerate(PF.SEEDS8):
                D[f'{a}_s{sd}'] = per_s[i]
        D['v5'] = [v5.get((l, m), np.nan) for m in mids] if l != 'j_c1np' else np.nan
        t = F[F.y].drop_duplicates('molecule_id').set_index('molecule_id')
        D['t_lib'] = t.lib.reindex(mids).values; D['t_e1'] = t.e1_raw.reindex(mids).values
        D['lmax'] = F.groupby('molecule_id').lib.max().reindex(mids).values
        L1 = D.lib >= 1 - 1e-9; E1 = D.e1 >= 1 - 1e-9
        D['cell'] = np.select([L1 & E1, L1 & ~E1, ~L1 & E1], ['LE', 'L_only', 'E_only'], 'none')
        D['tb'] = pd.cut(D.t_lib.fillna(0).clip(lower=0), TB[0], labels=TB[1]).astype(str)
        D['eb'] = pd.cut(D.t_e1.fillna(-99), EB[0], labels=EB[1]).astype(str)
        D['lb'] = pd.cut(D.lmax.fillna(0), LB[0], labels=LB[1]).astype(str)
        per[l] = D
    M = pd.concat([per[l] for l in ('mm2a_0', 'mm2a_1', 'mm2a_2')], ignore_index=True)
    return dict(mm2a=M, jnp_c1=per['jnp_c1'], j_c1np=per['j_c1np'])


def transplant(src, dst, s, by, rng, B=1000):
    def one(S, D):
        g = (S[s] - S.lib).groupby([S[b] for b in by]).mean()
        comp = D.groupby(by).size() / len(D)
        idx = [c for c in comp.index if c in g.index]
        return float((comp[idx] * g[idx]).sum() / comp[idx].sum()), float(1 - comp[idx].sum())
    pt, miss = one(src, dst)
    bs = [one(src.iloc[rng.integers(0, len(src), len(src))], dst.iloc[rng.integers(0, len(dst), len(dst))])[0] for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(d=pt, lo=float(lo), hi=float(hi), miss=miss)


def main():
    os.makedirs(EV, exist_ok=True)
    P = panels()
    rng = np.random.default_rng(20261105)
    out = {}
    # (1) 移植の層の検証
    layers = dict(cell=['cell'], tb=['tb'], eb=['eb'], cell_eb=['cell', 'eb'], tb_eb=['tb', 'eb'])
    tests = [('bp_allow', 'j_c1np'), ('bp_allow', 'jnp_c1'), ('bp_allow_unw', 'j_c1np'), ('v5', 'jnp_c1'), ('v5', 'j_c1np')]
    tr = {}
    for s, dst in tests:
        act = float((P[dst][s] - P[dst].lib).mean()) if P[dst][s].notna().all() else None
        tr[f'{s}@mm2a->{dst}'] = dict(actual=act, **{k: transplant(P['mm2a'], P[dst], s, by, rng) for k, by in layers.items()})
        log(s, dst, act, {k: round(v['d'], 3) for k, v in tr[f'{s}@mm2a->{dst}'].items() if isinstance(v, dict)})
    out['transplant_layers'] = tr
    out['composition'] = {p: dict(eb=D.eb.value_counts(normalize=True).round(3).to_dict(), tb=D.tb.value_counts(normalize=True).round(3).to_dict(),
                                  cell=D.cell.value_counts(normalize=True).round(3).to_dict()) for p, D in P.items()}
    # 同じ正解の lib の帯の中で J-c1np と MM2-A の β′ − lib の順 (1 分子あたり)
    out['within_tb'] = {b: {p: dict(n=int((P[p].tb == b).sum()), bp=float((P[p][P[p].tb == b].bp_allow - P[p][P[p].tb == b].lib).mean()) if (P[p].tb == b).any() else None,
                                    v5=(float((P[p][P[p].tb == b].v5 - P[p][P[p].tb == b].lib).mean()) if p != 'j_c1np' and (P[p].tb == b).any() else None))
                            for p in P} for b in TB[1]}
    out['within_eb'] = {b: {p: dict(n=int((P[p].eb == b).sum()), bp=float((P[p][P[p].eb == b].bp_allow - P[p][P[p].eb == b].lib).mean()) if (P[p].eb == b).any() else None,
                                    v5=(float((P[p][P[p].eb == b].v5 - P[p][P[p].eb == b].lib).mean()) if p != 'j_c1np' and (P[p].eb == b).any() else None))
                            for p in P} for b in EB[1]}
    # (2) unw − 主の paired
    pu = {}
    for p, D in P.items():
        d = (D.bp_allow_unw - D.bp_allow).values
        bi = rng.integers(0, len(d), size=(2000, len(d)))
        se = float(d[bi].mean(1).std())
        ps = np.array([(D[f'bp_allow_unw_s{sd}'] - D[f'bp_allow_s{sd}']).mean() for sd in PF.SEEDS8])
        tau = float(ps.std(ddof=1) / np.sqrt(8)); s = float(np.sqrt(se ** 2 + tau ** 2))
        pu[p] = dict(n=int(len(d)), d=float(d.mean()), lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s),
                     by_lmax={b: dict(n=int(len(g)), d=float((g.bp_allow_unw - g.bp_allow).mean())) for b, g in D.groupby('lb')})
    out['unw_minus_main'] = pu
    log('unw − 主', {p: (round(v['d'], 4), round(v['lo'], 4), round(v['hi'], 4)) for p, v in pu.items()})
    # (3) R95 の目印
    R, XT = PF.tables()
    X, base, _ = XT['h_c1p']
    T = X[base]
    q = T.groupby('qid').agg(layer=('layer', 'first'), lmax=('lib', 'max'))
    tl = T[T.y].sort_values('lib_rank').drop_duplicates('qid').set_index('qid')
    q['L1'] = (tl.lib_rank.reindex(q.index) == 1).values
    hi = q[q.lmax >= 0.95]
    out['train_ge095'] = dict(n=int(len(hi)), by_layer=hi.layer.value_counts().to_dict(), lib1_correct=int(hi.L1.sum()),
                              c1_lib1_correct=int(hi[hi.layer == 'C1'].L1.sum()), c1_n=int((hi.layer == 'C1').sum()))
    M = P['mm2a']; g = M[M.lb == '>=0.95']
    out['mm2a_ge095'] = dict(n=int(len(g)), bp_minus_lib=float((g.bp_allow - g.lib).mean()), unw_minus_lib=float((g.bp_allow_unw - g.lib).mean()),
                             v5_minus_lib=float((g.v5 - g.lib).mean()), lib1=float((g.lib >= 1 - 1e-9).mean()))
    log('R95 の目印', out['train_ge095'], out['mm2a_ge095'])
    json.dump(out, open(os.path.join(EV, 'an2.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('an2.json を書いた')


if __name__ == '__main__':
    main()
