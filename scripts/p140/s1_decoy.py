"""PROP-140 段 1 の記述 (.venv、CPU、学習なし): C の窓で「正解より上の decoy の数」を PS の内 / 外に分けて、腕 F (fz の 4 列だけ Q_ps up1) と
base (NPX、p137) で数える (rule_s1 の describe の未の 1 つ、設計レビュー B2 の害の兆候)。

  C の点 = 交差の 10 本 (NPX_r{1,2,3,4,6}_h{0,1}) の各 8 seed の確率の平均 (守りなし = C の並びそのもの)。key は fit_x.rr_agg と同じ
  (mkey、無ければ '#'+key) で、key ごとに最大の点。正解より点が大きい decoy の key を数える (同点は数えない)。
  分子ごとの値 = 採点できる側 (fit_x.combine と同じ use の旗) の平均。PS の所属 = mkey の key14 ∈ ps_keys (g02_win と同じ)。
  正解が窓に居ない分子は外す (両腕で同じ: A の集合は固定)。
  出力: experiments/evidence/p140-s1/decoy.json (層 × 近さの帯の平均と F − base の paired 差、塊の bootstrap の SE)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p140/s1_decoy.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import s1 as S  # noqa: E402

LAY = ('C1', 'C2a', 'C2b')


def counts(Fe, s, ps):
    """分子ごとの (正解の上の PS の内の decoy 数, 外の数)。正解が窓に居ない分子は NaN"""
    D = pd.DataFrame(dict(m=Fe.molecule_id.values, k=Fe.mkey.fillna('#' + Fe.key).values, y=Fe.y.values.astype(bool), s=s))
    G = D.groupby(['m', 'k'], sort=False).agg(s=('s', 'max'), y=('y', 'max')).reset_index()
    G['in_ps'] = G.k.astype(str).str[:14].isin(ps).values
    ty = G[G.y].groupby('m').s.max()
    G['ts'] = G.m.map(ty)
    G = G[G.ts.notna() & ~G.y]
    up = G[G.s > G.ts]
    n_in = up[up.in_ps].groupby('m').size(); n_out = up[~up.in_ps].groupby('m').size()
    mids = pd.Index(sorted(set(Fe.molecule_id)))
    a = n_in.reindex(mids).fillna(0).astype(float); b = n_out.reindex(mids).fillna(0).astype(float)
    a[~mids.isin(ty.index)] = np.nan; b[~mids.isin(ty.index)] = np.nan
    return a, b


def arm_counts(od, Fe, E, ps, ss):
    import fit_x as FX
    k = E.key.values; ke = list(E.molecule_id)
    acc = {w: np.zeros(len(ke)) for w in ('in', 'out')}; nw = np.zeros(len(ke))
    for r in FX.SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            C = FX.cross_of(f'p137-npx-{r}', h); nn = ss[f'p137-npx-{r}/{h}']
            use = ~np.isin(k, list(C.train_np | set(nn)))
            pr = pickle.load(open(os.path.join(od, 'arms', nm, 'pred.pkl'), 'rb'))
            P_ = np.vstack([pr['pred']['ev1'][x][0] for x in pr['seeds'][:8]]).mean(0)
            assert len(P_) == len(Fe), (nm, len(P_), len(Fe))
            a, b = counts(Fe, P_, ps)
            a = a.reindex(ke).values; b = b.reindex(ke).values
            ok = use & ~np.isnan(a)
            acc['in'][ok] += a[ok]; acc['out'][ok] += b[ok]; nw[ok] += 1
            S.log(od.split('/')[-2], nm, 'ok', int(ok.sum()))
    with np.errstate(invalid='ignore'):
        return {w: np.where(nw > 0, acc[w] / np.maximum(nw, 1), np.nan) for w in acc}


def main():
    import fit_x as FX
    from casmi import farband as FB
    ps = set(pd.read_parquet(os.path.join(S.PR, 'p140/pseudo/ps_keys.parquet')).key)
    S.setup('qps')
    Fe = FX.fe_lane('ev1')
    E, ke, mk = FX.frame()
    ss = FX.seal_sets()['near']
    assert not Fe.loc[Fe.y.astype(bool), 'mkey'].astype(str).str[:14].isin(ps).any(), 'EV1 の正解が PS に居る'
    cF = arm_counts(os.path.join(S.S1, 'fit_qps'), Fe, E, ps, ss)
    cB = arm_counts(S.P137, Fe, E, ps, ss)
    tc = FB.load_tc(ke)
    far = (tc.tc_up.values < FB.CUT); cl = tc.cl.values
    lay = E.layer.values
    rng = np.random.default_rng(140)
    out = dict(note='C の窓 (守りなし、10 本 × 8 seed の確率の平均) で正解より点が大きい decoy の key の数 (個/分子)。F = fz の 4 列だけ Q_ps up1、base = NPX (p137)',
               n_mol_no_truth=int(np.isnan(cB['in']).sum()), cells={})
    for c in LAY:
        for bn, bm in (('all', np.ones(len(ke), bool)), ('far', far), ('near', ~far)):
            m = (lay == c) & bm & ~np.isnan(cB['in']) & ~np.isnan(cF['in'])
            row = dict(n=int(m.sum()))
            for w in ('in', 'out'):
                d = cF[w][m] - cB[w][m]
                u, inv = np.unique(cl[m], return_inverse=True)
                bs = []
                for _ in range(1000):
                    pick = rng.integers(0, len(u), len(u))
                    wt = np.bincount(pick, minlength=len(u))[inv]
                    bs.append((wt * d).sum() / max(wt.sum(), 1))
                row[w] = dict(base=round(float(cB[w][m].mean()), 3), F=round(float(cF[w][m].mean()), 3),
                              d=round(float(d.mean()), 3), se=round(float(np.std(bs)), 3))
            out['cells'][f'{c}|{bn}'] = row
            S.log(c, bn, row)
    os.makedirs(S.EVD, exist_ok=True)
    json.dump(out, open(os.path.join(S.EVD, 'decoy.json'), 'w'), indent=1, ensure_ascii=False)
    S.log('done', os.path.join(S.EVD, 'decoy.json'))


if __name__ == '__main__':
    main()
