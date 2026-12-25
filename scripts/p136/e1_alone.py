"""PROP-136 S3 の見分けの記述 (a) `p136-s3-e1alone`: EV1 の層ごとに engine 1 単体の RR (窓の中の順位) を R_m と O で並べる。

同じ問い・同じ候補 (δ の表の行、pool_v1)。engine 1 の窓 = 表に写した engine 1 の上位 60 (e1_rank は engine 1 の list の順位)。
正解の RR = 1/e1_rank (e1_rank ≤ 25)、窓の外・表に正解が無い分子は 0。δ の側は S3-4 の分子ごとの表 (R = NPX@R+守り、base = 137 の NPX+守り)。
読み (値の前に固定、11-12 司令の brief): R が単体で勝つ層で δ_R が負けるなら「C が良い入力を活かせない」、単体でも負けるなら「入力の弱さ」。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/e1_alone.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = os.path.join(ROOT, 'data/processed')
WR = os.path.join(D, 'p136/e1_up1_m/ev1_w.parquet')
WO = os.path.join(D, 'p134/e1_up1/ev1_w.parquet')
TAB = os.path.join(D, 'p136/feat_r/ev1.parquet')
PM = os.path.join(D, 'p136/s3_4/ev1_s3_4.parquet')
OUTD = os.path.join(D, 'p136/s3_e1alone'); EV = os.path.join(ROOT, 'experiments/evidence/p136-s3')


def truth_rr(w, T):
    w = w.merge(T, on=['molecule_id', 'key'], how='left', validate='one_to_one')
    assert w.y.notna().all(), '窓の行が表に無い'
    t = w[w.y.astype(bool)]
    r = t.groupby('molecule_id').e1_rank.min()  # 正解の行の最上位 (key は IK14 で 1 つのはず)
    return r


def main():
    T = pd.read_parquet(TAB, columns=['molecule_id', 'key', 'y'])
    wr = pd.read_parquet(WR); wo = pd.read_parquet(WO)
    assert (wr[['molecule_id', 'key']].values == wo[['molecule_id', 'key']].values).all(), '窓の行がずれる'
    assert wr.e1_raw.notna().sum() > 0 and wo.e1_raw.notna().sum() > 0, '窓が空'
    rR, rO = truth_rr(wr, T), truth_rr(wo, T)
    P = pd.read_parquet(PM)
    P['molecule_id'] = P.molecule_id.astype(str)
    has_t = set(T[T.y.astype(bool)].molecule_id)
    for nm, r in (('R', rR), ('O', rO)):
        rk = P.molecule_id.map(r)
        P[f'e1rank_{nm}'] = rk
        P[f'e1rr_{nm}'] = np.where(rk.notna() & (rk <= 25), 1.0 / rk.fillna(1e9), 0.0)
        P[f'e1top1_{nm}'] = (rk == 1).astype(float)
        P[f'e1win_{nm}'] = rk.notna().astype(float)
    P['t_in_tab'] = P.molecule_id.isin(has_t)
    assert P.e1rr_R.sum() > 0 and P.e1rr_O.sum() > 0
    os.makedirs(OUTD, exist_ok=True)
    P.to_parquet(os.path.join(OUTD, 'ev1_e1alone.parquet'), index=False)

    def pd_(a, b, m):
        d = (P.loc[m, a] - P.loc[m, b]).values
        n = len(d); se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        return {'n': int(n), 'pt': round(float(d.mean()), 4), 'lo': round(float(d.mean() - 1.96 * se), 4),
                'hi': round(float(d.mean() + 1.96 * se), 4)}

    out = {'prop': 'PROP-136', 'id': 'p136-s3-e1alone', 'note': __doc__.split('\n')[0], 'layers': {}}
    groups = [('all', P.molecule_id.notna())] + [(l, P.layer == l) for l in ['C1', 'C2a', 'C2b']] + \
             [(f'src:{s}', P.source == s) for s in sorted(P.source.unique())]
    for g, m in groups:
        m = m.values
        row = {'n': int(m.sum()), 't_in_tab': round(float(P.loc[m, 't_in_tab'].mean()), 3)}
        for nm in ('R', 'O'):
            row[f'e1rr_{nm}'] = round(float(P.loc[m, f'e1rr_{nm}'].mean()), 4)
            row[f'e1top1_{nm}'] = round(float(P.loc[m, f'e1top1_{nm}'].mean()), 4)
            row[f'e1win_{nm}'] = round(float(P.loc[m, f'e1win_{nm}'].mean()), 4)
        row['d_e1rr'] = pd_('e1rr_R', 'e1rr_O', m)
        row['d_delta'] = pd_('R', 'base', m)
        row['d_delta_off'] = pd_('R_off', 'base_off', m)
        row['delta_R'] = round(float(P.loc[m, 'R'].mean()), 4); row['delta_base'] = round(float(P.loc[m, 'base'].mean()), 4)
        out['layers'][g] = row
    # 単体の 1 位の入れ替わり (R が直した / 壊した分子) と δ の差
    sw = {}
    for lay in ['C1', 'C2a', 'C2b']:
        m = P.layer == lay
        fix = m & (P.e1top1_R == 1) & (P.e1top1_O == 0); brk = m & (P.e1top1_R == 0) & (P.e1top1_O == 1)
        sw[lay] = {'R_fix': int(fix.sum()), 'R_break': int(brk.sum()),
                   'd_delta_on_fix': round(float((P.R - P.base)[fix].mean()), 4) if fix.any() else None,
                   'd_delta_on_break': round(float((P.R - P.base)[brk].mean()), 4) if brk.any() else None,
                   'd_delta_rest': round(float((P.R - P.base)[m & ~fix & ~brk].mean()), 4)}
    out['top1_switch'] = sw
    os.makedirs(EV, exist_ok=True)
    with open(os.path.join(EV, 's3_e1alone.json'), 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for g, r in out['layers'].items():
        print(g, r['n'], 'e1rr R/O', r['e1rr_R'], r['e1rr_O'], 'd', r['d_e1rr'], '| δ d', r['d_delta'], 'top1 R/O', r['e1top1_R'], r['e1top1_O'])
    print(json.dumps(sw, ensure_ascii=False))


if __name__ == '__main__':
    main()
