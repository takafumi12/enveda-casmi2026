"""PROP-051 rerank の読み (p051-rerank-prereg で固定)。入力 = scripts/p051_rerank.py の 3 stage の出力。
PROP-048 の判定規則 (p048-prereg) を同点の扱いを直した順位 (pess = 主 / exp = 期待順位) でそのまま当て直し、
PROP-046 g-B2 (FPNet 3 種の上位 25 率) と PROP-049 R-d (記述) を数える。他の PROP の evidence は読むだけ。
出力: experiments/evidence/p051/rerank/{rerank.json, gB2_table.csv, p049rd_table.csv, p048_per_molecule.parquet}
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p051_rerank_read.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p048_read import diff_ci, paired_ci, rate  # noqa: E402

D = os.path.join(ROOT, 'data/processed/p051/rerank')
EV = os.path.join(ROOT, 'experiments/evidence/p051/rerank')
P48 = os.path.join(ROOT, 'data/processed/p048')
POSG = ['H2O', 'NH4', 'Na', 'K']
KINDS = ('pess', 'exp')


def col(m, v, kind, sc='ll'):
    return f'{m}_{v}_{sc}_rank' + ('' if kind == 'pess' else '_exp')


def p048_rule(df, kind):
    J = df[df.panel == 'J-np']
    c = col('f100', 'all', kind)
    mh = (J[J.grp2 == 'MH'][c] <= 25).to_numpy(); po = (J[J.grp2 == 'posnon'][c] <= 25).to_numpy()
    main = dict(p_MH=rate(mh), p_pos=rate(po), p_neg=rate(J[J.grp2 == 'neg'][c] <= 25), **diff_ci(mh, po))
    P = J[J.variants.str.contains('mh')]
    pr = paired_ci((P[col('f100', 'mh', kind)] <= 25).to_numpy(), (P[col('f100', 'non', kind)] <= 25).to_numpy())
    pr.update(rank_med_mh=float(P[col('f100', 'mh', kind)].median()), rank_med_non=float(P[col('f100', 'non', kind)].median()),
              eng2=paired_ci((P[col('eng2', 'mh', kind)] <= 25).to_numpy(), (P[col('eng2', 'non', kind)] <= 25).to_numpy()))
    d, lo, hi = main['d'], main['ci'][0], main['ci'][1]
    if lo > 0.42:
        v = 'R2s: ② (E180 型)'
    elif d >= 0.20 and lo > 0:
        v = 'R2w: ② 部分的'
    elif hi < 0.20:
        v = 'R1: ① (E180 固有)'
    else:
        plo, phi = pr['ci']
        v = 'R?: ' + ('① 寄り (paired)' if phi < 0.20 else '② 部分的 (paired)' if plo > 0.20 else '測定不能')
    eng2 = diff_ci((J[J.grp2 == 'MH'][col('eng2', 'all', kind)] <= 25).to_numpy(), (J[J.grp2 == 'posnon'][col('eng2', 'all', kind)] <= 25).to_numpy())
    # 確認 2 (E180 の MH の兄弟)
    E = df[df.panel == 'E180'].copy(); E['sib'] = E.tc_max >= 0.7
    s = E[E.grp2 == 'MH']; y = s[c] <= 25
    dsib = diff_ci(y[s.sib].to_numpy(), y[~s.sib].to_numpy())
    nosib = float(y[~s.sib].mean())
    v2 = '① の証拠' if dsib['ci'][0] > 0.15 and nosib <= 0.60 else '兄弟では説明できない' if dsib['ci'][1] < 0.15 else '不定'
    desc = {f'{pn}/{g}': dict(n=int(len(x)), top25=round(float((x[c] <= 25).mean()), 3), rank_med=float(x[c].median()))
            for (pn, g), x in df.groupby(['panel', 'group'])}
    return dict(confirm1=dict(main=main, paired=pr, eng2_main=eng2, verdict=v), confirm2=dict(d_sib_MH=dsib, nosib_MH=round(nosib, 3), verdict=v2),
                desc=desc)


def main():
    os.makedirs(EV, exist_ok=True)
    R = {}
    # ---------------- PROP-048
    mt = pd.read_parquet(os.path.join(P48, 'tasks_meta.parquet'))
    old = pd.read_parquet(os.path.join(P48, 'ranks.parquet'))
    new = pd.read_parquet(os.path.join(D, 'p048_ranks.parquet'))
    sib = pd.read_parquet(os.path.join(P48, 'sib.parquet'))
    assert len(new) == len(mt) == len(old)
    df = mt.merge(new, on='k', validate='1:1').merge(sib, on='k', how='left')
    o = old.set_index('k').reindex(df.k)
    idt = {}
    for zc in [c[:-8] for c in old.columns if c.endswith('_ll_rank')]:
        a = o[f'{zc}_ll_rank'].to_numpy(); ok = ~np.isnan(a)
        lo, n_same = df[f'{zc}_ll_rank_opt'].to_numpy(), df.n_same.to_numpy()
        idt[zc] = dict(n=int(ok.sum()), inside=round(float(((a >= lo) & (a <= lo + n_same))[ok].mean()), 4),
                       legacy_equal=round(float((a == df[f'{zc}_ll_rank_legacy'].to_numpy())[ok].mean()), 4),
                       changed_pess=round(float((a != df[f'{zc}_ll_rank'].to_numpy())[ok].mean()), 4),
                       cross25_pess=int(((a <= 25) != (df[f'{zc}_ll_rank'].to_numpy() <= 25))[ok].sum()))
    R['identity'] = idt
    R['identity_pass'] = bool(min(v['inside'] for v in idt.values()) >= 0.99)
    R['ties'] = {pn: dict(n=int(len(x)), n_same_med=float(x.n_same.median()), n_same_p90=float(x.n_same.quantile(0.9)),
                          mol_with_other=int((x.n_same_other > 0).sum()), n_other_med_when_any=float(x.n_same_other[x.n_same_other > 0].median())
                          if (x.n_same_other > 0).any() else 0.0) for pn, x in df.groupby('panel')}
    df = df[(df.panel != 'ident') & (df.n_window > 0)].copy()
    df['grp2'] = df.group.where(~df.group.isin(POSG), 'posnon')
    R['p048'] = {k: p048_rule(df, k) for k in KINDS}
    old_df = mt.merge(old, on='k').merge(sib, on='k', how='left')
    old_df = old_df[(old_df.panel != 'ident') & (old_df.n_window > 0)].copy(); old_df['grp2'] = old_df.group.where(~old_df.group.isin(POSG), 'posnon')
    old_df = old_df.rename(columns={c: c for c in old_df.columns})
    R['p048']['old_recomputed'] = p048_rule(old_df, 'pess')       # 旧 ranks.parquet に同じ関数 (p048-np-fix の値と一致するかの検算)
    df.drop(columns=[c for c in df.columns if c == 'scaffold']).to_parquet(os.path.join(EV, 'p048_per_molecule.parquet'), index=False)
    # ---------------- PROP-046 g-B2
    fc = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p046-gB/fp_compare.parquet')).set_index('molecule_id')
    ah = pd.read_parquet(os.path.join(D, 'ahmed_ties.parquet')).set_index('molecule_id')
    nall = mt.merge(new, on='k')
    gi = nall[nall.panel == 'ident'].set_index('molecule_id')
    T = []
    fc['ahmed_pess_upper'] = fc.ahmed_rank + ah.ahmed_n_same_other.reindex(fc.index)
    fc['ahmed_opt_lower'] = (fc.ahmed_rank - ah.ahmed_n_same_other.reindex(fc.index)).clip(lower=1)
    for g, x in fc.groupby('group'):
        ix = x.index
        row = dict(group=g, n=len(x))
        for m in ('f100', 'eng2'):
            row[f'{m}_old'] = round(float((x[f'{m}_ll_rank'] <= 25).mean()), 3)
            row[f'{m}_pess'] = round(float((gi.loc[ix, col(m, 'all', 'pess')] <= 25).mean()), 3)
            row[f'{m}_exp'] = round(float((gi.loc[ix, col(m, 'all', 'exp')] <= 25).mean()), 3)
        row['ahmed_old'] = round(float((x.ahmed_rank <= 25).mean()), 3)
        row['ahmed_pess_bound'] = round(float((x.ahmed_pess_upper <= 25).mean()), 3)
        row['ahmed_opt_bound'] = round(float((x.ahmed_opt_lower <= 25).mean()), 3)
        row['ahmed_mol_with_tie_other'] = int((ah.ahmed_n_same_other.reindex(ix) > 0).sum())
        T.append(row)
    T = pd.DataFrame(T)
    T.to_csv(os.path.join(EV, 'gB2_table.csv'), index=False)
    R['gB2'] = T.to_dict('records')
    nomh = T[T.group.isin(POSG) & (T.n >= 10)]
    best = float(nomh[['f100_pess', 'f100_exp', 'eng2_pess', 'eng2_exp', 'ahmed_opt_bound']].max().max())
    R['gB2_verdict'] = ('結論が変わる (無し群で上位 25 >= 0.25 の FPNet がある)' if best >= 0.25 else
                        '結論は変わらない (無し群の上位 25 は 3 種とも < 0.25)') + f' / 無し群の最大 {best:.3f}'
    R['ahmed_ties'] = dict(n=len(ah), n_same_med=float(ah.ahmed_n_same.median()), mol_with_other=int((ah.ahmed_n_same_other > 0).sum()))
    # ---------------- PROP-049 R-d (記述)
    rd = pd.read_parquet(os.path.join(D, 'p049rd_ranks.parquet'))
    rd = rd[rd.n_window > 0]
    T2 = []
    for (st, ly), x in list(rd.groupby(['set', 'layer'])) + [((s_, 'all'), x) for s_, x in rd.groupby('set')]:
        for kind in KINDS:
            row = dict(set=st, layer=ly, kind=kind, n=len(x))
            for v in ('ctl', 'apos', 'amh'):
                c = col('f100', v, kind)
                row[f'top25_{v}'] = round(float((x[c] <= 25).mean()), 3); row[f'rank_med_{v}'] = float(x[c].median())
            for v, flag in (('apos', 'x_apos'), ('amh', 'x_amh')):
                e = x[x[flag]]
                if len(e) >= 5:
                    pc = paired_ci((e[col('f100', v, kind)] <= 25).to_numpy(), (e[col('f100', 'ctl', kind)] <= 25).to_numpy())
                    row[f'd_{v}'] = pc['d']; row[f'd_{v}_ci'] = pc['ci']; row[f'n_{v}'] = pc['n']
                    row[f'up_down_{v}'] = [pc['mh_only'], pc['non_only']]
            T2.append(row)
    T2 = pd.DataFrame(T2)
    T2.to_csv(os.path.join(EV, 'p049rd_table.csv'), index=False)
    R['p049rd'] = T2[T2.layer == 'all'].to_dict('records')
    json.dump(R, open(os.path.join(EV, 'rerank.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    show = dict(identity_pass=R['identity_pass'], identity_f100_all=idt.get('f100_all'), ties=R['ties'],
                p048={k: dict(verdict=R['p048'][k]['confirm1']['verdict'], d=R['p048'][k]['confirm1']['main']['d'],
                              ci=R['p048'][k]['confirm1']['main']['ci'], p_MH=R['p048'][k]['confirm1']['main']['p_MH']['p'],
                              p_pos=R['p048'][k]['confirm1']['main']['p_pos']['p'], paired=[R['p048'][k]['confirm1']['paired'][x] for x in ('d', 'ci')],
                              confirm2=R['p048'][k]['confirm2']['verdict'], dsib=R['p048'][k]['confirm2']['d_sib_MH'])
                     for k in ('pess', 'exp', 'old_recomputed')},
                gB2=R['gB2_verdict'])
    print(json.dumps(show, ensure_ascii=False, indent=1, default=str))
    print(T.to_string()); print(T2[T2.layer == 'all'].to_string())


if __name__ == '__main__':
    main()
