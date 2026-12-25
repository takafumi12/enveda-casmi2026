"""PROP-048 の読み (§3 の線、p048-prereg で固定)。入力 = scripts/p048_np.py の出力。
出力: experiments/evidence/p048/{read.json, per_molecule.parquet, table.csv}
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p048_read.py
"""
import json, os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'data/processed/p048')
EV = os.path.join(ROOT, 'experiments/evidence/p048')
SPLIT = os.path.join(ROOT, 'data/processed/splits/split_v2')
POSG = ['H2O', 'NH4', 'Na', 'K']
NB, SEED = 2000, 48


def wilson(k, n, z=1.96):
    if n == 0:
        return [np.nan, np.nan]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def rate(x):
    x = np.asarray(x, bool)
    return dict(n=int(len(x)), p=round(float(x.mean()), 3) if len(x) else None, ci=wilson(int(x.sum()), len(x)))


def diff_ci(a, b, seed=SEED):
    """独立 2 群: mean(a) − mean(b) と群ごとの復元抽出の 95% CI。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(seed)
    bs = [r.choice(a, len(a)).mean() - r.choice(b, len(b)).mean() for _ in range(NB)]
    return dict(d=round(float(a.mean() - b.mean()), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])


def paired_ci(a, b, seed=SEED):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(seed); n = len(a)
    bs = []
    for _ in range(NB):
        i = r.integers(0, n, n); bs.append(a[i].mean() - b[i].mean())
    return dict(n=n, d=round(float(a.mean() - b.mean()), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                mh_only=int(((a == 1) & (b == 0)).sum()), non_only=int(((a == 0) & (b == 1)).sum()), both=int(((a == 1) & (b == 1)).sum()))


def summ(s, m, v):
    c = f'{m}_{v}_ll_rank'
    s = s[s[c].notna()]
    rk = s[f'{m}_{v}_rank_key']
    return dict(n=len(s), top25=rate(s[c] <= 25), top100=round(float((s[c] <= 100).mean()), 3), rank_med=float(s[c].median()),
                pct_med=round(float((s[c] / s.n_window.clip(lower=1)).median()), 4),
                top25_dot=round(float((s[f'{m}_{v}_dot_rank'] <= 25).mean()), 3),
                top25_key=round(float(((rk >= 1) & (rk <= 25)).mean()), 3),
                bit_auc_med=round(float(s[f'{m}_{v}_bit_auc'].median()), 4))


def main():
    os.makedirs(EV, exist_ok=True)
    mt = pd.read_parquet(os.path.join(D, 'tasks_meta.parquet'))
    rk = pd.read_parquet(os.path.join(D, 'ranks.parquet'))
    df = mt.merge(rk, on='k', validate='1:1')
    sib_p = os.path.join(D, 'sib.parquet')
    if os.path.exists(sib_p):
        df = df.merge(pd.read_parquet(sib_p), on='k', how='left')
    R = {}
    # R0 identity
    fc = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p046-gB/fp_compare.parquet')).set_index('molecule_id')
    idt = df[df.panel == 'ident'].set_index('molecule_id')
    a, b = idt.f100_all_ll_rank, fc.f100_ll_rank.reindex(idt.index)
    R['identity'] = dict(n=len(idt), rank_equal=round(float((a == b).mean()), 4), top25_agree=round(float(((a <= 25) == (b <= 25)).mean()), 4),
                         eng2_rank_equal=round(float((idt.eng2_all_ll_rank == fc.eng2_ll_rank.reindex(idt.index)).mean()), 4))
    R['identity']['pass'] = bool(R['identity']['rank_equal'] >= 0.95 and R['identity']['top25_agree'] >= 0.99)
    df = df[df.panel != 'ident'].copy()
    # 窓が空の分子は順位が定義できない (work() は 1 + 0 = 1 位を返す) → 全集計から除く (PubChem 索引の質量下限より軽い分子)
    R['empty_window'] = df.loc[df.n_window == 0, ['panel', 'molecule_id', 'group', 'target']].to_dict('records')
    assert len(R['empty_window']) <= 0.01 * len(df), R['empty_window']
    df = df[df.n_window > 0].copy()
    df['grp2'] = df.group.where(~df.group.isin(POSG), 'posnon')
    # J-np の panel の抜粋で決め直した群 (副)
    ps = pd.read_parquet(os.path.join(SPLIT, 'panel_spectra.parquet'))
    meta = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['row', 'adduct'])
    pg = ps.merge(meta, on='row').groupby('molecule_id').adduct.agg(set)

    def g_of(s):
        for g, x in (('MH', '[M+H]+'), ('H2O', '[M-H2O+H]+'), ('NH4', '[M+NH4]+'), ('Na', '[M+Na]+'), ('K', '[M+K]+')):
            if x in s:
                return g
        return 'neg' if all(x.endswith('-') for x in s) else 'other'
    df['group_panel'] = df.molecule_id.map(lambda m: g_of(pg[m]) if m in pg.index else None)
    # 記述表 (panel × 群 × モデル × 変種 all)
    T = []
    for (pn, g), s in df.groupby(['panel', 'group']):
        for m in ('f100', 'eng2'):
            x = summ(s, m, 'all'); T.append(dict(panel=pn, group=g, model=m, n=x['n'], top25=x['top25']['p'], top25_ci=x['top25']['ci'],
                                                 top100=x['top100'], rank_med=x['rank_med'], pct_med=x['pct_med'], top25_dot=x['top25_dot'],
                                                 top25_key=x['top25_key'], bit_auc_med=x['bit_auc_med']))
    pd.DataFrame(T).to_csv(os.path.join(EV, 'table.csv'), index=False)
    R['table'] = T
    # 確認 1 主: J-np MH vs posnon
    J = df[df.panel == 'J-np']
    mh = (J[J.grp2 == 'MH'].f100_all_ll_rank <= 25).to_numpy(); po = (J[J.grp2 == 'posnon'].f100_all_ll_rank <= 25).to_numpy()
    main = dict(p_MH=rate(mh), p_pos=rate(po), p_neg=rate(J[J.grp2 == 'neg'].f100_all_ll_rank <= 25), **diff_ci(mh, po))
    # 確認 1b paired
    P = J[J.variants.str.contains('mh')]
    pr = paired_ci((P.f100_mh_ll_rank <= 25).to_numpy(), (P.f100_non_ll_rank <= 25).to_numpy())
    pr.update(rank_med_mh=float(P.f100_mh_ll_rank.median()), rank_med_non=float(P.f100_non_ll_rank.median()),
              bit_auc_mh=round(float(P.f100_mh_bit_auc.median()), 4), bit_auc_non=round(float(P.f100_non_bit_auc.median()), 4),
              eng2=paired_ci((P.eng2_mh_ll_rank <= 25).to_numpy(), (P.eng2_non_ll_rank <= 25).to_numpy()))
    # 判定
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
    if v.startswith('R1') and pr['ci'][0] > 0.42:
        v += ' / 不一致 (paired の CI 下端 > 0.42)'
    R['confirm1'] = dict(main=main, paired=pr, verdict=v if R['identity']['pass'] else 'invalid (identity)')
    # 副: panel の抜粋の群 / eng2 / J-np の posnon の adduct 別
    Jp = J[J.group_panel.notna()].copy(); Jp['gp2'] = Jp.group_panel.where(~Jp.group_panel.isin(POSG), 'posnon')
    R['confirm1_sub'] = dict(
        panel_variant={g: rate(s.f100_panel_ll_rank <= 25) for g, s in Jp.groupby('gp2')},
        eng2_main=diff_ci((J[J.grp2 == 'MH'].eng2_all_ll_rank <= 25).to_numpy(), (J[J.grp2 == 'posnon'].eng2_all_ll_rank <= 25).to_numpy()),
        by_adduct={g: rate(s.f100_all_ll_rank <= 25) for g, s in J.groupby('group')})
    R['instrument'] = {pn: s.instrument.value_counts().to_dict() for pn, s in df.groupby('panel')}
    R['ingest_lib'] = {pn: s.ingest_lib.value_counts().to_dict() for pn, s in df.groupby('panel')}
    R['prec_ppm_med'] = {f'{pn}/{g}': dict(n=int(s.prec_ppm_med.notna().sum()), med=round(float(s.prec_ppm_med.median()), 2),
                                           abs_gt10=int((s.prec_ppm_med.abs() > 10).sum()))
                         for (pn, g), s in df.groupby(['panel', 'grp2'])}
    # E180・J-e180 の paired (記述)
    for pn in ('E180', 'J-e180'):
        Q = df[(df.panel == pn) & df.variants.str.contains('mh')]
        if len(Q):
            R[f'paired_{pn}'] = paired_ci((Q.f100_mh_ll_rank <= 25).to_numpy(), (Q.f100_non_ll_rank <= 25).to_numpy())
    # 確認 2: E180 の兄弟
    if 'tc_max' in df:
        E = df[df.panel == 'E180'].copy()
        E['scaf_in_train'] = E.scaf_in_train.astype(bool)  # ident 行 (兄弟なし) との merge で object 型になる
        E['sib'] = E.tc_max >= 0.7
        out = {}
        for gname, s in (('MH', E[E.grp2 == 'MH']), ('posnon', E[E.grp2 == 'posnon']), ('neg', E[E.grp2 == 'neg'])):
            y = s.f100_all_ll_rank <= 25
            out[gname] = dict(sib=rate(y[s.sib]), nosib=rate(y[~s.sib]), scaf=rate(y[s.scaf_in_train]), noscaf=rate(y[~s.scaf_in_train]),
                              tc_med=round(float(s.tc_max.median()), 3), nn_lib_top=s.nn_lib.value_counts().head(3).to_dict(),
                              sib_e180lib=int((s.n_ge07_e180lib > 0).sum()))
            # Tc の帯ごと
            bins = pd.cut(s.tc_max, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01], right=False)
            out[gname]['by_tc'] = {str(k): rate(v) for k, v in y.groupby(bins, observed=True)}
        s = E[E.grp2 == 'MH']; y = (s.f100_all_ll_rank <= 25)
        ns, nn = int(s.sib.sum()), int((~s.sib).sum())
        dsib = diff_ci(y[s.sib].to_numpy(), y[~s.sib].to_numpy()) if min(ns, nn) >= 20 else None
        if dsib is None:
            v2 = '測定不能 (片側 < 20)'
        elif dsib['ci'][0] > 0.15 and out['MH']['nosib']['p'] <= 0.60:
            v2 = '① の証拠'
        elif dsib['ci'][1] < 0.15:
            v2 = '兄弟では説明できない'
        else:
            v2 = '不定'
        dscaf = diff_ci(y[s.scaf_in_train].to_numpy(), y[~s.scaf_in_train].to_numpy()) if min(s.scaf_in_train.sum(), (~s.scaf_in_train).sum()) >= 20 else None
        R['confirm2'] = dict(groups=out, d_sib_MH=dsib, d_scaf_MH=dscaf, verdict=v2)
        R['sib_desc'] = {pn: dict(n=len(s), tc_med=round(float(s.tc_max.median()), 3), sib_frac=round(float((s.tc_max >= 0.7).mean()), 3),
                                  scaf_frac=round(float(s.scaf_in_train.mean()), 3))
                         for pn, s in df.groupby('panel')}
        J2 = df[df.panel == 'J-np'].copy(); J2['sib'] = J2.tc_max >= 0.7
        R['jnp_by_sib'] = {g: dict(sib=rate(s[s.sib].f100_all_ll_rank <= 25), nosib=rate(s[~s.sib].f100_all_ll_rank <= 25))
                           for g, s in J2.groupby('grp2')}
    df.drop(columns=[c for c in df.columns if c in ('scaffold',)]).to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    json.dump(R, open(os.path.join(EV, 'read.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: R[k] for k in R if k not in ('table',)}, indent=1, ensure_ascii=False, default=str))
    print(pd.DataFrame(T).to_string())


if __name__ == '__main__':
    main()
