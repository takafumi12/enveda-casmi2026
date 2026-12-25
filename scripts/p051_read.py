"""PROP-051 の読み (§3 の線、p051-prereg で固定)。入力 = scripts/p051_nh4.py --stage rank の出力。
出力: experiments/evidence/p051/{read.json, per_molecule.parquet, table.csv, step3.csv, spec_diag_summary.csv}
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p051_read.py
"""
import json, os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.environ.get('P051_DIR', os.path.join(ROOT, 'data/processed/p051'))
EV = os.environ.get('P051_EV', os.path.join(ROOT, 'experiments/evidence/p051'))
P48 = os.path.join(ROOT, 'data/processed/p048')
NB, SEED = 2000, 51
VS = ['B', 'C', 'D1', 'D2']          # A との paired 比較。C が主、B・D1・D2 は Bonferroni (3) で 98.33% CI
TOP_LINE, L_LINE = 0.10, 0.15        # 線の由来は PROP-051 §3


def paired(a, b, alpha=0.05, seed=SEED):
    """paired: mean(a − b) と分子の復元抽出の (1 − alpha) CI。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a); r = np.random.default_rng(seed)
    bs = np.array([(a[i] - b[i]).mean() for i in (r.integers(0, n, n) for _ in range(NB))])
    q = 100 * alpha / 2
    return dict(n=n, d=round(float((a - b).mean()), 4), ci=[round(float(np.percentile(bs, q)), 4), round(float(np.percentile(bs, 100 - q)), 4)])


def summ(s, z, win='ll'):
    rk = s[f'{z}_{win}_rank'] if win == 'll' else s[f'{z}_pool_rank']
    return dict(n=int(len(s)), top25=round(float((rk <= 25).mean()), 3), rr25=round(float(np.where(rk <= 25, 1 / rk, 0).mean()), 4),
                rank_med=float(rk.median()), log10_rank_mean=round(float(np.log10(rk).mean()), 3),
                bit_auc_med=round(float(s[f'{z}_bit_auc'].median()), 4) if win == 'll' else None)


def compare(s, g, v, alpha):
    a, b = s[f'{g}_{v}_ll_rank'], s[f'{g}_A_ll_rank']
    t = paired((a <= 25).astype(float), (b <= 25).astype(float), alpha)
    L = paired(np.log10(b), np.log10(a), alpha)          # 正 = 読み替えで順位が上がる
    pa, pb = s[f'{g}_{v}_pool_rank'], s[f'{g}_A_pool_rank']
    return dict(top25=t, up=int(((a <= 25) & (b > 25)).sum()), down=int(((a > 25) & (b <= 25)).sum()),
                L=L, rank_better=int((a < b).sum()), rank_worse=int((a > b).sum()),
                bit_auc=paired(s[f'{g}_{v}_bit_auc'], s[f'{g}_A_bit_auc'], alpha),
                pool_top25=paired((pa <= 25).astype(float), (pb <= 25).astype(float), alpha), pool_L=paired(np.log10(pb), np.log10(pa), alpha))


def main():
    os.makedirs(EV, exist_ok=True)
    mt = pd.read_parquet(os.path.join(D, 'tasks_meta.parquet'))
    rk = pd.read_parquet(os.path.join(D, 'ranks.parquet'))
    df = mt.merge(rk, on='k')
    assert len(df) == len(mt) == len(rk)
    empty = df[df.n_window == 0]
    assert len(empty) <= 0.01 * len(df) + 1, f'窓が空の分子が多すぎる {len(empty)}'
    df = df[df.n_window > 0].copy()
    R = dict(empty_window=empty.molecule_id.tolist())
    # R0 identity (改定、p051-prereg-fix): PROP-048 の all の順位は同一 FP の同点を float の丸めで数えていた → J-np の full_A の
    # 同点の区間 [opt, opt + 同一 FP の候補数] に p048 の順位が入る分子 >= 0.95
    p48 = pd.read_parquet(os.path.join(P48, 'tasks_meta.parquet')).merge(pd.read_parquet(os.path.join(P48, 'ranks.parquet')), on='k')
    p48 = p48[(p48.panel == 'J-np') & (p48.center == 'exact')].set_index('molecule_id')
    j = df[df.panel == 'J-np'].set_index('molecule_id')
    r48 = p48.f100_all_ll_rank.reindex(j.index)
    inside = (r48 >= j.full_A_ll_rank_opt) & (r48 <= j.full_A_ll_rank_opt + j.n_same_fp)
    R['R0'] = dict(n=int(len(j)), inside=int(inside.sum()), frac=round(float(inside.mean()), 4), passed=bool(inside.mean() >= 0.95),
                   exact_same_as_p048=int((r48 == j.full_A_ll_rank).sum()), outside_examples=j.index[~inside].tolist()[:8],
                   mol_with_same_fp_other=int((j.n_same_fp_other > 0).sum()))
    # 感度: 同点を楽観的に数えた順位での主の比較
    S0 = df[df.panel == 'J-np']
    R['primary_opt'] = {v: dict(top25=paired((S0[f'nh4_{v}_ll_rank_opt'] <= 25).astype(float), (S0.nh4_A_ll_rank_opt <= 25).astype(float),
                                             0.05 if v == 'C' else 0.05 / 3),
                                L=paired(np.log10(S0.nh4_A_ll_rank_opt), np.log10(S0[f'nh4_{v}_ll_rank_opt']), 0.05 if v == 'C' else 0.05 / 3))
                        for v in VS}
    # 記述: panel × group × 層
    tab = []
    for p, sp in df.groupby('panel'):
        for lay, s in (('all', sp), ('no_mh', sp[~sp.has_mh]), ('has_mh', sp[sp.has_mh])):
            if len(s) == 0:
                continue
            for z in [f'nh4_{v}' for v in ['A'] + VS] + [f'full_{v}' for v in ['A', 'C', 'D1', 'D2']] + (['mh'] if lay == 'has_mh' else []):
                tab.append(dict(panel=p, layer=lay, z=z, **summ(s, z), **{f'pool_{k}': v for k, v in summ(s, z, 'pool').items() if k != 'bit_auc_med'}))
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(EV, 'table.csv'), index=False)
    # 主: J-np の nh4 群で A との paired
    S = df[df.panel == 'J-np']
    R['primary'] = {v: compare(S, 'nh4', v, 0.05 if v == 'C' else 0.05 / 3) for v in VS}
    R['primary_layers'] = {lay: {v: compare(s, 'nh4', v, 0.05) for v in VS}
                           for lay, s in (('no_mh', S[~S.has_mh]), ('has_mh', S[S.has_mh]))}
    R['full'] = {lay: {v: compare(s, 'full', v, 0.05) for v in ['C', 'D1', 'D2']}
                 for lay, s in (('all', S), ('no_mh', S[~S.has_mh]), ('has_mh', S[S.has_mh]))}
    R['aux'] = {p: {v: compare(df[df.panel == p], 'nh4', v, 0.05) for v in VS} for p in ('E180', 'J-e180')}
    # z_MH との近さ (両方ある分子)
    near = {}
    for p in ('J-np', 'J-e180'):
        s = df[(df.panel == p) & df.has_mh]
        near[p] = dict(n=int(len(s)), r_med={v: round(float(s[f'r_nh4_{v}_mh'].median()), 4) for v in ['A'] + VS},
                       dr_C_A=paired(s.r_nh4_C_mh, s.r_nh4_A_mh), dr_D1_A=paired(s.r_nh4_D1_mh, s.r_nh4_A_mh),
                       dr_B_A=paired(s.r_nh4_B_mh, s.r_nh4_A_mh),
                       mh_top25=round(float((s.mh_ll_rank <= 25).mean()), 3), nh4A_top25=round(float((s.nh4_A_ll_rank <= 25).mean()), 3))
    R['near_mh'] = near
    # 判定 (§3)
    pc = R['primary']
    plus = [v for v in VS if pc[v]['top25']['d'] >= TOP_LINE and pc[v]['top25']['ci'][0] > 0 and pc[v]['L']['d'] > 0]
    minus = all(pc[v]['top25']['ci'][1] < TOP_LINE and pc[v]['L']['ci'][1] < L_LINE for v in VS)
    if not R['R0']['passed']:
        verdict = 'invalid (R0)'
    elif plus:
        verdict = f'R+ 改善 ({",".join(plus)})'
    elif minus:
        verdict = 'R- 改善しない (閉じる)'
    else:
        Lc = pc['C']['L']['ci']
        verdict = 'R?→ 順位で改善の兆し' if Lc[0] > L_LINE else 'R?→ 改善しない寄り (閉じる)' if Lc[1] < L_LINE else 'R?→ 測定不能 (閉じる)'
    R['verdict'] = verdict
    # Step 3: 分子の特徴と ΔL (探索的)
    sd = pd.read_parquet(os.path.join(D, 'spec_diag.parquet'))
    f = sd.groupby(['panel', 'molecule_id']).agg(nh3_present=('nh3_present', 'mean'), nh3_rel=('nh3_rel', 'max'),
                                                 intact_rel=('intact_rel', 'max'), n_peaks=('n_peaks', 'median'), ce=('ce', 'median'),
                                                 frac_above=('frac_int_above_mh', 'mean'),
                                                 cos_mh=('cos_mh_max', 'mean') if 'cos_mh_max' in sd else ('n_peaks', 'size')).reset_index()
    pm = df.merge(f, on=['panel', 'molecule_id'], how='left')
    for v in VS:
        pm[f'dL_{v}'] = np.log10(pm.nh4_A_ll_rank) - np.log10(pm[f'nh4_{v}_ll_rank'])
        pm[f'dTop_{v}'] = (pm[f'nh4_{v}_ll_rank'] <= 25).astype(int) - (pm.nh4_A_ll_rank <= 25).astype(int)
    pm.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    st3 = []
    cap = json.load(open(os.path.join(EV, 'calib.json')))['cap_rel']
    for p, s in pm.groupby('panel'):
        cuts = dict(nh3_strong=s.nh3_rel >= cap, nh3_weak=(s.nh3_rel > 0) & (s.nh3_rel < cap), nh3_absent=s.nh3_rel == 0,
                    mass_lo=s.target < s.target.quantile(1 / 3), mass_hi=s.target >= s.target.quantile(2 / 3),
                    peaks_lo=s.n_peaks < s.n_peaks.median(), peaks_hi=s.n_peaks >= s.n_peaks.median(),
                    ce_lo=s.ce < s.ce.median(), ce_hi=s.ce >= s.ce.median())
        if s.cos_mh.notna().any() and s.has_mh.any():
            cuts.update(cos_hi=s.has_mh & (s.cos_mh >= 0.5), cos_lo=s.has_mh & (s.cos_mh < 0.5))
        for name, m in cuts.items():
            x = s[m]
            if len(x) == 0:
                continue
            row = dict(panel=p, group=name, n=int(len(x)), top25_A=round(float((x.nh4_A_ll_rank <= 25).mean()), 3))
            for v in ('C', 'D1', 'D2'):
                row[f'top25_{v}'] = round(float((x[f'nh4_{v}_ll_rank'] <= 25).mean()), 3)
                row[f'dL_{v}_mean'] = round(float(x[f'dL_{v}'].mean()), 3)
                if len(x) >= 8:
                    row[f'dL_{v}_ci'] = paired(np.log10(x.nh4_A_ll_rank), np.log10(x[f'nh4_{v}_ll_rank']))['ci']
            st3.append(row)
        for c in ('nh3_rel', 'intact_rel', 'n_peaks', 'ce', 'target', 'cos_mh', 'frac_above'):
            ok = s[c].notna()
            if ok.sum() >= 8:
                R.setdefault('spearman_dL_C', {}).setdefault(p, {})[c] = round(float(s.loc[ok, c].rank().corr(s.loc[ok, 'dL_C'].rank())), 3)
    pd.DataFrame(st3).to_csv(os.path.join(EV, 'step3.csv'), index=False)
    # Step 1 の要約 (spectrum 単位)
    agg = sd.groupby(['panel', 'has_mh']).agg(n_spec=('k', 'size'), n_mol=('molecule_id', 'nunique'), nh3_present=('nh3_present', 'mean'),
                                              nh3_rel_med_present=('nh3_rel', lambda x: float(np.median(x[x > 0])) if (x > 0).any() else np.nan),
                                              nh3_ge_cap=('nh3_rel', lambda x: float((x >= cap).mean())), nh3_is_base=('nh3_is_base', 'mean'),
                                              intact_present=('intact_present', 'mean'), intact_rel_med=('intact_rel', 'median'),
                                              frac_above_med=('frac_int_above_mh', 'median'), n_peaks_med=('n_peaks', 'median'),
                                              n_prepA_med=('n_peaks_prepA', 'median'), n_prepC_med=('n_peaks_prepC', 'median'), ce_med=('ce', 'median'),
                                              prec_ppm_med=('prec_ppm_vs_exact', 'median'), nh3_ppm_med=('nh3_ppm', 'median'))
    if 'cos_mh_max' in sd:
        agg = agg.join(sd.groupby(['panel', 'has_mh']).agg(cos_mh_med=('cos_mh_max', 'median'), cos_mh_frag_med=('cos_mh_frag_max', 'median'),
                                                           cos_mh_ce_near_med=('cos_mh_ce_near', 'median')))
    agg.round(4).to_csv(os.path.join(EV, 'spec_diag_summary.csv'))
    R['spec_diag'] = json.loads(agg.round(4).reset_index().to_json(orient='records'))
    json.dump(R, open(os.path.join(EV, 'read.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(dict(verdict=verdict, R0=R['R0'], primary={v: dict(top25=R['primary'][v]['top25'], L=R['primary'][v]['L'],
                                                                         up=R['primary'][v]['up'], down=R['primary'][v]['down']) for v in VS}),
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
