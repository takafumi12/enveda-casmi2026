"""PROP-056 起案時の入力の記述 (正解は読まない)。PROP §1.2 の表と、設計レビュー B2 の famous の位置・OLS の梃子の数字。

入力: data/processed/p054/mf/<panel>.parquet (p054_mf.py の出力: 25 本の pc_fz・mf・pop、正解の列は無い)
量 (list ≤ 25 本の中、list < 3 本の分子は除く):
  SD25(zf)・SD25(0.25·pop)・corr(zf, pop)・corr(mf, zf)・corr(mf, pop)・pop の実効の係数 b + 0.25 (中央値)
  arm ごと: ρ25(s, pop) (Spearman) と Pearson corr(s, pop) の中央値、1 位の候補の pop の平均、1 位が基準から替わる割合、
           famous (list の中で pop 最大の候補、同点は先頭) が 1 位 / 5 位以内にいる割合
  OLS の傾き b の中央値 (全 25 本 / famous を除いた 24 本)、famous の pop の list 内 z の中央値
  P⊥ と S3 の 1 位の一致率、P⊥ の s_new の分散のうち mf⊥ の項が占める割合 (中央値)
  J-np 模擬: P⊥ が 1 位を替える分子の、元の 1 位と新しい 1 位の pop の平均
C-shuf⊥ の seed の分子番号は mf 表の分子の並び (再生の p054 の規則とは分子集合がわずかに違う。記述用)。
出力: experiments/evidence/p056-prereg/describe.json・describe.csv
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p056_describe.py
"""
import json, os, sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p056_common import ARMS, POP_LAM, ALPHA, s_new, p_perp, resid, z25   # noqa: E402

ROOT = os.path.dirname(HERE)
MF = os.path.join(ROOT, 'data/processed/p054/mf')
EV = os.path.join(ROOT, 'experiments/evidence/p056-prereg')
PANELS = ['e180_400', 'e180_rest1172', 'mb116', 'jsim']


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else np.nan


def rho(a, b):
    return float(spearmanr(a, b)[0]) if a.std() > 1e-9 and b.std() > 1e-9 else np.nan


def panel_stats(panel):
    d = pd.read_parquet(os.path.join(MF, f'{panel}.parquet')).sort_values(['molecule_id', 'i'])
    assert len(d) > 0 and d['mf'].notna().any(), f'{panel}: mf 表が空'
    assert not {'truth', 'truth_key', 'pos'} & set(d.columns), '正解の列が入っている'
    rows, jchg = [], []
    for mi, (m, g) in enumerate(d.groupby('molecule_id', sort=True)):
        if len(g) < 3:
            continue
        fz = g['pc_fz'].to_numpy(np.float64)
        pop = g['pop'].to_numpy(np.float64)
        mf = np.nan_to_num(g['mf'].to_numpy(np.float64), nan=0.0)
        zf = fz - POP_LAM * pop
        assert np.allclose(zf, g['zf'].to_numpy(np.float64), atol=1e-6), f'{panel} {m}: zf が pc_fz − 0.25·pop と合わない'
        assert np.allclose(p_perp(fz, mf, pop, alpha=0.0), fz, atol=1e-7), f'{panel} {m}: α = 0 の恒等が崩れた'
        fam = int(np.argmax(pop))
        r, b = resid(zf, pop)
        keep = np.arange(len(pop)) != fam
        _, b_nf = resid(zf[keep], pop[keep])
        rec = dict(panel=panel, molecule_id=m, n=len(g), sd_zf=zf.std(), sd_pop=(POP_LAM * pop).std(),
                   corr_zf_pop=corr(zf, pop), corr_mf_zf=corr(mf, zf), corr_mf_pop=corr(mf, pop), eff_pop_coef=b + POP_LAM,
                   b=b, b_nofam=b_nf, fam_popz=float(z25(pop)[fam]))
        S = {a: s_new(a, fz, mf, pop, mi) for a in ARMS}
        for a, s in S.items():
            o = np.argsort(-s, kind='stable')
            rec[f'rho_{a}'] = rho(s, pop)
            rec[f'pearson_{a}'] = corr(s, pop)
            rec[f'top1pop_{a}'] = pop[o[0]]
            rec[f'top1chg_{a}'] = int(o[0] != 0)
            rec[f'fam1_{a}'] = int(o[0] == fam)
            rec[f'fam5_{a}'] = int(fam in o[:5])
        rec['top1_same_Pperp_S3'] = int(np.argmax(S['P⊥']) == np.argmax(S['S3']))
        if pop.std() >= 1e-9 and r.std() >= 1e-9:
            mo, _ = resid(mf, pop)
            g_sd = ((1 - ALPHA) * z25(r) + ALPHA * z25(mo)).std()
            mfpart = r.std() * ALPHA * z25(mo) / g_sd if g_sd > 1e-9 else np.zeros_like(mo)
            rec['mf_var_share_Pperp'] = float(mfpart.var() / S['P⊥'].var()) if S['P⊥'].var() > 0 else np.nan
        if panel == 'jsim' and rec['top1chg_P⊥']:
            jchg.append((pop[0], pop[np.argmax(S['P⊥'])]))
        rows.append(rec)
    t = pd.DataFrame(rows)
    med = lambda c: float(np.nanmedian(t[c]))
    mean = lambda c: float(np.nanmean(t[c]))
    out = dict(n_mol=len(t), sd_zf=med('sd_zf'), sd_025pop=med('sd_pop'), corr_zf_pop=med('corr_zf_pop'),
               corr_mf_zf=med('corr_mf_zf'), corr_mf_pop=med('corr_mf_pop'), eff_pop_coef=med('eff_pop_coef'),
               b_all=med('b'), b_nofamous=med('b_nofam'), famous_pop_z=med('fam_popz'),
               top1_same_Pperp_S3=mean('top1_same_Pperp_S3'), mf_var_share_Pperp=med('mf_var_share_Pperp'),
               arms={a: dict(rho=med(f'rho_{a}'), pearson=med(f'pearson_{a}'), top1_pop=mean(f'top1pop_{a}'),
                             top1_changed=mean(f'top1chg_{a}'), famous_top1=mean(f'fam1_{a}'), famous_top5=mean(f'fam5_{a}'))
                     for a in ARMS})
    if panel == 'jsim':
        j = np.array(jchg)
        out['jsim_Pperp_top1_changed'] = dict(n=len(j), pop_old=float(j[:, 0].mean()), pop_new=float(j[:, 1].mean()))
    return out, t


def main():
    os.makedirs(EV, exist_ok=True)
    res, tabs = {}, []
    for p in PANELS:
        res[p], t = panel_stats(p)
        tabs.append(t)
        a = res[p]['arms']
        print(f"{p}: n {res[p]['n_mol']} | ρ base {a['base']['rho']:.2f} S3 {a['S3']['rho']:.2f} P-coef {a['P-coef']['rho']:.2f} "
              f"P⊥ {a['P⊥']['rho']:.2f} C-shuf⊥ {a['C-shuf⊥']['rho']:.2f} | famous 1 位 base {a['base']['famous_top1']:.3f} "
              f"P⊥ {a['P⊥']['famous_top1']:.3f} S3 {a['S3']['famous_top1']:.3f} | 5 位内 base {a['base']['famous_top5']:.3f} "
              f"P⊥ {a['P⊥']['famous_top5']:.3f} S3 {a['S3']['famous_top5']:.3f} | b {res[p]['b_all']:.3f} / 除 famous {res[p]['b_nofamous']:.3f}")
    json.dump(res, open(os.path.join(EV, 'describe.json'), 'w'), ensure_ascii=False, indent=1)
    pd.concat(tabs).to_csv(os.path.join(EV, 'describe.csv'), index=False)
    print('->', EV)


if __name__ == '__main__':
    main()
