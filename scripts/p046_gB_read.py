"""PROP-046 g-B の読み: p046_gB.py の per_molecule を群ごとに集計し、§3.1 の規則 (B0-B3、p046-prereg で固定) を当てる。

届く = runner と同じ walk の K = 100 の list で正解が 25 位以内。群 = MH / H2O / NH4 / Na / K (標本の層)。
  B0: orig の list の位置 = GPU の t_pc100 の分子 ≥ 90% (満たさなければ invalid)
  B1: 群 H2O・NH4・Na のどれかで max(lbl, shift) の届く率 − orig の届く率 ≥ +0.25 → 直せる型 (入力の変換)
  B2: 無し群 (H2O・NH4・Na・K) の orig で届かない分子のうち、窓にあるが pass-2 に入らない ≥ 30% かつ その中で全窓の f.z 順位 ≤ 25 が半分以上
      → 直せる型 (深さ)
  B3: どちらでもない → この経路では直せない型
出力: experiments/evidence/p046-gB/gB.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p046_gB_read.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EV = os.path.join(ROOT, 'experiments/evidence/p046-gB')
NOMH = ['H2O', 'NH4', 'Na', 'K']
B1_TH, B2_FRAC = 0.25, 0.30


def main():
    df = pd.read_parquet(os.path.join(EV, 'per_molecule.parquet'))
    meta = json.load(open(os.path.join(EV, 'gB_meta.json')))
    df['reach'] = df.list_pos.notna() & (df.list_pos <= 25)
    df['rr'] = np.where(df.reach, 1.0 / df.list_pos.fillna(1e9), 0.0)
    R = dict(n_mol=int(df.molecule_id.nunique()), identity=meta['identity_list_pos'])
    R['B0_pass'] = bool(meta['identity_list_pos']['frac'] >= 0.90)
    tab = {}
    for (g, v), s in df.groupby(['group', 'variant']):
        tab.setdefault(g, {})[v] = dict(n=len(s), reach25=round(float(s.reach.mean()), 3), mrr_pclist=round(float(s.rr.mean()), 4),
                                        in_pass2=round(float(s.in_pass2.mean()), 3), fz_pct_med=round(float(s.fz_pct.median()), 4),
                                        fz_rank_med=float(s.fz_rank_full.median()), p1_rank_med=float(s.p1_rank.median()),
                                        bit_auc_med=round(float(s.bit_auc.median()), 4), n_window_med=float(s.n_window.median()))
    R['table'] = tab
    # B1
    b1 = {}
    for g in ('H2O', 'NH4', 'Na'):
        o = tab[g]['orig']['reach25']
        best = max(tab[g]['lbl']['reach25'], tab[g]['shift']['reach25'])
        b1[g] = dict(orig=o, best_relabel=best, gain=round(best - o, 3), pass_=bool(best - o >= B1_TH))
    R['B1'] = b1
    R['B1_pass'] = any(x['pass_'] for x in b1.values())
    # B2 と届かない理由の内訳 (orig)
    o = df[(df.variant == 'orig') & df.group.isin(NOMH)]
    miss = o[~o.reach]
    kinds = dict(window_miss=int((~miss.in_window).sum()),
                 not_in_pass2=int((miss.in_window & ~miss.in_pass2.fillna(False).astype(bool)).sum()),
                 in_pass2_low=int((miss.in_window & miss.in_pass2.fillna(False).astype(bool)).sum()))
    cut = miss[miss.in_window & ~miss.in_pass2.fillna(False).astype(bool)]
    R['B2'] = dict(n_miss=len(miss), kinds=kinds, frac_not_in_pass2=round(kinds['not_in_pass2'] / max(len(miss), 1), 3),
                   cut_fz_rank_le25=int((cut.fz_rank_full <= 25).sum()), n_cut=len(cut))
    R['B2_pass'] = bool(R['B2']['frac_not_in_pass2'] >= B2_FRAC and len(cut) and (cut.fz_rank_full <= 25).mean() >= 0.5)
    mo = df[(df.variant == 'orig') & (df.group == 'MH')]
    mm = mo[~mo.reach]
    R['MH_miss_kinds'] = dict(n_miss=len(mm), window_miss=int((~mm.in_window).sum()),
                              not_in_pass2=int((mm.in_window & ~mm.in_pass2.fillna(False).astype(bool)).sum()))
    R['verdict'] = ('invalid' if not R['B0_pass'] else 'fixable-input' if R['B1_pass'] else 'fixable-depth' if R['B2_pass']
                    else 'not-fixable-in-this-route')
    json.dump(R, open(os.path.join(EV, 'gB.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(R, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
