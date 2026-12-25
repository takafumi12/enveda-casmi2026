"""PROP-086 考察レビュー 1 巡目の集計 (I2・I3・m3、ledger p086-g0-review、記述)。.venv (rdkit 2026.3.3、casmi.metric の key)。

I2: h̄_w の bootstrap (P0・Pall の平均をそれぞれ resample して min(0, ·, ·))、f ごとの損益分岐の h、分岐より悪い側の割合、MB116 全体の差の内訳
I3: MB116 の門の外・枠あり・未昇格の 31 分子を合意 7 / 不合意 24 に分け、engine 2 の list (混ぜた採点 e2k25 / 本線 p071) の中の正解の順位を比べる。
    E180 MH の panel の中だけの LR+、兄弟の有無で分けた得、目標 39 分子の rel (最終 1 位になった / ならない)
m3: 目標 39 分子のうち P+ で 2 位に止まった分子の c19 の 1 位の出どころ (v の 2 位 b1 / engine 2 の 1 位 / その他)、
    MB116 で合意して昇格し、いまも最終 1 位の分子数 (派生 ⑥ の損の側)
出力: experiments/evidence/p086-g0/review.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p086_review.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p086-g0')
W_MH, FS, PI, QW, QU = 0.788, (0.25, 0.40, 0.52), 0.33, 0.23, 0.33


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    G = json.load(open(os.path.join(EV, 'g0.json')))
    R = pd.read_parquet(os.path.join(EV, 'per_molecule.parquet'))
    PREP = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p086-prep/per_molecule.parquet')).set_index('molecule_id')
    exp = {}
    for p in ('e180_400', 'e180_rest1172', 'mb116'):
        for k, v in json.load(open(os.path.join(ROOT, 'data/processed/p086/replay', p, 'expected_sets.json'))).items():
            exp.setdefault(k, set()).update(v)
    out = {}
    # ---------------- I2
    mb = R.panel == 'mb116'
    agree = set(PREP[PREP.agree_c15].index)
    hp0 = (-R[mb & R.molecule_id.isin(exp['P0']) & R.molecule_id.isin(agree)]['d_P0']).values
    hpa = R[mb & R.molecule_id.isin(exp['Pall'])]['d_Pall'].values
    e_adj = W_MH * G['layers']['P+']['E180_MH']['dmrr'] + (1 - W_MH) * G['layers']['P+']['E180_noMH']['dmrr']
    rng = np.random.default_rng(0)
    bs = np.minimum(0, np.minimum(hp0[rng.integers(0, len(hp0), (4000, len(hp0)))].mean(1), hpa[rng.integers(0, len(hpa), (4000, len(hpa)))].mean(1)))
    be = {str(f): -f * e_adj / ((1 - f) * PI * QW) for f in FS}
    be_up = {str(f): -f * e_adj / ((1 - f) * PI * QU) for f in FS}
    out['I2'] = dict(h_w=G['h_w']['h_w'], h_w_ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                     n_nonzero=dict(P0=int((hp0 != 0).sum()), Pall=int((hpa != 0).sum())), Pall_values=sorted(map(float, hpa[hpa != 0])),
                     breakeven_h=be, breakeven_h_qw_upper=be_up,
                     frac_boot_worse=dict({str(f): float((bs < be[str(f)]).mean()) for f in FS},
                                          **{f'{f}_qw_upper': float((bs < be_up[str(f)]).mean()) for f in FS}))
    M = R[mb & (R['d_P+'] != 0)]
    out['I2']['mb116_all_movers'] = [dict(molecule_id=r.molecule_id, pep=r.pep, r_none=r.r_none, r_Pplus=r['r_P+'], d=float(r['d_P+'])) for _, r in M.iterrows()]
    # ---------------- I3: engine 2 の list の中の正解の順位
    T = S85.truth_tables()
    L85 = json.load(open(os.path.join(ROOT, 'data/processed/p085/e2/e2k25/mb116/eng_lists.json')))
    L71 = json.load(open(os.path.join(ROOT, 'data/processed/p071/e2/new/mb116/eng_lists.json')))
    np31 = sorted(m for m in exp['Pall'] if m.startswith('mb') or m in set(R[mb].molecule_id))
    np31 = [m for m in np31 if m in set(R[mb].molecule_id)]
    assert len(np31) == 31, len(np31)
    Rk = S85.Ranker([(m, L85[m]['smiles']) for m in np31] + [(m, L71[m]['smiles']) for m in np31], T)
    rows = []
    for m in np31:
        r85, _ = Rk.rank(m, L85[m]['smiles'], n=40)
        r71, _ = Rk.rank(m, L71[m]['smiles'], n=40)
        rows.append(dict(molecule_id=m, agree=m in exp['P+'], pep=bool(PREP.at[m, 'pep']) if m in PREP.index else None, r_e2_mix=r85, r_e2_p071=r71))
    X = pd.DataFrame(rows)

    def summ(g):
        return dict(n=int(len(g)), top1_mix=int((g.r_e2_mix == 1).sum()), top2_mix=int((g.r_e2_mix <= 2).sum()),
                    absent_mix=int(g.r_e2_mix.isna().sum()), median_mix=(float(g.r_e2_mix.median()) if g.r_e2_mix.notna().any() else None),
                    top1_p071=int((g.r_e2_p071 == 1).sum()), top2_p071=int((g.r_e2_p071 <= 2).sum()),
                    ranks_mix=sorted([int(x) if pd.notna(x) else 99 for x in g.r_e2_mix]))
    out['I3'] = dict(mb116_not_promoted=dict(agree=summ(X[X.agree]), disagree=summ(X[~X.agree]),
                                             by_pep={str(k): dict(agree=summ(g[g.agree]), disagree=summ(g[~g.agree])) for k, g in X.groupby('pep')}))
    out['I3']['lr'] = dict(cross_panel=dict(TPR=39 / 49, FPR=QW, LR=(39 / 49) / QW), e180_mh_only=dict(TPR=39 / 49, FPR=10 / 33, LR=(39 / 49) / (10 / 33)),
                           note='LR+ > 損益分岐 は D > 0 の言い換え (同じ量から作る)')
    mh = R[S85.layer_mask(R, 'E180_MH')]
    out['I3']['e180_mh_by_sib'] = {str(k): dict(n=int(len(g)), dmrr=float(g['d_P+'].mean())) for k, g in mh.groupby('sib')}
    t39 = R[R.target39]
    out['I3']['target39_rel_median'] = dict(top1=float(t39[t39['r_P+'] == 1].rel.median()), rest=float(t39[t39['r_P+'] != 1].rel.median()))
    # ---------------- m3
    stuck = t39[t39['r_P+'] == 2].molecule_id.tolist()
    src = {}
    for p in ('e180_400', 'e180_rest1172'):
        V = pd.read_parquet(os.path.join(ROOT, 'data/processed/p086/replay', p, 'p086_variants.parquet'))
        V = V[(V.arm == 'P+') & V.variant.isin(['v4', 'c19', 'post'])]
        D = {(v, m): s for v, m, s in zip(V.variant, V.molecule_id.astype(str), V.smiles.astype(str))}
        E = json.load(open(os.path.join(ROOT, 'data/processed/p071/e2/new', p, 'eng_lists.json')))
        for m in stuck:
            if ('c19', m) not in D:
                continue
            c1 = D[('c19', m)].split(';')[0]; v = D[('v4', m)].split(';')
            e = (E.get(m) or {}).get('smiles') or []
            src[m] = 'v_b1' if len(v) > 1 and c1 == v[1] else ('e2_top1' if e and c1 == e[0] else ('v_other' if c1 in v else ('e2_other' if c1 in e else 'other')))
    out['m3'] = dict(stuck_rank2=len(stuck), c19_top1_source={k: int(sum(1 for x in src.values() if x == k)) for k in sorted(set(src.values()))},
                     note='文字列で照合 (同じ key の別表記は other に落ちうる)')
    P76 = S85.per76()
    risk = [m for m in R[mb].molecule_id if m in exp['P0'] and m in agree and P76.at[m, 'r_post'] == 1]
    out['m3']['mb116_promoted_agree_final_top1'] = len(risk)
    json.dump(out, open(os.path.join(EV, 'review.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
