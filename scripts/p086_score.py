"""PROP-086 gate 0 段 0 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。規則 experiments/evidence/p086-prereg/rules.json。

入力: data/processed/p086/replay/<panel>/{p086_variants.parquet,p086_meta.json,expected_sets.json} (scripts/p086_replay.py)
出力: experiments/evidence/p086-g0/{g0.json,per_molecule.parquet}
  腕ごと・層ごとの ΔMRR (paired bootstrap 2,000、95% と 98.75% CI)・上がる/下がる/触った、h̄_w (P0・Pall)、D(f) (q_w 点・上端)、
  拒否、(a)(a_up)(b)(c)、予言 (ii)、LR+、記述 (085 型の D・MB116 全体の D)、予測の登録し直しの値。identity (1)(4) もここで assert。
--base p084 (U7): 入力 data/processed/p086/replay_p084/、出力 experiments/evidence/p086-u7/。identity (1) は再生の段で p084 の再生の new:r150
  (と p076) と文字列一致を assert 済みなので、ここでは p076 の r_post との照合をしない。identity (4) (p086-prep との一致) は p071 の土台だけ。
  予言 (ii) は事前の目標 39 分子 (p071 の合意で定義) と、p084 の合意で作り直した目標の分子の両方で読む。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p086_score.py [--base p084]
"""
import hashlib, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402  (Ranker・truth_tables・toks・rr・layer_mask・per76)

OUT = os.path.join(ROOT, 'data/processed/p086')
EV = os.path.join(ROOT, 'experiments/evidence/p086-g0')
RULES = os.path.join(ROOT, 'experiments/evidence/p086-prereg/rules.json')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
ARMS = ('P+', 'P0', 'Pall', 'A-', 'R', 'Rb')
W_MH, FS = 0.788, (0.25, 0.40, 0.52)
LAYERS = ('E180_MH', 'E180_noMH', 'E180_sibless', 'E180', 'MB116', 'MB116_nonpep')


def boot_ci(d, alphas=(0.05, 0.0125), n=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return {str(a): [float(np.quantile(bs, a / 2)), float(np.quantile(bs, 1 - a / 2))] for a in alphas}


def main(base='p071'):
    global OUT, EV
    if base == 'p084':
        EV = os.path.join(ROOT, 'experiments/evidence/p086-u7')
    RP = os.path.join(OUT, 'replay' if base == 'p071' else 'replay_p084')
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    raw = open(RULES, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha.startswith('1868c942'), sha
    rules = json.loads(raw)
    T = S85.truth_tables()
    B = S85.per76()
    PREP = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p086-prep/per_molecule.parquet')).set_index('molecule_id')
    rows, meta, exp = [], {}, {}
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(RP, panel, 'p086_variants.parquet'))
        V = V[V.variant == 'post']
        S = {a: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for a, g in V.groupby('arm')}
        assert set(S) == {'none'} | set(ARMS), set(S)
        meta[panel] = json.load(open(os.path.join(RP, panel, 'p086_meta.json')))
        E = json.load(open(os.path.join(RP, panel, 'expected_sets.json')))
        for k, v in E.items():
            exp.setdefault(k, set()).update(v)
        Rk = S85.Ranker([(m, S85.toks(S[a][m])) for a in S for m in S[a]], T)
        for m in S['none']:
            r0, k0 = Rk.rank(m, S85.toks(S['none'][m]))
            r76 = B.at[m, 'r_post']
            assert base == 'p084' or (r0 is None and pd.isna(r76)) or r0 == r76, ('identity (1)', m, r0, r76)
            row = dict(panel=panel, molecule_id=m, r_none=r0)
            for a in ARMS:
                r1, k1 = Rk.rank(m, S85.toks(S[a][m]))
                row[f'r_{a}'] = r1; row[f'touched_{a}'] = S['none'][m] != S[a][m]
            rows.append(row)
    R = pd.DataFrame(rows).merge(B[['panel', 'has_mh', 'sib', 'pep', 'gate', 'promoted', 'rel', 'r_pc_c15']].reset_index(), on=['panel', 'molecule_id'])
    R['rr_none'] = R.r_none.map(S85.rr)
    for a in ARMS:
        R[f'd_{a}'] = R[f'r_{a}'].map(S85.rr) - R.rr_none
    # identity (4): 合意の入力 = p086-prep と一致 (P+ の期待の集合 = prep の 門の外 ∧ 旗なし ∧ 合意)
    pp = PREP[(PREP.gate != 'untouched') & ~PREP.promoted & PREP.agree_c15]
    if base == 'p071':
        assert set(pp.index) == exp['P+'], ('identity (4)', len(pp), len(exp['P+']))
    R['in_Pplus'] = R.molecule_id.isin(exp['P+'])
    R['target39'] = R.molecule_id.isin(set(PREP[(PREP.gate != 'untouched') & ~PREP.promoted & PREP.agree_c15 & PREP.top_c15_truth & PREP.has_mh
                                                  & PREP.panel.str.startswith('e180')].index))
    assert R.target39.sum() == 39, R.target39.sum()
    # 合意で新しく昇格する E180 MH の正解の 1 位 (この土台の合意で作り直した目標)
    R['target_base'] = R.in_Pplus & R.panel.str.startswith('e180') & R.has_mh & (R.r_pc_c15 == 1)
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)

    def lay(a):
        out = {}
        for L in LAYERS:
            sub = R[S85.layer_mask(R, L)]
            d = sub[f'd_{a}'].values
            out[L] = dict(n_mol=int(len(sub)), base_mrr=round(float(sub.rr_none.mean()), 4), dmrr=float(d.mean()), ci=boot_ci(d),
                          touched=int(sub[f'touched_{a}'].sum()), up=int((d > 0).sum()), down=int((d < 0).sum()))
        return out
    layers = {a: lay(a) for a in ARMS}
    mb = R.panel == 'mb116'
    p0_set = R[mb & R.molecule_id.isin(exp['P0'] - exp['A-'])]     # 旗 ∧ 合意 (= P0 の集合 − A- の集合、この土台の合意)
    pall_set = R[mb & R.molecule_id.isin(exp['Pall'])]
    h_p0 = float((-p0_set['d_P0']).mean())          # 昇格の値 = RR(none) − RR(P0)
    h_pall = float(pall_set['d_Pall'].mean())        # RR(Pall) − RR(none)
    h_w = min(0.0, h_p0, h_pall)
    D = rules['D']; pi, qw, qu = D['pi'], D['q_w_point'], D['q_w_upper']
    m = {L: layers['P+'][L]['dmrr'] for L in LAYERS}
    e_adj = W_MH * m['E180_MH'] + (1 - W_MH) * m['E180_noMH']
    Dp = {str(f): f * e_adj + (1 - f) * pi * qw * h_w for f in FS}
    Dup = 0.40 * e_adj + 0.60 * pi * qu * h_w
    D85 = {str(f): f * e_adj + (1 - f) * m['MB116_nonpep'] for f in FS}
    Dmb = {str(f): f * e_adj + (1 - f) * m['MB116'] for f in FS}
    rej = {L: bool(layers['P+'][L]['touched'] >= 10 and layers['P+'][L]['ci']['0.05'][1] < 0) for L in ('MB116_nonpep', 'E180_sibless')}
    a_ok = all(v >= 0 for v in Dp.values()); aup_ok = Dup >= 0
    c_ok = layers['P+']['E180_MH']['ci']['0.0125'][0] > 0
    t39 = R[R.target39]
    mh = R[S85.layer_mask(R, 'E180_MH')]
    g_mh = float(mh['d_P+'].sum()); g39 = float(t39['d_P+'].sum())
    top1_39 = int((t39['r_P+'] == 1).sum())
    pred = dict(target39_final_top1_none=int((t39.r_none == 1).sum()), target39_final_top1_Pplus=top1_39,
                target39_gain_rr=g39, e180_mh_gain_rr=g_mh, share=(g39 / g_mh if g_mh else float('nan')),
                r_dist_Pplus={str(k): int(v) for k, v in t39['r_P+'].fillna(99).value_counts().sort_index().items()},
                hit=bool(top1_39 >= 10 and g_mh > 0 and g39 / g_mh >= 0.70), miss=bool(top1_39 <= 5))
    gbar = g39 / 39
    lr = dict(TPR=39 / 49, FPR=qw, LR=(39 / 49) / qw)
    # 損益分岐 LR+*: D(f) = 0 となる合意の精度の比 (記述)。E180 MH の未昇格 82 分子のうち 1 位が正解の層を正例とみなした近似
    lr['breakeven'] = {str(f): (abs(h_w) * (1 - f) * pi / (f * W_MH * gbar * (49 / 408))) if gbar > 0 and h_w < 0 else 0.0 for f in FS}
    # 予測の登録し直し (LB の前に submission-p086-rule へ写す値)
    w_e = R.loc[S85.layer_mask(R, 'E180_MH'), 'd_P+'].values * W_MH
    var_e = float(np.var(np.concatenate([w_e, R.loc[S85.layer_mask(R, 'E180_noMH'), 'd_P+'].values * (1 - W_MH)])))
    hv = np.concatenate([-p0_set['d_P0'].values, pall_set['d_Pall'].values])
    var_pool = float(np.var(pi * qw * hv)) if len(hv) else 0.0
    se_lb = float(np.sqrt(0.4 * var_e + 0.6 * var_pool) / np.sqrt(400))
    center = 0.3 * Dp['0.4']
    band = [0.1 * Dp['0.25'] - 2 * se_lb, 0.6 * Dp['0.52'] + 2 * se_lb]
    line = 'standard (Δ1 ≥ +0.003)' if center >= 0.003 else 'relaxed (Δ1 > −0.003)'
    tb = R[R.target_base]
    pred['target_base'] = dict(n=int(len(tb)), final_top1_none=int((tb.r_none == 1).sum()), final_top1_Pplus=int((tb['r_P+'] == 1).sum()),
                               gain_rr=float(tb['d_P+'].sum()), share=(float(tb['d_P+'].sum()) / g_mh if g_mh else float('nan')),
                               overlap_target39=int((tb.target39).sum()))
    out = dict(base=base, rules_sha256=sha,
               replay_meta={p: dict(secs=v['secs'], expected_sets=v['arms'].get('expected_sets'),
                                    arms={a: dict(diff_vs_p076=x.get('diff_vs_p076'), merge=x.get('merge'), xf=(x.get('xf') or {}).get('n_moved'),
                                                  r2=(x.get('r2') or {}).get('n_changed'), p086_health=x.get('p086_health'),
                                                  p070_health=(x.get('p070_health') or {}).get('agree86'))
                                          for a, x in v['arms'].items() if a != 'expected_sets'}) for p, v in meta.items()},
               layers=layers, h_w=dict(P0=dict(n=int(len(p0_set)), n_nonpep=int((p0_set.pep == False).sum()), mean=h_p0),
                                       Pall=dict(n=int(len(pall_set)), n_nonpep=int((pall_set.pep == False).sum()), mean=h_pall), h_w=h_w),
               D=Dp, D_up_040=Dup, D_desc_085=D85, D_desc_mb116_all=Dmb, reject=rej,
               a=a_ok, a_up=aup_ok, b=not any(rej.values()), c=c_ok, lb_candidate=bool(a_ok and aup_ok and not any(rej.values()) and c_ok),
               prediction_ii=pred, lr=lr, forecast=dict(center=center, band=band, se_lb=se_lb, line=line))
    json.dump(out, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: out[k] for k in ('h_w', 'D', 'D_up_040', 'reject', 'a', 'a_up', 'b', 'c', 'lb_candidate', 'prediction_ii', 'lr', 'forecast')},
                     ensure_ascii=False, indent=1, default=str))
    for a in ARMS:
        print(a, {L: (round(v['dmrr'], 4), [round(x, 4) for x in v['ci']['0.05']], v['up'], v['down']) for L, v in layers[a].items()})
    print('verdict: lb_candidate =', out['lb_candidate'], flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', choices=['p071', 'p084'], default='p071')
    main(ap.parse_args().base)
