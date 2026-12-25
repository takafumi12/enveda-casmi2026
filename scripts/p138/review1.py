"""PROP-138 考察レビュー 1 巡目の反映 (p138-review1、記述。判定は変えない)。

  B1  : 「遠い帯で得 / 損」のラベルが遠い帯に特有かの添え書き (farband.specificity) を実際の腕の対で。p133 の D − C (判定の器の
        verdict positive) は C1 で得・C2 全体で損の交換で「遠い帯で損」と出る例
  B2  : §3.4 の引き直し (施策の模型: 遠い帯の C2 だけに得 g。D_EV1 の差 0.239·g・SE 0.0024、D_far の差 0.6·g・SE 0.0024 × 比、
        相関 ρ、2M 回) を evidence に残す。比 1.60 / 1.87、ρ 0.6 と SE の比から出る 1/比
  M3  : 分子ごとの seed の分散 (δ@up1 の 16 seed) を層 × 帯で。C2 だけの Σw²/n の比 (重み一様) と、分散を重みに入れた床の比の予測
  m5  : K1 (D3 の C2) で遠い帯の印 (分子ごと) が割る塊の割合
  m6  : EV1 の C2 の帯ごとの候補の数 (p134/feat117/ev1 の分子ごとの行数)
出力: experiments/evidence/p138-review1/review1.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p138/review1.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import farband as FB  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p138-review1')
SEEDS16 = [7, 17, 27, 37, 47, 57, 67, 77, 87, 97, 107, 117, 127, 137, 147, 157]
T0 = time.time()


def b1():
    J = pd.read_parquet(os.path.join(PR, 'p133/fit/judge/ev1_per_mol.parquet'))
    jj = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-s2/judge.json')))
    out = {}
    for a, b in [('D', 'C'), ('X', 'A_prime'), ('D_r3', 'A_prime'), ('C_a', 'A_prime')]:
        R = FB.band_contrast(J, a, b)            # verdict はその場で (器の verdict と食い違いうる、m2)
        near = {c: R['cells'][c]['near']['pt'] for c in ('C2a', 'C2b')}
        far = {c: R['cells'][c]['far']['pt'] for c in ('C2a', 'C2b')}
        out[f'{a}-{b}'] = dict(summary=FB.summary_line(R), reading=R['reading']['far'], specific=R['reading']['specific'],
                               d_ev1_verdict_here=R['reading']['d_ev1_verdict'], C1=R['cells']['C1']['all']['pt'],
                               far=far, near=near, F_minus_A=R['F_minus_A'])
    out['note'] = 'p133-s2 の judge.json の D − C の D_EV1 の verdict は器で positive (CI [+0.0015, +0.0105])。ラベルは C1 の得と C2 全体の損の交換から出る'
    dc = jj['pairs']['D-C']
    out['judge_D_C'] = {c: {k: dc[c][k] for k in ('pt', 'lo_s', 'hi_s')} for c in dc if isinstance(dc[c], dict) and 'pt' in dc[c]}
    out['judge_D_C']['verdict'] = jj['verdict'].get('D-C') if isinstance(jj.get('verdict'), dict) else None
    return out


def b2(n=2_000_000, seed=20261112):
    se_ev1, line_tie, line_far = 0.0024, 0.0022, FB.LINE_FAR
    rng = np.random.default_rng(seed)
    res = []
    for ratio in (1.60, 1.87):
        for rho in (0.6, round(1 / ratio, 3)):
            z1 = rng.standard_normal(n); z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
            se_far = se_ev1 * ratio
            for g in (0.0, 0.01, 0.02, 0.03, 0.05):
                e = 0.239 * g + se_ev1 * z1; f = 0.6 * g + se_far * z2
                pos_e = (e - 1.96 * se_ev1 > 0) & (e >= line_tie); neg_e = e + 1.96 * se_ev1 < 0
                tie = ~pos_e & ~neg_e
                pos_f = (f - 1.96 * se_far > 0) & (f >= line_far)
                res.append(dict(ratio=ratio, rho=rho, g=g, p_tie=float(tie.mean()), p_far_pos_given_tie=float((tie & pos_f).sum() / max(tie.sum(), 1)),
                                p_tie_and_far_pos=float((tie & pos_f).mean())))
    return dict(model='遠い帯の C2 だけに得 g。D_EV1 の差 = 0.239·g、SE 0.0024 (CI に τ を足さない)。D_far の差 = 0.6·g、SE 0.0024 × 比。'
                      'positive = CI が 0 を除き点 ≥ 線 (D_EV1 0.0022・D_far 0.0031)', n=n, seed=seed, table=res)


def m3():
    P = pd.read_parquet(os.path.join(PR, 'p134/fit/pred/ev1_per_mol.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    tc = FB.load_tc(P.molecule_id).tc_up.values
    far = tc < FB.CUT
    S = P[[f's{s}' for s in SEEDS16]].values
    v = S.var(1, ddof=1)
    lay = P.layer.values
    tab = {}
    for c in ('C1', 'C2a', 'C2b'):
        for nm, m in (('far', far), ('near', ~far), ('all', np.ones(len(P), bool))):
            mk = (lay == c) & m
            tab[f'{c}|{nm}'] = dict(n=int(mk.sum()), seed_var_mean=float(v[mk].mean()), rr_mean=float(S[mk].mean()))
    # Σw²/n (分子ごとの分散が一様) の比: C2 だけ / C1 込み (起案の 1.65)
    n = {k: tab[k]['n'] for k in tab}
    w2n_A = 0.09 / n['C2a|all'] + 0.09 / n['C2b|all']
    w2n_F = 0.09 / n['C2a|far'] + 0.09 / n['C2b|far']
    w2n_ev1 = 0.04 / n['C1|all'] + w2n_A
    w2n_F_c1 = 0.04 / n['C1|far'] + w2n_F
    # seed の分散を重みに入れた床の比の予測 (D_far / D_EV1): Σ w² · mean(var) / n
    def vq(cells):
        return sum(w ** 2 * tab[k]['seed_var_mean'] / tab[k]['n'] for k, w in cells)
    pf = vq([('C2a|far', 0.3), ('C2b|far', 0.3)]); pe = vq([('C1|all', 0.2), ('C2a|all', 0.3), ('C2b|all', 0.3)])
    pA = vq([('C2a|all', 0.3), ('C2b|all', 0.3)])
    return dict(table=tab, se_ratio_uniform=dict(far_over_A_C2only=float(np.sqrt(w2n_F / w2n_A)), far_over_ev1_C2only=float(np.sqrt(w2n_F / w2n_ev1)),
                                                 draft_165=dict(sum_w2n_far_with_C1=w2n_F_c1, sum_w2n_ev1=w2n_ev1, ratio=float(np.sqrt(w2n_F_c1 / w2n_ev1)))),
                floor_ratio_pred_seedvar=dict(far_over_ev1=float(np.sqrt(pf / pe)), far_over_A=float(np.sqrt(pf / pA))),
                floor_ratio_measured=json.load(open(os.path.join(ROOT, 'experiments/evidence/p138-s1/s1.json')))['floor']['ratio_far_over_ev1'],
                note='seed の分散は δ@up1 の 16 seed の分子ごとの不偏分散。床 (8 / 8 の差の RMS) は Σ w²·var/n に比例する見込み')


def m5():
    import pre
    k1 = pre.load_k1()                       # pre.py と同じ K1 の表 (塊 cl・近さ tc_up)
    assert {'cl', 'tc_up', 'layer'} <= set(k1.columns)
    out = {}
    for c in ('C2a', 'C2b'):
        g = k1[k1.layer == c]
        far = g.tc_up < FB.CUT
        s = g.assign(far=far).groupby('cl').far.agg(['min', 'max', 'size'])
        split = s['min'] != s['max']
        out[c] = dict(n_mol=int(len(g)), n_cl=int(len(s)), n_cl_split=int(split.sum()), frac_cl_split=float(split.mean()),
                      frac_mol_in_split=float(s.loc[split, 'size'].sum() / len(g)), n_cl_multi=int((s['size'] > 1).sum()))
    return out


def m6():
    """候補の数 (分子ごとの候補 pool の行数、同じ式・質量の候補の多さの代理) を EV1 の C2 の層 × 帯で"""
    fe = pd.read_parquet(os.path.join(PR, 'p134/feat117/ev1.parquet'), columns=['molecule_id'])
    nc = fe.groupby(fe.molecule_id.astype(str)).size().rename('n_cand')
    T = FB.load_tc().reset_index()
    T = T.merge(nc, left_on='molecule_id', right_index=True, how='left')
    out = {}
    for c in ('C2a', 'C2b'):
        for nm, m in (('far', T.tc_up < FB.CUT), ('near', T.tc_up >= FB.CUT)):
            g = T[(T.layer == c) & m]
            out[f'{c}|{nm}'] = dict(n=int(len(g)), n_with_pool=int(g.n_cand.notna().sum()), n_cand_med=float(g.n_cand.median()),
                                    n_cand_q25=float(g.n_cand.quantile(.25)), n_cand_q75=float(g.n_cand.quantile(.75)))
    return out


def main():
    os.makedirs(EV, exist_ok=True)
    R = dict(prop='PROP-138', id='p138-review1')
    R['B1'] = b1(); print('B1', {k: v['summary'] for k, v in R['B1'].items() if isinstance(v, dict) and 'summary' in v}, flush=True)
    R['B2'] = b2(); print('B2 done', flush=True)
    R['M3'] = m3(); print('M3', R['M3']['se_ratio_uniform'], R['M3']['floor_ratio_pred_seedvar'], flush=True)
    R['m5'] = m5(); print('m5', R['m5'], flush=True)
    R['m6'] = m6(); print('m6', R['m6'], flush=True)
    R['sec'] = round(time.time() - T0, 1)
    json.dump(R, open(os.path.join(EV, 'review1.json'), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
