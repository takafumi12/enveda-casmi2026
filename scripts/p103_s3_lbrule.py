"""PROP-103 段 3 の提出版 δ′4 (casmi26-p103s-src、NB sha 3974382a) の LB の線を LB の前に登録する (.venv、rdkit 2026.3.3、casmi.metric の key)。

§3 段 3 の「配線の帯」: Δ′_LB = LB(δ′4) − LB(δ4 = 0.425、submission-p102-lb) が 中心 ± 1.96·√(SE_LB² + τ²) の内なら配線は正しい。τ = 0.010。
  中心 (主) = §3 の事前の定義どおり P2 の Pc (§3 段 2 の R2 の分岐で 2 本の平均、ledger p103-s2-p2 の d_E1 +0.00145)。司令の決定 (10-26)
  記述の 2 本目の予報 = 提出版の再生の Pc(sub103 − δ4 revF) −0.0177 (ledger p103-s3-i6 の cmp.sub103_vs_delta4)
  SE_LB = 3 panel を Pc の重み (0.10・0.515・0.385) で混ぜた分子ごとの差の加重 SD ÷ √n_public (submission-p102-rule と同じ式、
  eval-protocol §6.5)。差は LB が比べる対そのもの (sub103 − δ4 revF) で取る。P2 − base_ag の SD は記述
§3 段 3 の「採用」: Δ′_LB ≥ 採用の線 (s = 1、q 0.7、g 0.038 = −Δ1(δ4)) → 組 (c) の δ を δ′ に替える案を 11-30 までにユーザーへ。
  点推定で読む。Δ′_LB は Kaggle の表示 (3 桁) どうしの差で取る
入力: data/processed/p103/s3/i6_per_molecule.parquet・data/processed/p103/s2/p2_per_molecule.parquet (git 外)
出力: experiments/evidence/submission-p103-rule/rule.json
usage: CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s3_lbrule.py
"""
import json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p102_score as PS  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/submission-p103-rule')
LB_D4, TAU, G, Q, S = 0.425, 0.010, 0.038, 0.7, 1.0
W = (('jnp_c1', PS.F1), ('mb116', 1 - PS.F1 - PS.F_OUT), ('e180_400', PS.F_OUT))


def wstat(P, a, b, b_c1=None):
    xs, ws = [], []
    for pan, wt in W:
        g = P[P.panel == pan]
        if pan == 'mb116':
            g = g[g.pep == False]  # noqa: E712
        bb = b_c1 if (pan == 'jnp_c1' and b_c1) else b
        d = (g[f'rr_{a}'] - g[f'rr_{bb}']).values.astype(float)
        assert len(d) and not np.isnan(d).any(), (pan, a, bb, len(d))
        xs.append(d); ws.append(np.full(len(d), wt / len(d)))
    x, w = np.concatenate(xs), np.concatenate(ws)
    mu = float((w * x).sum())
    return mu, float(np.sqrt((w * (x - mu) ** 2).sum()))


def p_keep(g):
    return PS.Phi((PS.G_STAR - g) / PS.SIG)


def adopt_line(q, s=S, g=G):
    """((1 − q) + q·s)·P_keep(g − d) = (1 − q)·P_keep(g) を d について二分法で解く (§3 の式)。"""
    tgt = (1 - q) * p_keep(g) / ((1 - q) + q * s)
    lo, hi = -0.2, 0.0
    for _ in range(200):
        m = (lo + hi) / 2
        (lo, hi) = (m, hi) if p_keep(g - m) < tgt else (lo, m)
    return (lo + hi) / 2


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    I = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
    P2 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s2/p2_per_molecule.parquet'))
    for X in (I, P2):
        assert (X[X.panel == 'mb116'].pep == False).sum() == 32  # noqa: E712
    i6 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p103-s3/i6_score.json')))
    p2 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p103-s2/p2_score.json')))['verdict']
    s2r = json.load(open(os.path.join(ROOT, 'experiments/evidence/p103-s2-rule/rule.json')))
    assert i6['verdict']['pass_i6'] and i6['verdict']['smoke_pass']
    # identity: 加重平均が記録済みの Pc を再現する
    mu_s, sd_s = wstat(I, 'sub103', 'delta4')
    assert abs(mu_s - i6['cmp']['sub103_vs_delta4']['Pc']) < 1e-4, (mu_s, i6['cmp']['sub103_vs_delta4']['Pc'])
    mu_p, sd_p = wstat(P2, 'p2avg', 'base_ag', 'own3d_fix_q')  # c1 の基準は p103_s2_p2_score と同じ own3d_fix_q
    assert abs(mu_p - p2['d_E1']) < 1e-4, (mu_p, p2['d_E1'])
    mu_i, _ = wstat(I, 'sub103', 'p2nodv_s11')
    assert abs(mu_i - i6['verdict']['I6']) < 1e-4, (mu_i, i6['verdict']['I6'])
    # 採用の線 (s 1、g 0.038) が p103-s2-rule の参考値を再現する
    al = {f'q{q}': round(adopt_line(q), 4) for q in (0.5, 0.7, 0.9)}
    for q in (0.5, 0.7, 0.9):
        assert abs(al[f'q{q}'] - s2r['adopt_line_ref'][f's1.0_q{q}']) < 2e-4, (q, al, s2r['adopt_line_ref'])
    line = al['q0.7']
    center = p2['d_E1']
    band = {}
    for n in (400, 100):
        se = sd_s / math.sqrt(n)
        h = 1.96 * math.sqrt(se ** 2 + TAU ** 2)
        band[f'n{n}'] = dict(se_lb=round(se, 5), half=round(h, 4), delta=[round(center - h, 4), round(center + h, 4)],
                             lb=[round(LB_D4 + center - h, 4), round(LB_D4 + center + h, 4)])
    h4 = band['n400']['half']
    c2 = i6['cmp']['sub103_vs_delta4']['Pc']
    alt = dict(center=c2, ci=i6['cmp']['sub103_vs_delta4']['Pc_ci'], delta=[round(c2 - h4, 4), round(c2 + h4, 4)],
               lb=[round(LB_D4 + c2 - h4, 4), round(LB_D4 + c2 + h4, 4)],
               note='提出版の再生 (sub103) − δ4 revF の Pc。MB116 非ペプチド −0.036 (32 分子)・jnp_c1 +0.013・E180 −0.0015。帯の読みには使わない (記述)')
    lb_adopt = LB_D4 + line
    rule = dict(
        registered_before='LB (提出版 casmi26-p103s-src の Web GPU 版、NB sha 3974382a、Dataset casmi26-p103-{assets,pctier,pcl,own} v1)',
        submission='δ′4 = δ4 の作り方を pool_v1 に: engine 1 と枠の pool・表・D (全 train s11)・学習行・ranker p2nodv_s11 (141 列) を自前、'
                   'engine 2 の 5 群 (O7・O1O2・O3O8・O6・O5) を自前の中間ファイルに。下流は本線 p097 v2',
        lb_delta4=LB_D4, delta='Δ′_LB = LB(δ′4) − 0.425 (δ4、submission-p102-lb、ref 57623132)。Kaggle の表示 3 桁どうしの差',
        center=center,
        center_src='§3 段 3 の事前の定義「P2 の Pc」= ledger p103-s2-p2 の d_E1 (P2 の 2 本の平均 − base_ag、§3 段 2 の R2 の分岐)。司令の決定 10-26',
        second_forecast_descriptive=alt,
        other_descriptive=dict(I6=i6['verdict']['I6'], d_hat3='−0.0097 (p103-s3-nodv、段 1 の和 −0.0065 + Pc(p2nodv_s11 − base_ag) −0.0032)'),
        se_lb=dict(n400=band['n400']['se_lb'], n100=band['n100']['se_lb'], sd_mix=round(sd_s, 4), sd_mix_p2_vs_base_ag=round(sd_p, 4),
                   identity=dict(mean_sub103_minus_delta4=round(mu_s, 5), mean_p2avg_minus_base_ag=round(mu_p, 5), mean_I6=round(mu_i, 5)),
                   method='3 panel を Pc の重み (0.10・0.515・0.385) で混ぜた分子ごとの差 (sub103 − δ4 revF、LB が比べる対) の加重 SD ÷ √n_public'),
        tau=TAU,
        band_main=dict(n_public=400, **{k: band['n400'][k] for k in ('half', 'delta', 'lb')}),
        band_wide=dict(n_public=100, **{k: band['n100'][k] for k in ('half', 'delta', 'lb')}),
        wiring='Δ′_LB が主の帯の外 → smoke の list と手元の list の照合を 1 回だけ (§3 段 3)。帯の内 → 配線は正しい',
        adopt=dict(line=line, s=S, q=Q, g=G, lines_by_q=al,
                   lb_line=round(lb_adopt, 4), lb_adopt_if_displayed_ge=math.ceil(round(lb_adopt * 1000, 6)) / 1000,
                   reading='点推定。Δ′_LB ≥ 採用の線 → 組 (c) の δ を δ′ に替える案を 11-30 までにユーザーへ。下回る → δ を残し δ′ は組 (c) に入らない (§3 段 3、R13)',
                   p_keep_formula='Φ((0.023 − g)/0.020)', p_keep_g=round(p_keep(G), 4)),
        order='先に帯 (配線)、次に採用の線。LB 1 回で本線と置き換えない',
    )
    os.makedirs(EV, exist_ok=True)
    json.dump(rule, open(os.path.join(EV, 'rule.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p103 lbrule]', json.dumps(dict(center=center, se=rule['se_lb'], band=rule['band_main'], wide=rule['band_wide'],
                                           alt=alt, adopt=rule['adopt']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
