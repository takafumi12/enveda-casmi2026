"""PROP-102 段 4 の提出版 (--revert F、NB sha ba1de4ee・MANIFEST 06a554b4) の LB の線を LB の前に登録する (.venv、rdkit 2026.3.3、casmi.metric の key)。

§3 段 4 の「配線の帯」: LB Δ1 = LB − 0.463 が 中心 ± 1.96·√(SE_LB² + τ²) の内なら配線は正しい。τ = 0.020。
  中心 (主) = 測る版の Pc。段 4 で測る版は own3d_nodv_q に替わった (submission-p102-s4-rule、derivation を外す司令の決定) → p102-s4 の
  Pc_measure_nodv。提出版はこれと I6 (p102-s4r、+0.0030 ≥ −0.005) で結ばれる。記述の中心: 提出版の予報 Pc_sub_r (c1 の項は全 train の Q が
  jnp の構造を学習で見ているので楽観を含みうる)・段 3 の own3d_fix_q の Pc
  SE_LB = 3 panel を Pc の重み (0.10・0.515・0.385) で混ぜた分子ごとの差 (own3d_nodv_q − 基準) の加重 SD ÷ √n_public
  (submission-p102-probe-rule・v2 と同じ式。式の identity: own_d_q_fix の SD が v2 の 0.1973 を再現・own3d_nodv_q の加重平均が Pc を再現)
§3 段 4 の「組 (c) の材料」: 段 4 の後に残る費用は 0 なので採用の線は立たない → 帯の内なら Δ1・P_keep(−Δ1)・host の答えを添えて
  組 (c) の候補 (11-30 までにユーザーが決める)。LB 1 回で本線との置き換えはしない
入力: data/processed/p102/s4_per_molecule.parquet (p102_s4_score の出力)・data/processed/p102/c1/own_d_q_fix (識別の照合だけ)
出力: experiments/evidence/submission-p102-rule/rule.json
usage: CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_s4_lbrule.py
"""
import json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p102_score as PS  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/submission-p102-rule')
BASE_LB, TAU = 0.463, 0.020
W = (('jnp_c1', PS.F1), ('mb116', 1 - PS.F1 - PS.F_OUT), ('e180_400', PS.F_OUT))


def wstat(P, a, b_rep, b_c1, pep_only=True):
    xs, ws = [], []
    for pan, wt in W:
        g = P[P.panel == pan]
        if pan == 'mb116' and pep_only:
            g = g[g.pep == False]  # noqa: E712
        b = b_c1 if pan == 'jnp_c1' else b_rep
        d = (g[f'rr_{a}'] - g[f'rr_{b}']).values.astype(float)
        assert len(d) and not np.isnan(d).any(), (pan, a, b, len(d))
        xs.append(d); ws.append(np.full(len(d), wt / len(d)))
    x, w = np.concatenate(xs), np.concatenate(ws)
    mu = float((w * x).sum())
    return mu, float(np.sqrt((w * (x - mu) ** 2).sum()))


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    P = pd.read_parquet(os.path.join(MAIN, 'processed/p102/s4_per_molecule.parquet'))
    assert (P[P.panel == 'mb116'].pep == False).sum() == 32  # noqa: E712
    s4 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4/score.json')))['verdict']
    s4r = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4r/score.json')))
    s3 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s3/score.json')))['cmp']['own3d_fix_q']['Pc']
    v2 = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p102-probe-rule/rule_v2.json')))
    assert s4r['I6_ok'] and s4r['revert'] == 'F'
    # identity 1: own3d_nodv_q の加重平均 = p102-s4 の Pc
    mu, sd = wstat(P, 'own3d_nodv_q', 'none', 'base')
    assert abs(mu - s4['Pc_measure_nodv']) < 1e-4, (mu, s4['Pc_measure_nodv'])
    # identity 2: own_d_q_fix の SD = probe v2 の 0.1973 (c1 は own_d_q_fix の submission を読み直す)
    PS.SUB = {'base': 'processed/p100/c1/base', 'own_d_q_fix': 'processed/p102/c1/own_d_q_fix'}
    C = PS.c1_rows()
    Pf = pd.concat([P[P.panel != 'jnp_c1'], C], ignore_index=True)
    mu_f, sd_f = wstat(Pf, 'own_d_q_fix', 'none', 'base')
    assert abs(sd_f - v2['se_lb']['sd_mix']) < 5e-4, (sd_f, v2['se_lb']['sd_mix'])
    center = s4['Pc_measure_nodv']
    band = {}
    for n in (400, 100):
        se = sd / math.sqrt(n)
        h = 1.96 * math.sqrt(se ** 2 + TAU ** 2)
        band[f'n{n}'] = dict(se_lb=round(se, 5), half=round(h, 4), delta1=[round(center - h, 4), round(center + h, 4)],
                             lb=[round(BASE_LB + center - h, 4), round(BASE_LB + center + h, 4)])
    h4 = band['n400']['half']
    alt = {nm: dict(center=c, delta1=[round(c - h4, 4), round(c + h4, 4)], lb=[round(BASE_LB + c - h4, 4), round(BASE_LB + c + h4, 4)])
           for nm, c in (('Pc_sub_r (提出版の予報、c1 の項は楽観を含みうる)', s4r['Pc_sub_r']), ('段 3 own3d_fix_q の Pc', s3))}
    pk = lambda d1: round(PS.Phi((PS.G_STAR + d1) / PS.SIG), 3)  # noqa: E731
    rule = dict(
        registered_before='LB (提出版 casmi26-p102s-src、--revert F、NB sha ba1de4ee・MANIFEST 06a554b4 の 1 本)',
        submission='engine 1 = 自前の ranker own3d_nodv (141 列、derivation なし)・Q 全 train 4 本 (枠も)・D 全 train (p102_own_d_full)・'
                   'fragnet の stageA/stageB = 測る版 (tables/jh、I6 の切り分けで F を戻した)・rec_* は自作。下流は本線 p097 v2 のまま',
        base_lb=BASE_LB, delta1='LB − 0.463 (本線 p097 v2)',
        center=center, center_src='p102-s4 の Pc_measure_nodv (段 4 の測る版 own3d_nodv_q、§3 段 4 の「段 3 の Pc」を段 4 で替わった測る版に当てた)',
        se_lb=dict(n400=band['n400']['se_lb'], n100=band['n100']['se_lb'], sd_mix=round(sd, 4),
                   identity=dict(mean_reproduces_Pc=round(mu, 5), sd_own_d_q_fix=round(sd_f, 4), sd_probe_v2=v2['se_lb']['sd_mix']),
                   method='3 panel を Pc の重みで混ぜた分子ごとの差 (own3d_nodv_q − 基準) の加重 SD ÷ √n_public'),
        tau=TAU,
        band_main=dict(n_public=400, **{k: band['n400'][k] for k in ('half', 'delta1', 'lb')}),
        band_wide=dict(n_public=100, **{k: band['n100'][k] for k in ('half', 'delta1', 'lb')}),
        band_alt_centers_descriptive=alt,
        wiring='Δ1 が主の帯の外 → smoke の list と手元の list・提出版と測る版の照合を 1 回だけ調べる (提出 +1)。帯の内 → 配線は正しい',
        adopt='採用の線は立たない (§3 段 4: 段 4 の後に残る費用 0)。帯の内なら Δ1・P_keep(−Δ1)・host の答え (p) を添えて最終 2 本の組 (c) の候補にし、'
              '11-30 までにユーザーが決める。LB 1 回で本線との置き換えはしない',
        p_keep=dict(formula='Φ((0.023 + Δ1)/0.020)', at_center=pk(center), at_band_lo=pk(band['n400']['delta1'][0]),
                    at_band_hi=pk(band['n400']['delta1'][1]), at_Pc_sub_r=pk(s4r['Pc_sub_r'])),
        prior_probe='probe (測る版 own_d_fix、表・D は Ahmed) の LB 0.422 = Δ1 −0.041、予報 −0.035 との差 −0.006 (submission-p102-probe-lb)',
        order='先に帯 (配線)、次に組 (c) の材料 (P_keep は記述)',
    )
    os.makedirs(EV, exist_ok=True)
    json.dump(rule, open(os.path.join(EV, 'rule.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p102 lbrule]', json.dumps(dict(center=center, se=rule['se_lb'], band=rule['band_main'], wide=rule['band_wide'], p_keep=rule['p_keep'],
                                           alt=alt), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
