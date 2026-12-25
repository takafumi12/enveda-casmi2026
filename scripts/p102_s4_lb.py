"""PROP-102 段 4 の提出版 (casmi26-p102s-src v2、ref 57623132) の LB を submission-p102-rule の帯で読む (.venv、rdkit 2026.3.3)。

読む順 (rule.json の order): 先に配線の帯 (主の中心 = p102-s4 の Pc_measure_nodv)、次に組 (c) の材料 (Δ1・P_keep(−Δ1)、記述)。
記述: 別の中心 (提出版の予報 Pc_sub_r・段 3 own3d_fix_q) の帯・probe (57584223、LB 0.422) との並び。
  probe → 段 4 の予報の差は測る版どうし (own3d_nodv_q − own_d_q_fix) の Pc、その分子ごとの差の加重 SD ÷ √400 を記述の SE に置く
  (同じ下流・同じ public の分子なので τ は大半が打ち消し合うと見て SE だけ。線にはしない)
入力: experiments/evidence/submission-p102-rule/rule.json・data/processed/p102/s4_per_molecule.parquet・data/processed/p102/c1/own_d_q_fix
出力: experiments/evidence/submission-p102-lb/lb.json
usage: CASMI_MAX_WORKERS=2 scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102_s4_lb.py
"""
import json, math, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p102_score as PS  # noqa: E402
from p102_s4_lbrule import wstat  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/submission-p102-lb')
LB, REF, PROBE_LB = 0.425, 57623132, 0.422


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p102-rule/rule.json')))
    base = R['base_lb']
    d1 = round(LB - base, 4)
    rr = [round(d1 - 0.0005, 4), round(d1 + 0.0005, 4)]
    sig = R['band_main']['half'] / 1.96
    lo, hi = R['band_main']['delta1']
    pk = lambda d: round(PS.Phi((PS.G_STAR + d) / PS.SIG), 3)  # noqa: E731
    centers = {'主 (測る版 own3d_nodv_q)': (R['center'], R['band_main']['delta1'])}
    for nm, v in R['band_alt_centers_descriptive'].items():
        centers[nm] = (v['center'], v['delta1'])
    read = {nm: dict(center=c, band_delta1=b, in_band=bool(b[0] <= d1 <= b[1]), lb_minus_center=round(d1 - c, 4),
                     z=round((d1 - c) / sig, 2)) for nm, (c, b) in centers.items()}
    # probe → 段 4 の予報の差 (測る版どうし) と記述の SE
    P = pd.read_parquet(os.path.join(MAIN, 'processed/p102/s4_per_molecule.parquet'))
    PS.SUB = {'base': 'processed/p100/c1/base', 'own_d_q_fix': 'processed/p102/c1/own_d_q_fix'}
    C = PS.c1_rows()
    Pc1 = P[P.panel == 'jnp_c1'][['molecule_id', 'rr_own3d_nodv_q']]
    C = C.merge(Pc1, on='molecule_id', how='inner')
    assert len(C) == 250, len(C)
    Pf = pd.concat([P[P.panel != 'jnp_c1'], C], ignore_index=True)
    mu_s4, _ = wstat(Pf, 'own3d_nodv_q', 'none', 'base')
    assert abs(mu_s4 - R['center']) < 1e-4, (mu_s4, R['center'])
    mu_pd, sd_pd = wstat(Pf, 'own3d_nodv_q', 'own_d_q_fix', 'own_d_q_fix')
    probe_d1 = round(PROBE_LB - base, 4)

    # 記述 (LB を見た後の数え、線にしない): 層ごとの Δ と f1 の感度。量 (f1) × 1 分子あたり (層の Δ) の分け方の材料
    def layers(a, b_rep, b_c1):
        g = {pan: Pf[Pf.panel == pan] for pan in ('jnp_c1', 'mb116', 'e180_400')}
        g['mb116'] = g['mb116'][g['mb116'].pep == False]  # noqa: E712
        return dict(c1=float((g['jnp_c1'][f'rr_{a}'] - g['jnp_c1'][f'rr_{b_c1}']).mean()),
                    mb_np=float((g['mb116'][f'rr_{a}'] - g['mb116'][f'rr_{b_rep}']).mean()),
                    e180=float((g['e180_400'][f'rr_{a}'] - g['e180_400'][f'rr_{b_rep}']).mean()))
    Lm = layers('own3d_nodv_q', 'none', 'base')
    Lp = layers('own_d_q_fix', 'none', 'base')
    s4r = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4r/score.json')))['layers']
    Ls = dict(c1=Lm['c1'] + s4r['jnp_c1']['d'], mb_np=Lm['mb_np'] + s4r['MB116_nonpep']['d'], e180=Lm['e180'] + s4r['E180_400']['d'])
    pc = lambda L, f1: round(f1 * L['c1'] + (1 - f1 - PS.F_OUT) * L['mb_np'] + PS.F_OUT * L['e180'], 4)  # noqa: E731
    assert abs(pc(Lm, PS.F1) - R['center']) < 1e-4
    sens = {nm: dict(layers={k: round(v, 4) for k, v in L.items()}, Pc_f1_010=pc(L, 0.10), Pc_f1_030=pc(L, 0.30), lb_delta1=lbv,
                     gap_f1_010=round(lbv - pc(L, 0.10), 4), gap_f1_030=round(lbv - pc(L, 0.30), 4))
            for nm, L, lbv in (('probe (own_d_q_fix)', Lp, probe_d1), ('段 4 測る版 (own3d_nodv_q)', Lm, d1), ('段 4 提出版 (revF = 測る版 + s4r の層の d)', Ls, d1))}
    out = dict(
        submission=dict(ref=REF, kernel='kanekotakafumi/casmi26-p102s-src v2', date_utc='2026-10-25 08:30:18',
                        description='PROP-102 attack e1-own s4 revF (engine 1 own, F reverted)', status='COMPLETE', public=LB,
                        source='scripts/kg.sh competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv (2026-10-25 取得)'),
        rule='submission-p102-rule', base_lb=base, delta1=d1, delta1_rounding_range=rr,
        band_main=dict(delta1=[lo, hi], lb=R['band_main']['lb'], sigma=round(sig, 4)),
        in_band=bool(lo <= d1 <= hi), wiring='帯の内 → 配線は正しい' if lo <= d1 <= hi else '帯の外 → 照合を 1 回だけ調べる',
        read_by_center=read,
        net_molecules_public_n400=round(d1 * 400, 1),
        p_keep=dict(formula='Φ((0.023 + Δ1)/0.020)', at_lb=pk(d1), at_rounding=[pk(rr[0]), pk(rr[1])], at_forecast_center=R['p_keep']['at_center']),
        probe_compare=dict(probe_ref=57584223, probe_lb=PROBE_LB, probe_delta1=probe_d1, s4_minus_probe_lb=round(LB - PROBE_LB, 4),
                           s4_minus_probe_rounding=[round(LB - PROBE_LB - 0.001, 4), round(LB - PROBE_LB + 0.001, 4)],
                           forecast_s4_minus_probe_measure=round(mu_pd, 4),
                           forecast_note='測る版どうし own3d_nodv_q − own_d_q_fix の Pc (p102-s4 の −0.0236 − p102-s0fix の −0.0349)',
                           forecast_sub_minus_probe=round(R['band_alt_centers_descriptive'][next(k for k in R['band_alt_centers_descriptive'] if k.startswith('Pc_sub_r'))]['center'] - (-0.03488), 4),
                           sd_mix_paired=round(sd_pd, 4), se_paired_n400=round(sd_pd / math.sqrt(400), 4),
                           actual_minus_forecast=round((LB - PROBE_LB) - mu_pd, 4),
                           z_paired=round(((LB - PROBE_LB) - mu_pd) / (sd_pd / math.sqrt(400)), 2),
                           note='SE は分子ごとの差の加重 SD ÷ √400 だけ (同じ下流・同じ public の分子で τ の大半が消えると見る、記述)'),
        lb_forecast_gap_history=dict(probe=dict(forecast=-0.0349, lb=probe_d1, gap=round(probe_d1 + 0.0349, 4)),
                                     s4=dict(forecast=R['center'], lb=d1, gap=round(d1 - R['center'], 4))),
        sensitivity_post_lb=dict(rows=sens, note='LB を見た後の記述 (2 点、線にしない)。Pc = f1·Δc1 + (1 − f1 − 0.385)·Δ_MB非ペプチド + 0.385·Δ_E180'),
        reading='帯の内 → 配線は正しい。採用の線は立たない (§3 段 4)。Δ1・P_keep(−Δ1)・host の答え (p) を添えて組 (c) の候補にする (11-30 までにユーザー)。LB 1 回で本線と置き換えない',
        prize_eligible=False,
        prize_note='engine 1 は自前になったが、下流は本線 p097 v2 の攻め系統の資産 (p071 資産・franciscoangulo の PCL・engine 2 等) のまま → false',
    )
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'lb.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p102 s4 lb]', json.dumps(dict(d1=d1, in_band=out['in_band'], read=read, p_keep=out['p_keep'], probe=out['probe_compare'], sens=sens),
                                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
