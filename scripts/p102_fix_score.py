"""PROP-102 `p102-fix-rule` の段 0 の測り直し (p102-s0fix) の採点・判定と、LB probe の帯の登録し直し (.venv、rdkit 2026.3.3、casmi.metric の key)。

腕 own_d_q_fix (engine 1 = own_d_fix、ENS4 を直した列で学び直した own ranker + 枠 z_Q・τ′_Q) を p102-s0 と同じ式・同じ基準で採点する:
  再生 (scripts/p102_fix_replay.py): data/processed/p102/replay_fix/replay/<panel>/p102_variants.parquet (腕 none・own_d_q・own_d_q_fix)、基準 none
  jnp_c1 (scripts/p102_fix_chain.sh): data/processed/p102/c1/own_d_q_fix の submission.csv、基準 = PROP-100 の base (p102-s0 と同じ)
  Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180 (点推定)。判定: Pc < −0.050 → HOLD (`p102-fix-rule` の stage0_refix)
  identity: 再生の none = p097 B・own_d_q = p102-s0 の保存物 (p102_fix_replay の assert)、c1 の own_d_q の再採点 = p102-s0 の score.json の Δ_c1
記述: 欠けの分 (own_d_q_fix − own_d_q、同じ枠の上)、c1 の項を除く Pc、感度
LB probe の帯 (`p102-fix-rule` の probe_rebuild): 中心 = この Pc、SE_LB = 3 panel を Pc の重みで混ぜた分子ごとの差 (own_d_q_fix − 基準) の
  加重 SD ÷ √n_public (n 400 主・n 100 広、submission-p102-probe-rule と同じ式: p102-s0 の分子ごとの差で 0.1955 を再現)、τ 0.020、
  帯 ±1.96·√(SE² + τ²)、止める Δ1 < −0.055 (不変)
出力: experiments/evidence/p102-s0fix/score.json・experiments/evidence/submission-p102-probe-rule/rule_v2.json、
      分子ごとの表 data/processed/p102/s0fix_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_fix_score.py
"""
import json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p102_score as PS  # noqa: E402

RP = os.path.join(MAIN, 'processed/p102/replay_fix/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s0fix')
EVP = os.path.join(ROOT, 'experiments/evidence/submission-p102-probe-rule')
ARM = 'own_d_q_fix'
PANELS = ('e180_400', 'mb116')
F1, F_OUT = PS.F1, PS.F_OUT
W_PC = (('jnp_c1', F1), ('MB116_nonpep', 1 - F1 - F_OUT), ('E180_400', F_OUT))
STOP0, STOP_PROBE, BASE_LB, TAU = -0.050, -0.055, 0.463, 0.020
CMP = ((ARM, ARM, 'none'), ('own_d_q', 'own_d_q', 'none'), ('fix_vs_own_d_q', ARM, 'own_d_q'))


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    arms = ('none', 'own_d_q', ARM)
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p102_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p102_meta.json')))
        meta[panel] = dict(moved_post=mt['moved_post'], n_added=mt['n_added'],
                           diff_vs_p097_B={k: v['diff_vs_p097_B'] for k, v in mt['arms'].items()},
                           diff_vs_p102s0_own_d_q={k: v['diff_vs_p102s0_own_d_q'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()})
        assert not any(meta[panel]['diff_vs_p097_B']['none'].values()), (panel, 'identity none')
        assert not any(meta[panel]['diff_vs_p102s0_own_d_q']['own_d_q'].values()), (panel, 'identity own_d_q')
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        mids = sorted(S[('none', 'post')])
        Rk = S85.Ranker([(m, S85.toks(S[(x, 'post')][m])) for x in arms for m in mids], T)
        for m in mids:
            r = dict(panel=panel, molecule_id=m)
            for x in arms:
                rk, kk = Rk.rank(m, S85.toks(S[(x, 'post')][m]))
                r[f'rr_{x}'] = S85.rr(rk); r[f'k_{x}'] = tuple(kk)
            rows.append(r)
    R = pd.DataFrame(rows)
    for c in ('has_mh', 'sib', 'pep'):
        R[c] = R.molecule_id.map(PM[c])
    assert (R[R.panel == 'mb116'].pep == False).sum() == 32, 'MB116 非ペプチドが 32 でない'  # noqa: E712
    return R, meta


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R, meta = replay_rows()
    PS.SUB = {'base': 'processed/p100/c1/base', 'own_d_q': 'processed/p102/c1/own_d_q', ARM: f'processed/p102/c1/{ARM}'}
    C = PS.c1_rows()
    s0 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s0/score.json')))
    out = dict(meta=meta, rule='p102-fix-rule stage0_refix: own_d_q_fix の Pc < -0.050 → HOLD (点推定)', cmp={})
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    c1_ref = {ARM: (ARM, 'base'), 'own_d_q': ('own_d_q', 'base'), 'fix_vs_own_d_q': (ARM, 'own_d_q')}
    D = {}
    for nm, a, b in CMP:
        o = dict(layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], D[(nm, ln)], bs[ln] = PS.stat(R[mk], a, b)
        o['layers']['jnp_c1'], D[(nm, 'jnp_c1')], bs['jnp_c1'] = PS.stat(C, *c1_ref[nm])
        o['layers']['jnp_c1']['rule_4_1_fired'] = bool(o['layers']['jnp_c1']['touched'] >= 10 and o['layers']['jnp_c1']['ci'][1] < 0)
        dmb, de, dmba, dc1 = (o['layers'][k]['d'] for k in ('MB116_nonpep', 'E180_400', 'MB116', 'jnp_c1'))
        o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_ci'] = PS.ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
        o['Pc_sens'] = {'f1=0.30_mb_np': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmb + F_OUT * de, 5),
                        'f1=0.10_mb_all': round(F1 * dc1 + (1 - F1 - F_OUT) * dmba + F_OUT * de, 5),
                        'f1=0.30_mb_all': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmba + F_OUT * de, 5)}
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        out['cmp'][nm] = o
        print(nm, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    # identity: own_d_q の再採点 = p102-s0
    ref = s0['cmp']['own_d_q']
    idt = {ln: (out['cmp']['own_d_q']['layers'][ln]['d'], ref['layers'][ln]['d']) for ln in ('E180_400', 'MB116_nonpep', 'MB116', 'jnp_c1')}
    out['identity_own_d_q_vs_p102_s0'] = idt
    assert all(abs(x - y) < 1e-9 for x, y in idt.values()), f'own_d_q の再採点が p102-s0 と違う {idt}'
    m = out['cmp'][ARM]
    pc = m['Pc']
    out['verdict'] = dict(Pc=pc, line=STOP0, hold=bool(pc < STOP0), Pc_no_c1=m['Pc_no_c1'],
                          same_sign_no_c1=bool((pc < 0) == (m['Pc_no_c1'] < 0)),
                          stage3_forecast=round(pc + PS.ADJ, 5), P_keep=round(PS.Phi((PS.G_STAR + pc) / PS.SIG), 3),
                          P_keep_stage3=round(PS.Phi((PS.G_STAR + pc + PS.ADJ) / PS.SIG), 3),
                          defect_delta_Pc=round(pc - out['cmp']['own_d_q']['Pc'], 5), p102_s0_Pc=ref['Pc'])
    print('[p102 s0fix] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    # ---- LB probe の帯 (submission-p102-probe-rule と同じ式)
    def wsd(nm):
        x = np.concatenate([D[(nm, ln)] for ln, _ in W_PC])
        w = np.concatenate([np.full(len(D[(nm, ln)]), a / len(D[(nm, ln)])) for ln, a in W_PC])
        mu = float((w * x).sum())
        return float(np.sqrt((w * (x - mu) ** 2).sum()))
    sd_s0 = wsd('own_d_q')
    assert abs(sd_s0 - 0.1955) < 5e-4, f'帯の式が submission-p102-probe-rule の SD 0.1955 を再現しない {sd_s0}'
    sd = wsd(ARM)
    band = {}
    for n in (400, 100):
        se = sd / math.sqrt(n)
        h = 1.96 * math.sqrt(se ** 2 + TAU ** 2)
        band[f'n{n}'] = dict(se_lb=round(se, 5), half=round(h, 4), delta1=[round(pc - h, 4), round(pc + h, 4)],
                             lb=[round(BASE_LB + pc - h, 4), round(BASE_LB + pc + h, 4)])
    rule = dict(revision='v2 (p102-fix-rule の probe_rebuild、LB の前)', supersedes='rule.json (v1、ENS4 の欠けた ranker の Pc -0.035)',
                probe_version='測る版 (ENS4 を直した): engine 1 = own_d_fix (自前 runner の行 + ENS4 を fe_D の A・B・D で埋めた列 feD_fix で学び直した '
                              'own ranker、全 query 3,140・seed 0-3・500 round、FP = Q (J∪H 抜き)、D = Ahmed fe_D、表 = Ahmed) + 枠 z_Q + τ′_Q。'
                              '下流は本線 p097 v2 のまま',
                base_lb=BASE_LB, delta1='LB_probe - 0.463', center=pc, center_src='p102-s0fix の Pc (own_d_q_fix)',
                se_lb=dict(n400=band['n400']['se_lb'], n100=band['n100']['se_lb'], sd_mix=round(sd, 4), sd_mix_v1_reproduced=round(sd_s0, 4),
                           method='3 panel を Pc の重み (0.10・0.515・0.385) で混ぜた分子ごとの差 (own_d_q_fix − 基準) の加重 SD ÷ √n_public'),
                tau=TAU, band_main=dict(n_public=400, **{k: band['n400'][k] for k in ('half', 'delta1', 'lb')}),
                band_wide=dict(n_public=100, **{k: band['n100'][k] for k in ('half', 'delta1', 'lb')}),
                stop=f'Δ1_probe < {STOP_PROBE} (LB < {BASE_LB + STOP_PROBE:.3f}) → 止める (不変)',
                wiring='Δ1 が主の帯の外 → smoke の list と手元の list・提出物を 1 回だけ調べる (提出 +1)。帯の内で Δ1 >= -0.055 → 続ける',
                no_adopt='LB 1 回で採用はしない', order='先に帯 (配線)、次に止める線',
                p_keep_at_center=out['verdict']['P_keep'],
                note='probe の提出物は own_d_fix の ranker で作り直す (v1 の src は欠けた own_d を読む)。NB の作り直しと smoke は submit 段階')
    os.makedirs(EVP, exist_ok=True)
    json.dump(rule, open(os.path.join(EVP, 'rule_v2.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p102 s0fix] probe band', json.dumps(rule['band_main'], ensure_ascii=False), json.dumps(rule['se_lb']), flush=True)
    P = pd.concat([R, C], ignore_index=True)
    for c in [c for c in P.columns if c.startswith('k_')]:
        P[c] = P[c].map(lambda t: ';'.join(t) if isinstance(t, tuple) else None)
    P.to_parquet(os.path.join(MAIN, 'processed/p102/s0fix_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
