"""PROP-102 段 3 (`p102-s3-rule`) の採点と判定 (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p102_s3_replay.py): data/processed/p102/replay_s3/replay/<panel>/p102_variants.parquet
  (腕 none・own_d_q_fix・own3d_fix_q (主)・own3d_q・feD_fix_jh_q)、基準 none
jnp_c1 (scripts/p102_s3_chain.sh): data/processed/p102/c1/<腕> の submission.csv、基準 = PROP-100 の base (p102-s0・s0fix と同じ)
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180 (点推定)。判定: 主の腕の Pc < -0.060 → HOLD、それ以外は段 4 をユーザーに諮る
identity: 再生の none = p097 B・own_d_q_fix = p102-s0fix の保存物 (p102_s3_replay の assert)、c1 の own_d_q_fix の再採点 = p102-s0fix の Δ_c1
記述: c1 の項を除く Pc・感度・§4.1 の層・分解 (表の分 / D の分 / 欠けの分 / 段 0 からの差)。c1 の無い記述の腕は Pc を出さず Pc_no_c1 だけ
出力: experiments/evidence/p102-s3/score.json、分子ごとの表 data/processed/p102/s3_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s3_score.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p102_score as PS  # noqa: E402

RP = os.path.join(MAIN, 'processed/p102/replay_s3/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s3')
MAIN_ARM = 'own3d_fix_q'
RARMS = ('none', 'own_d_q_fix', 'own3d_fix_q', 'own3d_q', 'feD_fix_jh_q')
PANELS = ('e180_400', 'mb116')
F1, F_OUT = PS.F1, PS.F_OUT
STOP3, G_STAR, SIG = -0.060, PS.G_STAR, PS.SIG
# (比較の名前, 腕, 基準)。最初の 4 本は基準 none (c1 は PROP-100 base)、後ろは分解 (c1 も同じ 2 腕の差)
CMP = ((MAIN_ARM, MAIN_ARM, 'none'), ('own_d_q_fix', 'own_d_q_fix', 'none'), ('own3d_q', 'own3d_q', 'none'), ('feD_fix_jh_q', 'feD_fix_jh_q', 'none'),
       ('table_part', 'feD_fix_jh_q', 'own_d_q_fix'), ('D_part', MAIN_ARM, 'feD_fix_jh_q'), ('defect_part_ownD', MAIN_ARM, 'own3d_q'),
       ('vs_stage0', MAIN_ARM, 'own_d_q_fix'))
C1DIR = {'base': 'processed/p100/c1/base', 'own_d_q_fix': 'processed/p102/c1/own_d_q_fix', MAIN_ARM: 'processed/p102/c1/own3d_fix_q',
         'own3d_q': 'processed/p102/c1/own3d_q', 'feD_fix_jh_q': 'processed/p102/c1/feD_fix_jh_q'}


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p102_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p102_meta.json')))
        meta[panel] = dict(moved_post_vs_own_d_q_fix=mt['moved_post_vs_own_d_q_fix'], n_added=mt['n_added'],
                           diff_vs_p097_B={k: v['diff_vs_p097_B'] for k, v in mt['arms'].items()},
                           diff_vs_s0fix={k: v['diff_vs_s0fix'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()})
        assert not any(meta[panel]['diff_vs_p097_B']['none'].values()), (panel, 'identity none')
        assert not any(meta[panel]['diff_vs_s0fix']['own_d_q_fix'].values()), (panel, 'identity own_d_q_fix')
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        mids = sorted(S[('none', 'post')])
        Rk = S85.Ranker([(m, S85.toks(S[(x, 'post')][m])) for x in RARMS for m in mids], T)
        for m in mids:
            r = dict(panel=panel, molecule_id=m)
            for x in RARMS:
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
    have = {a: p for a, p in C1DIR.items() if os.path.exists(os.path.join(MAIN, p, 'kroot/kaggle/working/submission.csv'))}
    assert MAIN_ARM in have and 'own_d_q_fix' in have and 'base' in have, f'c1 の主の腕・基準が無い {sorted(have)}'
    PS.SUB = have
    C = PS.c1_rows()
    s0f = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s0fix/score.json')))
    out = dict(meta=meta, c1_arms=sorted(have), c1_missing=sorted(set(C1DIR) - set(have)),
               rule='p102-s3-rule: 主 own3d_fix_q の Pc < -0.060 → HOLD、それ以外は段 4 をユーザーに諮る (点推定)', cmp={})
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    for nm, a, b in CMP:
        o = dict(arm=a, ref=b, layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], _, bs[ln] = PS.stat(R[mk], a, b)
        ca, cb = a, ('base' if b == 'none' else b)
        if ca in have and cb in have:
            o['layers']['jnp_c1'], _, bs['jnp_c1'] = PS.stat(C, ca, cb)
            o['layers']['jnp_c1']['rule_4_1_fired'] = bool(o['layers']['jnp_c1']['touched'] >= 10 and o['layers']['jnp_c1']['ci'][1] <= 0)
        dmb, de, dmba = (o['layers'][k]['d'] for k in ('MB116_nonpep', 'E180_400', 'MB116'))
        dc1 = o['layers'].get('jnp_c1', {}).get('d')
        if dc1 is not None:
            o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
            o['Pc_ci'] = PS.ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
            o['Pc_sens'] = {'f1=0.30_mb_np': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmb + F_OUT * de, 5),
                            'f1=0.10_mb_all': round(F1 * dc1 + (1 - F1 - F_OUT) * dmba + F_OUT * de, 5),
                            'f1=0.30_mb_all': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmba + F_OUT * de, 5)}
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_no_c1_ci'] = PS.ci((1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
        o['layers_4_1'] = {ln: dict(n=o['layers'][ln]['n'], d=o['layers'][ln]['d'], ci=o['layers'][ln]['ci'], touched=o['layers'][ln]['touched'],
                                    fired_upper_le_0=bool(o['layers'][ln]['ci'][1] <= 0))
                           for ln in ('MB116_nonpep', 'E180_sibless', 'jnp_c1') if ln in o['layers']}
        out['cmp'][nm] = o
        print(nm, json.dumps({k: v for k, v in o.items() if k not in ('layers', 'layers_4_1')}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    # identity: own_d_q_fix の再採点 = p102-s0fix
    ref = s0f['cmp']['own_d_q_fix']
    idt = {ln: (out['cmp']['own_d_q_fix']['layers'][ln]['d'], ref['layers'][ln]['d']) for ln in ('E180_400', 'MB116_nonpep', 'MB116', 'jnp_c1')}
    out['identity_own_d_q_fix_vs_s0fix'] = idt
    assert all(abs(x - y) < 1e-9 for x, y in idt.values()), f'own_d_q_fix の再採点が p102-s0fix と違う {idt}'
    m = out['cmp'][MAIN_ARM]
    pc = m['Pc']
    out['verdict'] = dict(Pc=pc, Pc_ci=m['Pc_ci'], line=STOP3, hold=bool(pc < STOP3), next='HOLD' if pc < STOP3 else '段 4 をユーザーに諮る',
                          Pc_no_c1=m['Pc_no_c1'], same_sign_no_c1=bool((pc < 0) == (m['Pc_no_c1'] < 0)),
                          P_keep=round(PS.Phi((G_STAR + pc) / SIG), 3), stage0fix_Pc=ref['Pc'],
                          vs_stage0_dPc=out['cmp']['vs_stage0'].get('Pc'), forecast_from_stage0=round(ref['Pc'] + PS.ADJ, 5))
    print('[p102 s3] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    P = pd.concat([R, C], ignore_index=True)
    for c in [c for c in P.columns if c.startswith('k_')]:
        P[c] = P[c].map(lambda t: ';'.join(t) if isinstance(t, tuple) else None)
    P.to_parquet(os.path.join(MAIN, 'processed/p102/s3_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
