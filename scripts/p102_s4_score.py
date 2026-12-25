"""PROP-102 段 4 (`submission-p102-s4-rule`) の採点と判定 (.venv、rdkit 2026.3.3、casmi.metric の key)。p102_s3_score の関数を使い、腕・出力先だけ替える。

再生 (scripts/p102_s4_replay.py): data/processed/p102/replay_s4/replay/<panel>/p102_variants.parquet (腕 none・own_d_q_fix・own3d_fix_q・own3d_nodv_q・sub_q)
jnp_c1: base = PROP-100 base / own3d_fix_q = p102-s3 の c1 / own3d_nodv_q = data/processed/p102/c1/own3d_nodv_q (inject) /
        sub_q = 提出物そのものの jnp_c1 の全セル (data/processed/p102/psmoke_s4/jnp_c1)
判定: L_dv = Pc(own3d_nodv_q) − Pc(own3d_fix_q) < −0.010 → 司令に返す (−0.006 未満は要確認) / I6: Pc(sub_q) − Pc(own3d_nodv_q) ≥ −0.005
identity: 再生の none = p097 B・own_d_q_fix = s0fix (p102_s3_replay の assert)、own3d_fix_q の Pc = p102-s3 の Pc (記述の照合、再生の add が増えた分だけ動きうる)
出力: experiments/evidence/p102-s4/score.json、分子ごとの表 data/processed/p102/s4_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4_score.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_s3_score as S  # noqa: E402

MAIN = S.MAIN
PS = S.PS
S.RP = os.path.join(MAIN, 'processed/p102/replay_s4/replay')
S.RARMS = ('none', 'own_d_q_fix', 'own3d_fix_q', 'own3d_nodv_q', 'sub_q')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s4')
CMP = (('own3d_nodv_q', 'own3d_nodv_q', 'none'), ('own3d_fix_q', 'own3d_fix_q', 'none'), ('sub_q', 'sub_q', 'none'),
       ('dv_loss', 'own3d_nodv_q', 'own3d_fix_q'), ('i6_sub_vs_measure', 'sub_q', 'own3d_nodv_q'))
C1DIR = {'base': 'processed/p100/c1/base', 'own3d_fix_q': 'processed/p102/c1/own3d_fix_q',
         'own3d_nodv_q': 'processed/p102/c1/own3d_nodv_q', 'sub_q': 'processed/p102/psmoke_s4/jnp_c1'}
L_RET, L_CHK, L_I6 = -0.010, -0.006, -0.005


def cmp_one(R, C, have, a, b):
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    o, bs = dict(arm=a, ref=b, layers={}), {}
    for ln, mk in layers.items():
        o['layers'][ln], _, bs[ln] = PS.stat(R[mk], a, b)
    cb = 'base' if b == 'none' else b
    assert a in have and cb in have, f'c1 が無い {a} {cb}'
    o['layers']['jnp_c1'], _, bs['jnp_c1'] = PS.stat(C, a, cb)
    F1, FO = PS.F1, PS.F_OUT
    dmb, de, dc1 = (o['layers'][k]['d'] for k in ('MB116_nonpep', 'E180_400', 'jnp_c1'))
    o['Pc'] = round(F1 * dc1 + (1 - F1 - FO) * dmb + FO * de, 5)
    o['Pc_ci'] = PS.ci(F1 * bs['jnp_c1'] + (1 - F1 - FO) * bs['MB116_nonpep'] + FO * bs['E180_400'])
    o['Pc_no_c1'] = round((1 - F1 - FO) * dmb + FO * de, 5)
    return o


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R, meta = S.replay_rows()
    have = {a: p for a, p in C1DIR.items() if os.path.exists(os.path.join(MAIN, p, 'kroot/kaggle/working/submission.csv'))}
    assert set(have) == set(C1DIR), f'c1 が欠けた {sorted(set(C1DIR) - set(have))}'
    PS.SUB = have
    C = PS.c1_rows()
    out = dict(rule='submission-p102-s4-rule', meta=meta, cmp={})
    for nm, a, b in CMP:
        o = out['cmp'][nm] = cmp_one(R, C, have, a, b)
        print(nm, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    s3 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s3/score.json')))['cmp']['own3d_fix_q']
    out['identity_own3d_fix_q_vs_s3'] = {ln: (out['cmp']['own3d_fix_q']['layers'][ln]['d'], s3['layers'][ln]['d']) for ln in ('E180_400', 'MB116_nonpep', 'jnp_c1')}
    out['identity_own3d_fix_q_vs_s3']['Pc'] = (out['cmp']['own3d_fix_q']['Pc'], s3['Pc'])
    ldv, i6 = out['cmp']['dv_loss']['Pc'], out['cmp']['i6_sub_vs_measure']['Pc']
    out['verdict'] = dict(L_dv=ldv, L_dv_ci=out['cmp']['dv_loss']['Pc_ci'], return_to_commander=bool(ldv < L_RET), check=bool(L_RET <= ldv < L_CHK),
                          I6_dPc=i6, I6_dPc_ci=out['cmp']['i6_sub_vs_measure']['Pc_ci'], I6_pc_ok=bool(i6 >= L_I6),
                          Pc_measure_nodv=out['cmp']['own3d_nodv_q']['Pc'], Pc_sub=out['cmp']['sub_q']['Pc'],
                          P_keep_measure=round(PS.Phi((PS.G_STAR + out['cmp']['own3d_nodv_q']['Pc']) / PS.SIG), 3),
                          P_keep_sub=round(PS.Phi((PS.G_STAR + out['cmp']['sub_q']['Pc']) / PS.SIG), 3))
    print('[p102 s4] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    P = pd.concat([R, C], ignore_index=True)
    for c in [c for c in P.columns if c.startswith('k_')]:
        P[c] = P[c].map(lambda t: ';'.join(t) if isinstance(t, tuple) else None)
    P.to_parquet(os.path.join(MAIN, 'processed/p102/s4_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
