"""PROP-103 段 1 O5 (`p103-s1-rule` の群 O5) の採点と止める線 (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p103_s1_replay5.py): data/processed/p103/replay_o5/replay/<panel>/p103_variants.parquet (腕 base_ag・o5s0・o5s1)
jnp_c1: 基準 = PROP-102 の own3d_fix_q (data/processed/p102/c1/own3d_fix_q)、腕 = data/processed/p103/c1/o5s0・o5s1
  (同じ NB の ranker (a) の学習行 rank_train.npz だけ自前、scripts/p103_s1_c1nb5.py)。床 = O6 で回した data/processed/p103/c1/o6floor (同じ NB の回し直し、O5 では回し直さない)
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400 (PROP-102 §3 と同じ、p103_s1_o12_score の関数)。
d_O5 = (Pc(o5s0 − base_ag) + Pc(o5s1 − base_ag)) / 2 (主、rule の read_mean2、c1 の基準は own3d_fix_q = O1O2・O3O8 と同じ)。
CI は seed 2 本の bootstrap の列 (同じ分子の再標本) の平均から。
止める線: d̂ = −0.001 + d_O7 (0) + d_O12 + d_O38 + d_O6 + d_O5 < d_stop −0.0207 → HOLD (点推定、O5 は最後の群)。
記述: 床 (E180・MB の engine 2 の list の差 = e2o5_check.json、c1 = Δ(o6floor − own3d_fix_q))、c1 の基準を床に替えた d_O5、seed ごとの Pc・層。
identity: 再生 base_ag の MRR = o12_score.json の mrr_base (E180_400・MB116_nonpep)、c1 own3d_fix_q の MRR = 同 jnp_c1。
出力: experiments/evidence/p103-s1/o5_score.json、分子ごとの表 data/processed/p103/o5_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o5_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s1_o12_score as O  # noqa: E402

MAIN, EV, S85 = O.MAIN, O.EV, O.S85
RP = os.path.join(MAIN, 'processed/p103/replay_o5/replay')
PANELS = O.PANELS
SEEDS = ('o5s0', 'o5s1')
RARMS = ('base_ag',) + SEEDS
C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', 'o5s0': 'processed/p103/c1/o5s0', 'o5s1': 'processed/p103/c1/o5s1',
      'o6floor': 'processed/p103/c1/o6floor'}
D_STOP, D0, D_O7 = -0.0207, -0.001, 0.0     # p103-s1-rule の群 O5 (最後の群、残りの事前の中心は無い)


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p103_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p103_meta.json')))
        cm = json.load(open(os.path.join(MAIN, 'processed/p103/replay_o5/cands', panel, 'cands_meta.json')))
        meta[panel] = dict(moved_post_vs_base_ag=mt['moved_post_vs_base_ag'], n_added=mt['n_added'],
                           diff_vs_o12_base_ag={k: v['diff_vs_o12_base_ag'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()},
                           xf={k: v.get('xf') for k, v in mt['arms'].items()},
                           p086_stats={k: v['p086_health'].get('stats') for k, v in mt['arms'].items()},
                           eng=cm['arms'], miss=dict(gl=cm['miss_gl_cand'], ice=cm['miss_ice_cand']))
        assert not any(meta[panel]['diff_vs_o12_base_ag']['base_ag'].values()), (panel, 'identity base_ag')
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        mids = sorted(S[('base_ag', 'post')])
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
    O.C1 = C1
    C = O.c1_rows()
    o12 = json.load(open(os.path.join(EV, 'o12_score.json')))
    o38 = json.load(open(os.path.join(EV, 'o38_score.json')))
    o6s = json.load(open(os.path.join(EV, 'o6_score.json')))
    e2c = json.load(open(os.path.join(EV, 'e2o5_check.json')))
    L12 = o12['cmp']['o12']['layers']
    got = {'E180_400': round(float(R[R.panel == 'e180_400'].rr_base_ag.mean()), 5),
           'MB116_nonpep': round(float(R[(R.panel == 'mb116') & (R.pep == False)].rr_base_ag.mean()), 5),  # noqa: E712
           'jnp_c1': round(float(C.rr_own3d_fix_q.mean()), 5)}
    for k, v in got.items():
        assert abs(v - L12[k]['mrr_base']) < 1e-9, f'identity: {k} の基準の MRR が o12_score と違う {v} vs {L12[k]["mrr_base"]}'
    F1, F_OUT = O.F1, O.F_OUT
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    out = dict(meta=meta, identity={k: [v, L12[k]['mrr_base']] for k, v in got.items()},
               e2o5={a: v['panels'] for a, v in e2c['arms'].items()},
               floor_engine2={p: {k: v[k] for k in ('floor_list_mismatch', 'floor_agree_mismatch')} for p, v in e2c['floor'].items()},
               rule='p103-s1-rule 群 O5: d_O5 = seed 2 本の Pc(o5s − base_ag) の平均、d̂ = −0.001 + d_O7 + d_O12 + d_O38 + d_O6 + d_O5 '
                    '< d_stop −0.0207 → HOLD (点推定)', cmp={})
    BS = {}
    for a in SEEDS:
        o = dict(arm=a, ref='base_ag', c1_ref='own3d_fix_q', layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], _, bs[ln] = O.stat(R[mk], a, 'base_ag')
        o['layers']['jnp_c1'], _, bs['jnp_c1'] = O.stat(C, a, 'own3d_fix_q')
        o['layers']['jnp_c1_vs_floor'], _, bs['jnp_c1_vs_floor'] = O.stat(C, a, 'o6floor')
        dc1, dmb, de = (o['layers'][k]['d'] for k in ('jnp_c1', 'MB116_nonpep', 'E180_400'))
        o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        BS[a] = F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400']
        o['Pc_ci'] = O.ci(BS[a])
        o['Pc_c1_vs_floor'] = round(F1 * o['layers']['jnp_c1_vs_floor']['d'] + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        out['cmp'][a] = o
        print(a, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    fl, _, bfl = O.stat(C, 'o6floor', 'own3d_fix_q')
    out['floor_c1'] = dict(d=fl['d'], ci=fl['ci'], touched=fl['touched'], n=fl['n'], Pc_floor=round(F1 * fl['d'], 5))
    print('floor_c1', out['floor_c1'], flush=True)
    d6 = round((out['cmp']['o5s0']['Pc'] + out['cmp']['o5s1']['Pc']) / 2, 5)
    d6_ci = O.ci((BS['o5s0'] + BS['o5s1']) / 2)
    d6_vf = round((out['cmp']['o5s0']['Pc_c1_vs_floor'] + out['cmp']['o5s1']['Pc_c1_vs_floor']) / 2, 5)
    d12, d38, d06 = o12['verdict']['d_O12'], o38['verdict']['d_O38'], o6s['verdict']['d_O6']
    dhat = round(D0 + D_O7 + d12 + d38 + d06 + d6, 5)
    out['verdict'] = dict(d_O5=d6, d_O5_ci=d6_ci, d_O5_seeds=[out['cmp'][a]['Pc'] for a in SEEDS], d_O5_c1_vs_floor=d6_vf,
                          d_O12=d12, d_O38=d38, d_O6=d06, d_hat=dhat, d_stop=D_STOP, hold=bool(dhat < D_STOP),
                          per_group_line_alone=round(D_STOP - D0 - D_O7 - d12 - d38 - d06, 5),
                          next='HOLD (司令に返す)' if dhat < D_STOP else '段 1 の全群済み、止めない (engine 1 側は司令)',
                          P_keep_shift=round(O.Phi((O.G_STAR - 0.041 + d6) / O.SIG) - O.Phi((O.G_STAR - 0.041) / O.SIG), 4))
    print('[p103 o5] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'o5_score.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    R.to_parquet(os.path.join(MAIN, 'processed/p103/o5_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
