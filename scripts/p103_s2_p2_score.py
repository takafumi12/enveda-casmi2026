"""PROP-103 段 2 腕 P2 の採点と線 (`p103-s2-rule`) (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p103_s2_replay.py、P103_RARMS): data/processed/p103/s2/replay_p2/replay/<panel>/p103_variants.parquet (腕 base_ag・p2s11・p2s12)
jnp_c1: 基準 = PROP-102 の own3d_fix_q、腕 = data/processed/p103/s2/c1/p2s<seed> (NB casmi26-p103p2 = 資産の木 assets_v1d、
  cell 17 は p2/c1/p2s<seed>_capture.pkl を inject)。床 = data/processed/p103/c1/o6floor
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400 (PROP-102 §3 と同じ、p103_s1_o12_score の関数)。
線 (p103-s2-rule、点推定で読む): d̂₂ = 段 1 の和 −0.0065 + d_E1、d_E1 = 2 本 (p2s11・p2s12) の平均の Pc(P2 − base_ag)。
  d̂₂ < −0.0224 → HOLD (止める)、それ以外 → 通過 (段 3 前へ)。CI は記録だけ。
記述: 腕ごとの Pc・層・c1 の基準を床に替えた値・P2 − P1 (学び直しの揺れ、P1 は p1_per_molecule.parquet)・2 本の差。
identity: 再生 base_ag の MRR = o12_score.json の mrr_base、c1 own3d_fix_q の MRR = 同 jnp_c1、base_ag の再生は o12 と全段一致。
出力: experiments/evidence/p103-s2/p2_score.json、分子ごとの表 data/processed/p103/s2/p2_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_p2_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s1_o12_score as O  # noqa: E402

MAIN, S85 = O.MAIN, O.S85
EV1 = O.EV
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2')
S2 = os.path.join(MAIN, 'processed/p103/s2')
RP = os.path.join(S2, 'replay_p2/replay')
PANELS = O.PANELS
ARMS = ('p2s11', 'p2s12')
AVG = 'p2avg'
RARMS = ('base_ag',) + ARMS
C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', 'p2s11': 'processed/p103/s2/c1/p2s11', 'p2s12': 'processed/p103/s2/c1/p2s12',
      'o6floor': 'processed/p103/c1/o6floor'}
D_STAGE1, D_STOP = -0.0065, -0.0224     # p103-s2-rule


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p103_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p103_meta.json')))
        cm = json.load(open(os.path.join(S2, 'replay_p2/cands', panel, 'cands_meta.json')))
        meta[panel] = dict(moved_post_vs_base_ag=mt['moved_post_vs_base_ag'], n_added=mt['n_added'],
                           diff_vs_o12_base_ag={k: v['diff_vs_o12_base_ag'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()},
                           xf={k: v.get('xf') for k, v in mt['arms'].items()},
                           p086_stats={k: v['p086_health'].get('stats') for k, v in mt['arms'].items()},
                           cands=dict(arms=cm['arms'], **{k: cm[k] for k in ('pc_str_changed_vs_q', 'pc_keyset_changed_vs_q',
                                                                              'pc_top1_key_changed_vs_q', 'cand_base',
                                                                              'miss_gl_cand', 'miss_ice_cand')}))
        assert not any(meta[panel]['diff_vs_o12_base_ag']['base_ag'].values()), (panel, 'identity base_ag')
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        mids = sorted(S[('base_ag', 'post')])
        assert all(set(S[(a, 'post')]) == set(mids) for a in ARMS), panel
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


def add_avg(df):
    df[f'rr_{AVG}'] = df[[f'rr_{a}' for a in ARMS]].mean(1)
    df[f'k_{AVG}'] = [tuple(x) for x in zip(*(df[f'k_{a}'] for a in ARMS))]
    return df


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R, meta = replay_rows()
    O.C1 = C1
    C = O.c1_rows()
    o12 = json.load(open(os.path.join(EV1, 'o12_score.json')))
    L12 = o12['cmp']['o12']['layers']
    got = {'E180_400': round(float(R[R.panel == 'e180_400'].rr_base_ag.mean()), 5),
           'MB116_nonpep': round(float(R[(R.panel == 'mb116') & (R.pep == False)].rr_base_ag.mean()), 5),  # noqa: E712
           'jnp_c1': round(float(C.rr_own3d_fix_q.mean()), 5)}
    for k, v in got.items():
        assert abs(v - L12[k]['mrr_base']) < 1e-9, f'identity: {k} の基準の MRR が o12_score と違う {v} vs {L12[k]["mrr_base"]}'
    # P1 の分子ごとの rr (記述: P2 − P1 = D・行・ranker の学び直しの分)
    P1 = pd.read_parquet(os.path.join(S2, 'p1_per_molecule.parquet'))
    p1r = dict(zip(zip(P1.panel, P1.molecule_id.astype(str)), P1.rr_p1))
    p1k = dict(zip(zip(P1.panel, P1.molecule_id.astype(str)), P1.k_p1))
    for df in (R, C):
        add_avg(df)
        df['rr_p1'] = [p1r[(p, str(m))] for p, m in zip(df.panel, df.molecule_id)]
        df['k_p1'] = [tuple(p1k[(p, str(m))]) for p, m in zip(df.panel, df.molecule_id)]
    F1, F_OUT = O.F1, O.F_OUT
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    out = dict(meta=meta, identity={k: [v, L12[k]['mrr_base']] for k, v in got.items()},
               rule='p103-s2-rule: d̂₂ = −0.0065 + d_E1 (2 本の平均の Pc(P2 − base_ag)) < −0.0224 で HOLD、点推定で読む', cmp={})

    def pc(arm, ref, c1ref):
        o = dict(arm=arm, ref=ref, c1_ref=c1ref, layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], _, bs[ln] = O.stat(R[mk], arm, ref)
        o['layers']['jnp_c1'], _, bs['jnp_c1'] = O.stat(C, arm, c1ref)
        dc1, dmb, de = (o['layers'][k]['d'] for k in ('jnp_c1', 'MB116_nonpep', 'E180_400'))
        o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_ci'] = O.ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        if c1ref == 'own3d_fix_q':
            o['layers']['jnp_c1_vs_floor'], _, _ = O.stat(C, arm, 'o6floor')
            o['Pc_c1_vs_floor'] = round(F1 * o['layers']['jnp_c1_vs_floor']['d'] + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        print(arm, '−', ref, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
        return o
    for a in ARMS + (AVG,):
        out['cmp'][a] = pc(a, 'base_ag', 'own3d_fix_q')
    for a in ARMS + (AVG,):
        out['cmp'][f'{a}_vs_p1'] = pc(a, 'p1', 'p1')
    out['cmp']['p2s12_vs_p2s11'] = pc('p2s12', 'p2s11', 'p2s11')
    fl, _, _ = O.stat(C, 'o6floor', 'own3d_fix_q')
    out['floor_c1'] = dict(d=fl['d'], ci=fl['ci'], touched=fl['touched'], n=fl['n'], Pc_floor=round(F1 * fl['d'], 5))
    d_e1 = out['cmp'][AVG]['Pc']
    assert abs(d_e1 - np.mean([out['cmp'][a]['Pc'] for a in ARMS])) < 2e-5, '平均の Pc が腕の Pc の平均と違う'
    d_hat = round(D_STAGE1 + d_e1, 5)
    out['verdict'] = dict(d_E1=d_e1, d_E1_ci=out['cmp'][AVG]['Pc_ci'], d_E1_by_seed={a: out['cmp'][a]['Pc'] for a in ARMS},
                          d_hat2=d_hat, d_stop=D_STOP, stop=bool(d_hat < D_STOP),
                          reading='HOLD (止める)' if d_hat < D_STOP else '通過 (段 3 前へ)')
    print('[p103 s2 p2] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    print('floor_c1', out['floor_c1'], flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'p2_score.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.concat([R, C], ignore_index=True).to_parquet(os.path.join(S2, 'p2_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
