"""PROP-103 段 3 前の腕 p2nodv_s11 の採点と線 (`p103-s3-rule`) (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生: data/processed/p103/s3/replay_nodv/replay/<panel>/p103_variants.parquet (腕 base_ag・p2nodv_s11、p103_s2_replay.py の P103_RARMS)
jnp_c1: 基準 = PROP-102 の own3d_fix_q、腕 = data/processed/p103/s3/c1/p2nodv_s11 (NB casmi26-p103p2 = 資産の木 assets_v1d、
  cell 17 は s3/nodv/c1/p2nodv_s11_capture.pkl を inject)。床 = data/processed/p103/c1/o6floor
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400 (p103_s2_p2_score と同じ関数)。
線 (p103-s3-rule、点推定): d̂₃ = −0.0065 + Pc(p2nodv_s11 − base_ag) < −0.0233 → HOLD、それ以外 → 通過 (δ′4 の全量へ)。
記述: Pc(p2nodv_s11 − p2s11) (derivation を外した分、p2s11 は p2_per_molecule.parquet)・層・c1 の床。
identity: 再生 base_ag の MRR = o12_score.json、base_ag の再生は o12 と全段一致、p2_per_molecule の rr_base_ag と分子ごとに一致。
出力: experiments/evidence/p103-s3/nodv_score.json、分子ごとの表 data/processed/p103/s3/nodv_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s3_nodv_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s2_p2_score as P  # noqa: E402

O, S85, MAIN = P.O, P.S85, P.MAIN
EV = os.path.join(ROOT, 'experiments/evidence/p103-s3')
S2, S3 = P.S2, os.path.join(MAIN, 'processed/p103/s3')
ARM = 'p2nodv_s11'
D_STAGE1, D_STOP = -0.0065, -0.0233     # p103-s3-rule


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    P.RP = os.path.join(S3, 'replay_nodv/replay')
    P.ARMS, P.RARMS = (ARM,), ('base_ag', ARM)
    P.S2 = os.path.join(S3, '_cands_root')     # replay_rows は S2/replay_p2/cands を読む → s3/replay_nodv/cands に向ける
    os.makedirs(P.S2, exist_ok=True)
    lk = os.path.join(P.S2, 'replay_p2')
    if not os.path.islink(lk):
        os.symlink(os.path.realpath(os.path.join(S3, 'replay_nodv')), lk)
    R, meta = P.replay_rows()
    O.C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', ARM: 'processed/p103/s3/c1/p2nodv_s11', 'p2s11': 'processed/p103/s2/c1/p2s11',
            'o6floor': 'processed/p103/c1/o6floor'}
    C = O.c1_rows()
    o12 = json.load(open(os.path.join(O.EV, 'o12_score.json')))
    L12 = o12['cmp']['o12']['layers']
    got = {'E180_400': round(float(R[R.panel == 'e180_400'].rr_base_ag.mean()), 5),
           'MB116_nonpep': round(float(R[(R.panel == 'mb116') & (R.pep == False)].rr_base_ag.mean()), 5),  # noqa: E712
           'jnp_c1': round(float(C.rr_own3d_fix_q.mean()), 5)}
    for k, v in got.items():
        assert abs(v - L12[k]['mrr_base']) < 1e-9, f'identity: {k} の基準の MRR が o12_score と違う {v} vs {L12[k]["mrr_base"]}'
    P2M = pd.read_parquet(os.path.join(S2, 'p2_per_molecule.parquet'))
    kk = list(zip(P2M.panel, P2M.molecule_id.astype(str)))
    r2 = dict(zip(kk, P2M.rr_p2s11)); k2 = dict(zip(kk, P2M.k_p2s11)); rb = dict(zip(kk, P2M.rr_base_ag))
    Rk = [(p, str(m)) for p, m in zip(R.panel, R.molecule_id)]
    assert all(abs(rb[x] - v) < 1e-12 for x, v in zip(Rk, R.rr_base_ag)), 'identity: base_ag の rr が p2_per_molecule と違う'
    R['rr_p2s11'] = [r2[x] for x in Rk]; R['k_p2s11'] = [tuple(k2[x]) for x in Rk]
    Ck = [(p, str(m)) for p, m in zip(C.panel, C.molecule_id)]
    assert all(abs(r2[x] - v) < 1e-12 for x, v in zip(Ck, C.rr_p2s11)), 'identity: c1 の p2s11 の rr が p2_per_molecule と違う'
    F1, F_OUT = O.F1, O.F_OUT
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    out = dict(meta=meta, identity={k: [v, L12[k]['mrr_base']] for k, v in got.items()},
               rule='p103-s3-rule: d̂₃ = −0.0065 + Pc(p2nodv_s11 − base_ag) < −0.0233 で HOLD、点推定で読む', cmp={})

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
    out['cmp'][ARM] = pc(ARM, 'base_ag', 'own3d_fix_q')
    out['cmp']['p2s11_recheck'] = pc('p2s11', 'base_ag', 'own3d_fix_q')
    out['cmp'][f'{ARM}_vs_p2s11'] = pc(ARM, 'p2s11', 'p2s11')
    p2 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p103-s2/p2_score.json')))
    assert abs(out['cmp']['p2s11_recheck']['Pc'] - p2['cmp']['p2s11']['Pc']) < 1e-9, 'identity: p2s11 の Pc が p2_score と違う'
    d = out['cmp'][ARM]['Pc']
    d_hat = round(D_STAGE1 + d, 5)
    out['verdict'] = dict(Pc=d, Pc_ci=out['cmp'][ARM]['Pc_ci'], d_hat3=d_hat, d_stop=D_STOP, stop=bool(d_hat < D_STOP),
                          reading='HOLD (段 3 に進まず司令に返す)' if d_hat < D_STOP else '通過 (δ′4 の全量へ)')
    print('[p103 s3 nodv] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'nodv_score.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.concat([R, C], ignore_index=True).to_parquet(os.path.join(S3, 'nodv_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
