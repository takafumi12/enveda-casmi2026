"""PROP-103 段 2 腕 P1 の採点 (記述、線は P2 の 2 本の平均に当てる、`p103-s2-rule`) (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p103_s2_replay.py): data/processed/p103/s2/replay_p1/replay/<panel>/p103_variants.parquet (腕 base_ag・p1)
jnp_c1: 基準 = PROP-102 の own3d_fix_q (data/processed/p102/c1/own3d_fix_q)、腕 = data/processed/p103/s2/c1/p1
  (NB casmi26-p103p1 = p102q の照合の期待値だけ assets_v1 に、資産の木 assets_v1、cell 17 は p1_capture.pkl を inject)。
  床 = O6 で回した data/processed/p103/c1/o6floor (同じ NB の回し直し)
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400 (PROP-102 §3 と同じ、p103_s1_o12_score の関数)。
記述: Pc(P1 − base_ag)・層・c1 の基準を床に替えた値・d̂ = 段 1 の和 −0.0065 + Pc(P1) (参考、線は P2 の 2 本の平均)。
identity: 再生 base_ag の MRR = o12_score.json の mrr_base、c1 own3d_fix_q の MRR = 同 jnp_c1、base_ag の再生は o12 と全段一致。
出力: experiments/evidence/p103-s2/p1_score.json、分子ごとの表 data/processed/p103/s2/p1_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_p1_score.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s1_o12_score as O  # noqa: E402

MAIN, S85 = O.MAIN, O.S85
EV1 = O.EV
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2')
S2 = os.path.join(MAIN, 'processed/p103/s2')
RP = os.path.join(S2, 'replay_p1/replay')
PANELS = O.PANELS
ARM = 'p1'
RARMS = ('base_ag', ARM)
C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', ARM: 'processed/p103/s2/c1/p1', 'o6floor': 'processed/p103/c1/o6floor'}
D_STAGE1, D_STOP = -0.0065, -0.0224     # p103-s2-rule (線は P2 の 2 本の平均に当てる。P1 は記述)


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p103_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p103_meta.json')))
        cm = json.load(open(os.path.join(S2, 'replay_p1/cands', panel, 'cands_meta.json')))
        meta[panel] = dict(moved_post_vs_base_ag=mt['moved_post_vs_base_ag'], n_added=mt['n_added'],
                           diff_vs_o12_base_ag={k: v['diff_vs_o12_base_ag'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()},
                           xf={k: v.get('xf') for k, v in mt['arms'].items()},
                           p086_stats={k: v['p086_health'].get('stats') for k, v in mt['arms'].items()},
                           cands={k: cm[k] for k in ('base_keyseq_changed', 'base_keyset_changed', 'pc_str_changed_vs_q',
                                                     'pc_keyset_changed_vs_q', 'pc_top1_key_changed_vs_q', 'pc_mol_only_q',
                                                     'pc_mol_only_p1', 'cand_base', 'cand_p1', 'mol_cand_changed',
                                                     'miss_gl_cand', 'miss_ice_cand')})
        assert not any(meta[panel]['diff_vs_o12_base_ag']['base_ag'].values()), (panel, 'identity base_ag')
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        mids = sorted(S[('base_ag', 'post')])
        assert set(S[(ARM, 'post')]) == set(mids), panel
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
    o12 = json.load(open(os.path.join(EV1, 'o12_score.json')))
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
               rule='p103-s2-rule: P1 は記述 (線 d̂₂ = −0.0065 + d_E1 < −0.0224 は P2 の 2 本の平均に当てる)')
    o = dict(arm=ARM, ref='base_ag', c1_ref='own3d_fix_q', layers={})
    bs = {}
    for ln, mk in layers.items():
        o['layers'][ln], _, bs[ln] = O.stat(R[mk], ARM, 'base_ag')
    o['layers']['jnp_c1'], _, bs['jnp_c1'] = O.stat(C, ARM, 'own3d_fix_q')
    o['layers']['jnp_c1_vs_floor'], _, bs['jnp_c1_vs_floor'] = O.stat(C, ARM, 'o6floor')
    dc1, dmb, de = (o['layers'][k]['d'] for k in ('jnp_c1', 'MB116_nonpep', 'E180_400'))
    o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
    o['Pc_ci'] = O.ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
    o['Pc_c1_vs_floor'] = round(F1 * o['layers']['jnp_c1_vs_floor']['d'] + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
    o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
    out['cmp'] = {ARM: o}
    fl, _, _ = O.stat(C, 'o6floor', 'own3d_fix_q')
    out['floor_c1'] = dict(d=fl['d'], ci=fl['ci'], touched=fl['touched'], n=fl['n'], Pc_floor=round(F1 * fl['d'], 5))
    out['describe'] = dict(d_E1_P1=o['Pc'], d_hat_P1_ref=round(D_STAGE1 + o['Pc'], 5), d_stop=D_STOP,
                           note='P1 は D・学習行・ranker を base のまま (pool・表・知名度・枠だけ pool_v1)。線は P2 の 2 本の平均')
    print(ARM, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
          {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    print('floor_c1', out['floor_c1'], flush=True)
    print('[p103 s2 p1] describe', json.dumps(out['describe'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'p1_score.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.concat([R, C], ignore_index=True).to_parquet(os.path.join(S2, 'p1_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
