"""PROP-103 段 1 O3O8 (`p103-s1-rule` の群 O3O8) の採点と止める線 (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p103_s1_replay38.py): data/processed/p103/replay_o38/replay/<panel>/p103_variants.parquet (腕 base_ag・o38・o38_g2none)
jnp_c1: 基準 = PROP-102 の own3d_fix_q (data/processed/p102/c1/own3d_fix_q)、腕 = data/processed/p103/c1/o38
  (同じ NB の engine 2 の pool の入力 3 つだけ自前、scripts/p103_s1_c1nb38.py。c1 は engine 2 も合意の表もその場で作る)
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400 (PROP-102 §3 と同じ、p103_s1_o12_score の関数を使う)。
d_O38 = Pc(o38 − base_ag) (主)。止める線: d̂ = −0.001 + d_O7 (0) + d_O12 (o12_score.json) + d_O38 + 未測の群の事前の中心
(O6 −0.0025・O5 −0.0025) < d_stop −0.0187 → HOLD (司令に返す)。点推定で読む。engine 2 の再走は決定的 (e2ag で p084 と全分子一致) なので 1 回。
記述: Pc(o38_g2none − base_ag) (GL2 を埋めない場合)・engine 2 の list の変わった分子の数・層。
identity: 再生 base_ag の MRR = o12_score.json の o12 の mrr_base (E180_400・MB116_nonpep)、c1 own3d_fix_q の MRR = 同 jnp_c1 の mrr_base。
出力: experiments/evidence/p103-s1/o38_score.json、分子ごとの表 data/processed/p103/o38_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o38_score.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s1_o12_score as O  # noqa: E402

MAIN, EV, S85 = O.MAIN, O.EV, O.S85
RP = os.path.join(MAIN, 'processed/p103/replay_o38/replay')
PANELS = O.PANELS
RARMS = ('base_ag', 'o38', 'o38_g2none')
C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', 'o38': 'processed/p103/c1/o38'}
D_STOP, D_PRIOR_REST, D0, D_O7 = -0.0187, -0.005, -0.001, 0.0     # p103-s1-rule (O3O8 後)・O6 −0.0025 + O5 −0.0025
CMP = (('o38', 'o38', 'base_ag', 'o38', 'own3d_fix_q'), ('o38_g2none', 'o38_g2none', 'base_ag', 'o38', 'own3d_fix_q'),
       ('g2fill', 'o38', 'o38_g2none', None, None))


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p103_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p103_meta.json')))
        cm = json.load(open(os.path.join(MAIN, 'processed/p103/replay_o38/cands', panel, 'cands_meta.json')))
        meta[panel] = dict(moved_post_vs_base_ag=mt['moved_post_vs_base_ag'], n_added=mt['n_added'],
                           diff_vs_o12_base_ag={k: v['diff_vs_o12_base_ag'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()},
                           xf={k: v.get('xf') for k, v in mt['arms'].items()},
                           p086_stats={k: v['p086_health'].get('stats') for k, v in mt['arms'].items()},
                           eng={k: cm[k] for k in ('eng_str_changed', 'eng_keyset_changed', 'eng_top1_key_changed', 'cand_new_str',
                                                  'mol_cand_changed', 'miss_gl_cand', 'miss_ice_cand')})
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
    L12 = o12['cmp']['o12']['layers']
    got = {'E180_400': round(float(R[R.panel == 'e180_400'].rr_base_ag.mean()), 5),
           'MB116_nonpep': round(float(R[(R.panel == 'mb116') & (R.pep == False)].rr_base_ag.mean()), 5),  # noqa: E712
           'jnp_c1': round(float(C.rr_own3d_fix_q.mean()), 5)}
    for k, v in got.items():
        assert abs(v - L12[k]['mrr_base']) < 1e-9, f'identity: {k} の基準の MRR が o12_score と違う {v} vs {L12[k]["mrr_base"]}'
    out = dict(meta=meta, identity={k: [v, L12[k]['mrr_base']] for k, v in got.items()},
               rule='p103-s1-rule 群 O3O8: d̂ = −0.001 + d_O7 + d_O12 + d_O38 + 未測の事前の中心 (−0.005) < d_stop −0.0187 → HOLD (点推定、1 回)', cmp={})
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    F1, F_OUT = O.F1, O.F_OUT
    for nm, a, b, ca, cb in CMP:
        o = dict(arm=a, ref=b, layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], _, bs[ln] = O.stat(R[mk], a, b)
        if ca:
            o['layers']['jnp_c1'], _, bs['jnp_c1'] = O.stat(C, ca, cb)
        dmb, de, dmba = (o['layers'][k]['d'] for k in ('MB116_nonpep', 'E180_400', 'MB116'))
        if ca:
            dc1 = o['layers']['jnp_c1']['d']
            o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
            o['Pc_ci'] = O.ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
            o['Pc_sens'] = {'f1=0.30_mb_np': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmb + F_OUT * de, 5),
                            'f1=0.10_mb_all': round(F1 * dc1 + (1 - F1 - F_OUT) * dmba + F_OUT * de, 5)}
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_no_c1_ci'] = O.ci((1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
        out['cmp'][nm] = o
        print(nm, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    d12 = o12['verdict']['d_O12']
    d38 = out['cmp']['o38']['Pc']
    dhat = round(D0 + D_O7 + d12 + d38 + D_PRIOR_REST, 5)
    out['verdict'] = dict(d_O38=d38, d_O38_ci=out['cmp']['o38']['Pc_ci'], d_O12=d12, d_hat=dhat, d_stop=D_STOP, hold=bool(dhat < D_STOP),
                          per_group_line_alone=round(D_STOP - D0 - D_O7 - d12 - D_PRIOR_REST, 5),
                          next='HOLD (司令に返す)' if dhat < D_STOP else 'O6 へ進む',
                          P_keep_shift=round(O.Phi((O.G_STAR - 0.041 + d38) / O.SIG) - O.Phi((O.G_STAR - 0.041) / O.SIG), 4))
    print('[p103 o38] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'o38_score.json'), 'w'), indent=1, ensure_ascii=False)
    R.to_parquet(os.path.join(MAIN, 'processed/p103/o38_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
