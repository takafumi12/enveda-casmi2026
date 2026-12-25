"""PROP-103 段 1 O1O2 (`p103-s1-rule` の群 O1O2) の採点と止める線 (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p103_s1_replay.py): data/processed/p103/replay_o12/replay/<panel>/p103_variants.parquet (腕 own3d_fix_q・base_ag・o12)
jnp_c1: 基準 = PROP-102 の own3d_fix_q (data/processed/p102/c1/own3d_fix_q)、腕 = data/processed/p103/c1/o12 (同じ NB の枠の入力だけ自前)
  (c1 は NB をそのまま回すので engine 2 の合意の表も枠ごとに作られる = 再生の base_ag と同じ扱い)
Pc = 0.10·Δ_c1 + 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180_400 (PROP-102 §3 と同じ、p102_score の写し)。
d_O12 = Pc(o12 − base_ag)。止める線: d̂ = −0.001 + d_O7 (0) + d_O12 + 未測の群の事前の中心 (O3O8 0・O6 −0.0025・O5 −0.0025) < d_stop −0.0181
→ HOLD (司令に返す)。点推定で読む。群は決定的なので 1 回 (rule の read_mean2 は O6・O5 の seed の分)。
記述: Pc(base_ag − own3d_fix_q) (合意の表を作り直すだけの差、c1 なし)・Pc(o12 − own3d_fix_q)・§4.1 の層・枠の変わった分子の数。
identity: c1 の own3d_fix_q の MRR = PROP-102 s3 の score.json の jnp_c1 の mrr_arm (branch prop/102-e1-own の evidence)。
出力: experiments/evidence/p103-s1/o12_score.json、分子ごとの表 data/processed/p103/o12_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o12_score.py
"""
import json, math, os, subprocess, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p103/replay_o12/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s1')
COMP = os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')
PANELS = ('e180_400', 'mb116')
RARMS = ('own3d_fix_q', 'base_ag', 'o12')
C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', 'o12': 'processed/p103/c1/o12'}
F1, F_OUT = 0.10, 0.385
G_STAR, SIG = 0.023, 0.020
NB, SEED = 20000, 100
D_STOP, D_PRIOR_REST, D0, D_O7 = -0.0181, -0.005, -0.001, 0.0     # p103-s1-rule (O1O2 後)・O3O8 0 + O6 −0.0025 + O5 −0.0025
# (比較の名前, 腕, 基準, c1 の腕, c1 の基準)
CMP = (('o12', 'o12', 'base_ag', 'o12', 'own3d_fix_q'), ('ag_part', 'base_ag', 'own3d_fix_q', None, None),
       ('o12_vs_s3', 'o12', 'own3d_fix_q', 'o12', 'own3d_fix_q'))


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def boot(d, seed=SEED):
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, len(d), (NB, len(d)))].mean(1)


def ci(b):
    return [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]


def stat(g, a, b, seed=SEED):
    d = (g[f'rr_{a}'] - g[f'rr_{b}']).values
    bb = boot(d, seed) if len(d) else np.zeros(1)
    return dict(n=int(len(d)), mrr_base=round(float(g[f'rr_{b}'].mean()), 5), mrr_arm=round(float(g[f'rr_{a}'].mean()), 5),
                d=round(float(d.mean()), 5), ci=ci(bb), touched=int((g[f'k_{a}'] != g[f'k_{b}']).sum()),
                up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum())), d, bb


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p103_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p103_meta.json')))
        cm = json.load(open(os.path.join(MAIN, 'processed/p103/replay_o12/cands', panel, 'cands_meta.json')))
        meta[panel] = dict(moved_post_vs_base_ag=mt['moved_post_vs_base_ag'], n_added=mt['n_added'],
                           diff_vs_p102_s3={k: v['diff_vs_p102_s3'] for k, v in mt['arms'].items()},
                           gl2_missing_cand={k: v['gl2_missing_cand'] for k, v in mt['arms'].items()},
                           p086_stats={k: v['p086_health'].get('stats') for k, v in mt['arms'].items()},
                           frame={k: cm[k] for k in ('pc_str_changed_vs_q', 'pc_keyset_changed_vs_q', 'pc_top1_key_changed_vs_q',
                                                    'miss_gl_cand', 'miss_ice_cand')})
        assert not any(meta[panel]['diff_vs_p102_s3']['own3d_fix_q'].values()), (panel, 'identity own3d_fix_q')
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


def c1_rows():
    from casmi.metric import metric_key
    Tt = pd.read_parquet(os.path.join(COMP, 'truth.parquet'))
    tk = {str(m): metric_key(s) for m, s in zip(Tt.molecule_id, Tt.smiles)}
    kc = {}

    def keys(s):
        out = []
        for x in str(s).split(';'):
            if x not in kc:
                kc[x] = metric_key(x)
            k = kc[x]
            if k and k not in out:
                out.append(k)
        return out[:25]
    S = {}
    for a, p in C1.items():
        s = pd.read_csv(os.path.join(MAIN, p, 'kroot/kaggle/working/submission.csv'))
        S[a] = {str(m): keys(x) for m, x in zip(s.molecule_id, s.smiles)}
    mids = sorted(S['own3d_fix_q'])
    assert len(mids) == 250 and all(set(S[a]) == set(mids) for a in S), {a: len(v) for a, v in S.items()}
    rr = lambda L, m: next((1.0 / (i + 1) for i, k in enumerate(L) if k == tk[m]), 0.0)  # noqa: E731
    return pd.DataFrame([dict(panel='jnp_c1', molecule_id=m, **{f'rr_{a}': rr(S[a][m], m) for a in S},
                              **{f'k_{a}': tuple(S[a][m]) for a in S}) for m in mids])


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R, meta = replay_rows()
    C = c1_rows()
    s3 = json.loads(subprocess.run(['git', 'show', 'prop/102-e1-own:experiments/evidence/p102-s3/score.json'], cwd=ROOT,
                                   capture_output=True, text=True, check=True).stdout)
    ref_c1 = s3['cmp']['own3d_fix_q']['layers']['jnp_c1']['mrr_arm']
    got_c1 = round(float(C['rr_own3d_fix_q'].mean()), 5)
    assert abs(ref_c1 - got_c1) < 1e-9, f'identity: c1 own3d_fix_q の MRR が p102 s3 と違う {got_c1} vs {ref_c1}'
    ref_e = s3['cmp']['own3d_fix_q']['layers']
    got_e = {'E180_400': round(float(R[R.panel == 'e180_400'].rr_own3d_fix_q.mean()), 5),
             'MB116_nonpep': round(float(R[(R.panel == 'mb116') & (R.pep == False)].rr_own3d_fix_q.mean()), 5)}  # noqa: E712
    for k, v in got_e.items():
        assert abs(v - ref_e[k]['mrr_arm']) < 1e-9, f'identity: 再生 own3d_fix_q の {k} の MRR が p102 s3 と違う {v} vs {ref_e[k]["mrr_arm"]}'
    out = dict(meta=meta, identity=dict(c1_own3d_fix_q_mrr=[got_c1, ref_c1], replay_own3d_fix_q_mrr={k: [v, ref_e[k]['mrr_arm']] for k, v in got_e.items()}),
               rule='p103-s1-rule 群 O1O2: d̂ = −0.001 + d_O7 + d_O12 + 未測の事前の中心 (−0.005) < d_stop −0.0181 → HOLD (点推定、1 回)', cmp={})
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    for nm, a, b, ca, cb in CMP:
        o = dict(arm=a, ref=b, layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], _, bs[ln] = stat(R[mk], a, b)
        if ca:
            o['layers']['jnp_c1'], _, bs['jnp_c1'] = stat(C, ca, cb)
        dmb, de, dmba = (o['layers'][k]['d'] for k in ('MB116_nonpep', 'E180_400', 'MB116'))
        if ca:
            dc1 = o['layers']['jnp_c1']['d']
            o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
            o['Pc_ci'] = ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
            o['Pc_sens'] = {'f1=0.30_mb_np': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmb + F_OUT * de, 5),
                            'f1=0.10_mb_all': round(F1 * dc1 + (1 - F1 - F_OUT) * dmba + F_OUT * de, 5)}
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_no_c1_ci'] = ci((1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
        out['cmp'][nm] = o
        print(nm, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    d12 = out['cmp']['o12']['Pc']
    dhat = round(D0 + D_O7 + d12 + D_PRIOR_REST, 5)
    out['verdict'] = dict(d_O12=d12, d_O12_ci=out['cmp']['o12']['Pc_ci'], d_hat=dhat, d_stop=D_STOP, hold=bool(dhat < D_STOP),
                          per_group_line_alone=round(D_STOP - D0 - D_O7 - D_PRIOR_REST, 5),
                          next='HOLD (司令に返す)' if dhat < D_STOP else 'O3O8 へ進む',
                          P_keep_shift=round(Phi((G_STAR - 0.041 + d12) / SIG) - Phi((G_STAR - 0.041) / SIG), 4))
    print('[p103 o12] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'o12_score.json'), 'w'), indent=1, ensure_ascii=False)
    R.to_parquet(os.path.join(MAIN, 'processed/p103/o12_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
