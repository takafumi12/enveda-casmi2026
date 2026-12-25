"""PROP-102 段 0 (縮めた腕) の採点と判定 (.venv、rdkit 2026.3.3、casmi.metric の key)。線は `p102-rule` (結果の前に登録)。

入力:
  全段の再生 (scripts/p102_replay.py): data/processed/p102/replay/replay/<panel>/p102_variants.parquet (腕 none・own_d・own_d_q・q)
  jnp_c1 (scripts/p102_c1_chain.sh): data/processed/p102/c1/own_d_q の submission.csv。基準は PROP-100 の腕 base
         (data/processed/p100/c1/base = 自前 runner の base の list を同じ経路で inject、本線の枠 AB)。PROP-100 の own_d (枠 AB) も並べる
量: 腕 − 基準の最終 (post) の 25 本の MRR@25 の paired 差。Δ_MB = MB116 非ペプチド 32 (主)、Δ_E180 = E180 400、Δ_c1 = jnp_c1 250
    Pc = 0.10·Δ_c1 + 0.515·Δ_MB + 0.385·Δ_E180 (点推定で読む)。CI は panel ごとに分子を引く層別 bootstrap (20,000、seed 100) で記録だけ
判定 (`p102-rule` stage0_hold): 主の腕 own_d_q の Pc < −0.050 → HOLD。止めないときも段 3 の予報 (Pc − 0.002) と P_keep(−Pc) = Φ((0.023 + Pc)/0.020)
記述: c1 の項を除いた Pc (0.515·Δ_MB + 0.385·Δ_E180)、f1 0.30・MB 全体の感度、枠の Q 化の腕だけの差 (own_d_q − own_d、q − none)、§4.1 の層
出力: experiments/evidence/p102-s0/score.json、分子ごとの表 data/processed/p102/s0_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_score.py
"""
import json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p102/replay/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p102-s0')
COMP = os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')
SUB = {'base': 'processed/p100/c1/base', 'own_d': 'processed/p100/c1/own_d', 'own_d_q': 'processed/p102/c1/own_d_q',
       'none_nb': 'processed/p096/c1/none'}
PANELS = ('e180_400', 'mb116')
F1, F_OUT = 0.10, 0.385
STOP0, ADJ, G_STAR, SIG = -0.050, -0.002, 0.023, 0.020
NB, SEED = 20000, 100
# (比較の名前, 腕, 基準)
CMP = (('own_d_q', 'own_d_q', 'none'), ('own_d', 'own_d', 'none'), ('q', 'q', 'none'), ('own_d_q_vs_own_d', 'own_d_q', 'own_d'))


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def boot(d, seed=SEED):
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, len(d), (NB, len(d)))].mean(1)


def ci(b):
    return [round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)]


def replay_rows():
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    rows, meta = [], {}
    for panel in PANELS:
        od = os.path.join(RP, panel)
        V = pd.read_parquet(os.path.join(od, 'p102_variants.parquet'))
        mt = json.load(open(os.path.join(od, 'p102_meta.json')))
        meta[panel] = dict(moved_post=mt['moved_post'], n_added=mt['n_added'],
                           diff_vs_p097_B={k: v['diff_vs_p097_B'] for k, v in mt['arms'].items()},
                           diff_vs_p100_own_d={k: v['diff_vs_p100_own_d'] for k, v in mt['arms'].items()})
        assert not any(meta[panel]['diff_vs_p097_B']['none'].values()), (panel, 'identity none')
        assert not any(meta[panel]['diff_vs_p100_own_d']['own_d'].values()), (panel, 'identity own_d')
        S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
        mids = sorted(S[('none', 'post')])
        arms = ('none', 'own_d', 'own_d_q', 'q')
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
    assert R[R.panel == 'mb116'].pep.notna().all() and (R[R.panel == 'mb116'].pep == False).sum() == 32, 'MB116 非ペプチドが 32 でない'  # noqa: E712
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
    for a, p in SUB.items():
        s = pd.read_csv(os.path.join(MAIN, p, 'kroot/kaggle/working/submission.csv'))
        S[a] = {str(m): keys(x) for m, x in zip(s.molecule_id, s.smiles)}
    mids = sorted(S['base'])
    assert len(mids) == 250 and all(set(S[a]) == set(mids) for a in S), {a: len(v) for a, v in S.items()}
    rr = lambda L, m: next((1.0 / (i + 1) for i, k in enumerate(L) if k == tk[m]), 0.0)  # noqa: E731
    return pd.DataFrame([dict(panel='jnp_c1', molecule_id=m, **{f'rr_{a}': rr(S[a][m], m) for a in S},
                              **{f'k_{a}': tuple(S[a][m]) for a in S}) for m in mids])


def stat(g, a, b, seed=SEED):
    d = (g[f'rr_{a}'] - g[f'rr_{b}']).values
    bb = boot(d, seed) if len(d) else np.zeros(1)
    return dict(n=int(len(d)), mrr_base=round(float(g[f'rr_{b}'].mean()), 5), mrr_arm=round(float(g[f'rr_{a}'].mean()), 5),
                d=round(float(d.mean()), 5), ci=ci(bb), touched=int((g[f'k_{a}'] != g[f'k_{b}']).sum()),
                up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum())), d, bb


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R, meta = replay_rows()
    C = c1_rows()
    out = dict(meta=meta, rule='p102-rule stage0_hold: own_d_q の Pc < -0.050 → HOLD (点推定)', cmp={})
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    # c1 の基準: 腕 own_d_q・own_d は PROP-100 の base (自前 runner の base の list + 枠 AB)。q は c1 を測らない (記述の腕)
    c1_ref = {'own_d_q': ('own_d_q', 'base'), 'own_d': ('own_d', 'base'), 'own_d_q_vs_own_d': ('own_d_q', 'own_d')}
    for nm, a, b in CMP:
        o = dict(layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], d, bs[ln] = stat(R[mk], a, b)
        if nm in c1_ref:
            o['layers']['jnp_c1'], d, bs['jnp_c1'] = stat(C, *c1_ref[nm])
            o['layers']['jnp_c1']['rule_4_1_fired'] = bool(o['layers']['jnp_c1']['touched'] >= 10 and o['layers']['jnp_c1']['ci'][1] < 0)
        dmb, de = o['layers']['MB116_nonpep']['d'], o['layers']['E180_400']['d']
        dmba = o['layers']['MB116']['d']
        dc1 = o['layers'].get('jnp_c1', {}).get('d')
        if dc1 is not None:
            pc = F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de
            bpc = F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400']
            o['Pc'] = round(pc, 5); o['Pc_ci'] = ci(bpc)
            o['Pc_sens'] = {'f1=0.30_mb_np': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmb + F_OUT * de, 5),
                            'f1=0.10_mb_all': round(F1 * dc1 + (1 - F1 - F_OUT) * dmba + F_OUT * de, 5),
                            'f1=0.30_mb_all': round(0.30 * dc1 + (1 - 0.30 - F_OUT) * dmba + F_OUT * de, 5)}
        o['Pc_no_c1'] = round((1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        out['cmp'][nm] = o
        print(nm, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v['touched']) for ln, v in o['layers'].items()}, flush=True)
    m = out['cmp']['own_d_q']
    pc = m['Pc']
    out['verdict'] = dict(Pc=pc, line=STOP0, hold=bool(pc < STOP0), Pc_no_c1=m['Pc_no_c1'],
                          same_sign_no_c1=bool((pc < 0) == (m['Pc_no_c1'] < 0)),
                          stage3_forecast=round(pc + ADJ, 5), P_keep=round(Phi((G_STAR + pc) / SIG), 3),
                          P_keep_stage3=round(Phi((G_STAR + pc + ADJ) / SIG), 3),
                          frame_q_delta_Pc=round(pc - out['cmp']['own_d']['Pc'], 5),
                          p100_own_d_Pc_reproduced=out['cmp']['own_d']['Pc'])
    print('[p102 s0] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    P = pd.concat([R, C], ignore_index=True)
    for c in [c for c in P.columns if c.startswith('k_')]:
        P[c] = P[c].map(lambda t: ';'.join(t) if isinstance(t, tuple) else None)
    P.to_parquet(os.path.join(MAIN, 'processed/p102/s0_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
