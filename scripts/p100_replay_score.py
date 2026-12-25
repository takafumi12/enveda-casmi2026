"""PROP-100 L2: 全段の再生 (scripts/p100_replay.py) の採点 (.venv、rdkit 2026.3.3、casmi.metric の key)。

腕 − none の最終 (post) の 25 本の MRR@25 の paired 差を panel ごとに (Δ_MB = MB116、Δ_E180 = E180 400)、
D(f) = f·Δ_MB + (1 − f)·Δ_E180 を f = 0.48・0.75 で、panel ごとに層別 bootstrap (各 panel の中で分子を引く、20,000 回、seed 100) の 95% CI。
層 (記述): E180 MH・E180 兄弟なし・MB116 非ペプチド / ペプチド (data/processed/p096/r0_per_mol.parquet の has_mh・sib・pep)
出力: experiments/evidence/p100-g0/replay.json、分子ごとの表 data/processed/p100/replay_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p100_replay_score.py --arms own_d,own_nod,repro
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p100/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p100-g0')
PANELS = ('e180_400', 'mb116')
FS, B, NB, SEED = (0.48, 0.75), 0.010, 20000, 100


def strat_boot(dmb, de):
    rng = np.random.default_rng(SEED)
    bm = dmb[rng.integers(0, len(dmb), (NB, len(dmb)))].mean(1)
    be = de[rng.integers(0, len(de), (NB, len(de)))].mean(1)
    out = {}
    for f in FS:
        b = f * bm + (1 - f) * be
        out[str(f)] = dict(d=round(float(f * dmb.mean() + (1 - f) * de.mean()), 5),
                           ci=[round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)])
    return out, [round(float(np.quantile(bm, q)), 5) for q in (.025, .975)], [round(float(np.quantile(be, q)), 5) for q in (.025, .975)]


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    ap = argparse.ArgumentParser(); ap.add_argument('--arms', default='own_d,own_nod,repro'); a = ap.parse_args()
    T = S85.truth_tables()
    PM = pd.read_parquet(os.path.join(MAIN, 'processed/p096/r0_per_mol.parquet'))
    PM = PM[PM.panel.isin(PANELS)].drop_duplicates('molecule_id').set_index('molecule_id')
    out = json.load(open(os.path.join(EV, 'replay.json'))) if os.path.exists(os.path.join(EV, 'replay.json')) else {}
    rows = []
    for arm in a.arms.split(','):
        R = []
        meta = {}
        for panel in PANELS:
            od = os.path.join(RP, arm, 'replay', panel)
            V = pd.read_parquet(os.path.join(od, 'p100_variants.parquet'))
            mt = json.load(open(os.path.join(od, 'p100_meta.json')))
            meta[panel] = dict(moved_post=mt['moved_post'], n_added=mt['n_added'], diff_vs_p097_B={k: v['diff_vs_p097_B'] for k, v in mt['arms'].items()})
            S = {(x, v): dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for (x, v), g in V.groupby(['arm', 'variant'])}
            mids = sorted(S[('none', 'post')])
            Rk = S85.Ranker([(m, S85.toks(S[(x, 'post')][m])) for x in ('none', arm) for m in mids], T)
            for m in mids:
                r0, k0 = Rk.rank(m, S85.toks(S[('none', 'post')][m])); r1, k1 = Rk.rank(m, S85.toks(S[(arm, 'post')][m]))
                R.append(dict(arm=arm, panel=panel, molecule_id=m, rr_none=S85.rr(r0), rr_arm=S85.rr(r1), touched=k0 != k1))
        R = pd.DataFrame(R)
        for c in ('has_mh', 'sib', 'pep'):
            R[c] = R.molecule_id.map(PM[c])
        R['d'] = R.rr_arm - R.rr_none
        dmb, de = R[R.panel == 'mb116'].d.values, R[R.panel == 'e180_400'].d.values
        Df, ci_mb, ci_e = strat_boot(dmb, de)
        L1_fail = None
        o = dict(meta=meta, d_mb=round(float(dmb.mean()), 5), ci_mb=ci_mb, d_e180=round(float(de.mean()), 5), ci_e180=ci_e, D=Df, layers={})
        e = R.panel == 'e180_400'
        for nm, mk in {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
                       'MB116': R.panel == 'mb116', 'MB116_nonpep': (R.panel == 'mb116') & (R.pep == False),  # noqa: E712
                       'MB116_pep': (R.panel == 'mb116') & (R.pep == True)}.items():  # noqa: E712
            g = R[mk]
            d = g.d.values
            rng = np.random.default_rng(SEED); b = d[rng.integers(0, len(d), (NB, len(d)))].mean(1) if len(d) else np.zeros(1)
            o['layers'][nm] = dict(n=int(len(g)), mrr_none=round(float(g.rr_none.mean()), 5), mrr_arm=round(float(g.rr_arm.mean()), 5),
                                   d=round(float(d.mean()), 5) if len(d) else None, ci=[round(float(np.quantile(b, .025)), 5), round(float(np.quantile(b, .975)), 5)],
                                   touched=int(g.touched.sum()), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()))
        out[arm] = o
        rows.append(R)
        print(arm, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'replay.json'), 'w'), indent=1, ensure_ascii=False)
    pd.concat(rows).to_parquet(os.path.join(MAIN, 'processed/p100/replay_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
